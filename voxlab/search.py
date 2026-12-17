"""Bounded Cartesian parameter search and comparable LoRA experiments."""

import gc
from itertools import product

from pydantic import BaseModel, ConfigDict, Field

from .contracts import native_revision, read_json, signature, write_json, version
from .experiments import Plan, Variant, run, source_digest
from .lora import train


class Grid(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)
    prompts: list[str] = Field(min_length=1)
    cfg: list[float] = Field(min_length=1, max_length=32)
    steps: list[int] = Field(min_length=1, max_length=32)
    modes: list[str] = Field(default=['continuation'], min_length=1, max_length=3)
    seed: int = 42
    repeat: int = 1

    def plan(self):
        grid = list(product(self.cfg, self.steps, self.modes))
        if len(set(grid)) != len(grid) or len(grid) > 64:
            raise ValueError('搜索组合不能重复，每轮最多 64 个。')
        variants = [Variant(name=f'g{i:02}', cfg=c, steps=s, mode=m) for i, (c, s, m) in enumerate(grid, 1)]
        return Plan(prompts=self.prompts, seed=self.seed, repeat=self.repeat, variants=variants)


def release():
    import torch

    gc.collect()
    torch.cuda.empty_cache()


def compare_grid(
    out,
    manifest,
    consent,
    ranks,
    rates,
    steps,
    seed,
    plan,
    reference,
    checkpoint_every=25,
    resume=False,
    evaluate=False,
):
    if not consent:
        raise ValueError('请确认已获得训练授权。')
    configs = list(product(ranks, rates))
    if (
        not configs
        or len(set(configs)) != len(configs)
        or len(configs) > 16
        or any(r not in (4, 8, 16, 32) or not 0 < lr <= 0.01 for r, lr in configs)
    ):
        raise ValueError('训练搜索需要 1 至 16 组不同的合法 rank、学习率组合。')
    from .checkpoints import dataset_digest, checksum
    from .lora import preflight

    rows = preflight(manifest, consent)
    if set(plan.prompts) & {r.text for r in rows}:
        raise ValueError('评估文字与训练文本重复，请使用独立的评估句。')
    dataset = dataset_digest(rows)
    request = {
        **version(),
        'native_sha256': native_revision(),
        'source_sha256': source_digest(),
        'configs': [list(x) for x in configs],
        'steps': steps,
        'seed': seed,
        'dataset_sha256': dataset,
        'validation_sha256': signature(plan.model_dump()),
        'reference_sha256': reference.digest(),
        'reference_text_sha256': signature(reference.text),
        'evaluate': evaluate,
    }
    if resume:
        original = read_json(out / 'search.json')
        if any(
            original.get(k) != v for k, v in request.items() if k not in ('app_sha256', 'deployment_sha256')
        ):
            raise ValueError('搜索输入发生变化。')
    else:
        write_json(out / 'search.json', request)
    candidates = []
    for idx, (rank, lr) in enumerate(configs, 1):
        trial = out / f'trial-{idx:02}'
        trial.mkdir(exist_ok=True)
        weights = trial / 'lora_weights.safetensors'
        if not (trial / 'report.json').exists():
            if dataset_digest(preflight(manifest, consent)) != dataset:
                raise ValueError('搜索期间训练语料发生变化。')
            train(
                trial,
                manifest,
                consent,
                steps=steps,
                rank=rank,
                lr=lr,
                seed=seed,
                resume=(trial / 'training.json').is_file(),
                checkpoint_every=checkpoint_every,
            )
            release()
        trained = read_json(trial / 'report.json')
        if (
            checksum(weights) != trained['adapter_sha256']
            or trained['dataset_sha256'] != dataset
            or not trained['reloaded_exact']
            or trained['rank'] != rank
            or trained['lr'] != lr
            or trained['steps'] != steps
            or trained['seed'] != seed
        ):
            raise ValueError('适配器与搜索计划不匹配。')
        dest = trial / 'validation'
        dest.mkdir(exist_ok=True)
        report = run(
            plan, reference, dest, compare=True, adapter=weights, resume=(dest / 'experiment.json').exists()
        )
        release()
        from .listen import write_listening_page

        write_listening_page(dest, report)
        quality = {}
        if evaluate:
            from .evaluation import evaluate as review

            quality = {row['variant']: row for row in review(dest, reference, plan.prompts)['ranking']}
            release()
        for name, rtf in report['median_rtf'].items():
            if not name.endswith('-lora'):
                continue
            item = dict(
                trial=trial.name,
                variant=name,
                rank=rank,
                lr=lr,
                rtf=rtf,
                baseline_rtf=report['median_rtf'][name[:-5] + '-base'],
                adapter_sha256=trained['adapter_sha256'],
                metrics=quality.get(name),
                baseline_metrics=quality.get(name[:-5] + '-base'),
            )
            candidates.append(item)
        write_json(out / 'trials.json', candidates)
    if evaluate:
        candidates.sort(
            key=lambda c: tuple(c['metrics'][k] for k in ('flagged', 'cer'))
            + (-c['metrics']['similarity'], c['rtf'])
        )
    else:
        candidates.sort(key=lambda c: c['rtf'])
    write_json(
        out / 'report.json',
        {
            **request,
            'backend': 'train-grid',
            'order': 'flags / CER / speaker cosine / RTF' if evaluate else 'RTF only',
            'ranking': candidates,
        },
    )
    return candidates
