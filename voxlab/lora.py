"""Single-GPU LoRA tuning. The frozen base model is never saved back."""
import hashlib
from dataclasses import dataclass
import io
import json
import math
from pathlib import Path
import random

from scripts.voxcpm2.model_artifacts import REVISION
from .errors import AppError
from . import checkpoints
from .contracts import atomic_bytes, digest, read_json, signature, version, write_json
from .experiments import seed_all, source_digest
from .limits import audio_positions, geometry, token_count
from .paths import MODEL
from .voice.audio import MAX_REFERENCE_BYTES
from .voice.reference import Reference


def config_for_rank(rank):
    from voxcpm.model.voxcpm2 import LoRAConfig
    if rank not in (4, 8, 16, 32):
        raise ValueError('LoRA rank 需要为 4、8、16 或 32。')
    return LoRAConfig(enable_lm=True, enable_dit=True, r=rank, alpha=rank*2)


def adapter_config(path):
    from safetensors import safe_open
    if path.suffix != '.safetensors' or not path.is_file():
        raise ValueError('请指定训练生成的 lora_weights.safetensors 文件。')
    with safe_open(str(path), framework='pt', device='cpu') as f:
        meta = f.metadata() or {}
    if meta.get('model_revision') != REVISION or meta.get('recipe') != 'voxlab-lm-dit-v1':
        raise ValueError('适配器版本或基座不匹配。')
    return config_for_rank(int(meta['rank']))


def load_adapter(model, path):
    import torch
    from safetensors.torch import load
    raw = path.read_bytes()
    values = load(raw)
    targets = {k: v for k, v in model.named_parameters() if k.endswith(('.lora_A', '.lora_B'))}
    if not targets or targets.keys() != values.keys():
        raise ValueError('适配器参数名不匹配。')
    with torch.no_grad():
        for name, dest in targets.items():
            value = values[name]
            if value.shape != dest.shape or not torch.isfinite(value).all():
                raise ValueError('适配器形状或数值无效。')
            dest.copy_(value)
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class Sample:
    path: Path
    text: str
    line: int
    digest: bytes

    def read(self, consent):
        try:
            raw = _read_clip(self.path)
        except (OSError, ValueError):
            raise ValueError(f'清单第 {self.line} 行录音无法读取。') from None
        if hashlib.sha256(raw).digest() != self.digest:
            raise ValueError(f'清单第 {self.line} 行录音在预检后有变动，请重新检查。')
        return Reference.from_audio(raw, self.text, consent)


def _read_clip(path):
    with path.open('rb') as stream:
        data = stream.read(MAX_REFERENCE_BYTES + 1)
    if len(data) > MAX_REFERENCE_BYTES:
        raise ValueError('录音超过 20 MiB。')
    return data


def _check_row(line, index, root, consent):
    try:
        item = json.loads(line)
        if (not isinstance(item, dict) or set(item) != {'audio', 'text'}
                or not isinstance(item['audio'], str) or not isinstance(item['text'], str)
                or not 1 <= len(item['text'].strip()) <= 4000):
            raise ValueError
        path = (root / item['audio'].replace('\\', '/')).resolve()
    except (ValueError, RecursionError):
        raise ValueError('清单格式有误。') from None
    if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size > MAX_REFERENCE_BYTES:
        raise ValueError('音频须在清单目录内且不超过 20 MiB。')
    raw = _read_clip(path)
    ref = Reference.from_audio(raw, item['text'], consent)
    tokens = token_count(ref.text, streaming=False)
    if not tokens or tokens + audio_positions(ref.seconds) + 2 > geometry()[0]:
        raise ValueError('样本无法编码或超出训练长度，请按自然句切分。')
    return Sample(path, ref.text, index, hashlib.sha256(raw).digest())


def preflight(manifest: Path, consent: bool):
    if not consent:
        raise ValueError('训练前须确认所有录音均已获本人授权用于微调，添加 --consent。')
    rows, errors = [], []
    root = manifest.resolve().parent
    with manifest.open('rb') as source:
        for index, raw in enumerate(source, 1):
            try:
                line = raw.decode('utf-8-sig')
                if line.strip():
                    rows.append(_check_row(line, index, root, consent))
            except UnicodeError:
                errors.append(f'第 {index} 行：请使用 UTF-8。')
            except OSError:
                errors.append(f'第 {index} 行：录音无法读取。')
            except (AppError, ValueError) as exc:
                errors.append(f'第 {index} 行：{exc}')
    if errors:
        raise ValueError(f'训练预检失败，共 {len(errors)} 条错误，尚未执行更新。\n' + '\n'.join(errors))
    if not rows:
        raise ValueError('训练清单为空。')
    return rows


def dataset(manifest: Path, consent: bool):
    return [(row.path, row.text) for row in preflight(manifest, consent)]


def make_batch(model, packer, ref):
    import torch
    import librosa
    wave, _ = librosa.load(io.BytesIO(ref.wav), sr=model.audio_vae.sample_rate, mono=True)
    tokens = model.text_tokenizer(ref.text)
    if len(tokens) + math.ceil(len(wave) / packer.patch_len) + 2 > packer.max_len:
        raise ValueError('样本超出训练长度，请先按自然句切分。')
    packed = packer(audio_tokens=torch.from_numpy(wave).unsqueeze(0).cuda(),
                    text_tokens=torch.tensor([tokens], device='cuda', dtype=torch.int32),
                    task_ids=torch.tensor([1]), dataset_ids=torch.tensor([0]), is_prompts=[False])
    return {k: packed[k] for k in ('text_tokens', 'text_mask', 'audio_feats', 'audio_mask',
                                   'loss_mask', 'position_ids', 'labels')}


def train(out, manifest, consent, *, steps, rank, lr, seed, checkpoint_every=25,
          resume=False, pause_after=None):
    if not 1 <= steps or not 0 < lr <= 0.01 or not 0 <= seed <= 2**31 - 1:
        raise ValueError('训练步数、学习率或随机种子无效。')
    rows = preflight(manifest, consent) if manifest else None
    if checkpoint_every < 1 or (pause_after is not None and not 0 < pause_after < steps):
        raise ValueError('检查点间隔至少为 1，暂停步数需小于计划总步数。')
    if (out/'report.json').exists() or (not resume and (out/'loss.jsonl').exists()):
        raise ValueError('训练输出已存在，请使用新的目录或恢复未完成的训练。')
    recipe = {'model_revision': REVISION, 'source_sha256': source_digest(), 'rank': rank, 'alpha': rank*2,
              'seed': seed, 'lr': lr, 'steps': steps,
              'dataset_sha256': checkpoints.dataset_digest(rows) if rows else Reference.default().digest(),
              'recipe_sha256': signature({name: digest((Path(__file__).parent/name).read_bytes()) for name in
                                     ('lora.py','checkpoints.py','voice/audio.py','voice/reference.py','limits.py')})}
    prior = None
    if resume:
        if checkpoints.candidates(out):
            prior = checkpoints.last(out, recipe)
        else:
            # No published checkpoint yet. Re-run the original plan from step 0.
            previous = read_json(out/'training.json')
            if any(previous.get(k) != v for k, v in recipe.items()):
                raise ValueError('未完成的训练与当前计划不匹配。')
            log = out/'loss.jsonl'
            if log.exists():
                log.rename(out/f'loss-interrupted-{log.stat().st_mtime_ns}.jsonl')
            print('尚未写入检查点，按原计划从第 1 步重跑。')
    initial = prior['step'] if prior else 0
    if pause_after is not None and pause_after <= initial:
        raise ValueError('暂停步数必须超过已完成步数。')
    if rows is None and steps != 1:
        raise ValueError('自测仅执行一步。')
    import torch
    from safetensors.torch import save_file
    from voxcpm.model.voxcpm2 import VoxCPM2Model
    from voxcpm.training.packers import AudioFeatureProcessingPacker

    # Use the same deterministic kernels in a resumed process and a continuous one.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    seed_all(seed)
    config = config_for_rank(rank)
    model = VoxCPM2Model.from_local(str(MODEL), training=True, optimize=False, device='cuda', lora_config=config)
    for name, param in model.named_parameters():
        if param.requires_grad != name.endswith(('.lora_A', '.lora_B')):
            raise RuntimeError('基座参数冻结检查失败。')
        if not param.requires_grad and not name.startswith('audio_vae.'):
            param.data = param.data.bfloat16()
    model.cuda().train()
    model.audio_vae.eval()
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0)
    packer = AudioFeatureProcessingPacker(1, model.config.max_length, model.patch_size, model.feat_dim, model.audio_vae)
    report = {**version(), **recipe, 'backend': 'native-train', 'resumed_from': initial,
              'checkpoint_every': checkpoint_every, 'synthetic_smoke': rows is None,
              'samples': len(rows) if rows else 1, 'trainable_params': sum(p.numel() for p in params),
              'base_frozen': True, 'gpu': torch.cuda.get_device_name(), 'quality_evaluated': False}
    order, history, sample_lines = [], [], []
    shuffle = random.Random(seed)
    if prior:
        # A fresh AudioVAE has a different first-call kernel path for its
        # scripted activations. Replay only the very first encoding (no
        # backward or optimizer update), then restore all RNG streams.
        first = next(row for row in rows if row.line == prior['sample_lines'][0])
        make_batch(model, packer, first.read(consent))
        checkpoints.restore(prior, model, optimizer, shuffle)
        order, history, sample_lines = prior['order'], prior['history'], prior['sample_lines']
        if len(history) != initial or len(sample_lines) != initial:
            raise ValueError('检查点记录不完整。')
        del prior
        atomic_bytes(out/'loss.jsonl', ''.join(json.dumps(row)+'\n' for row in history).encode())
    write_json(out/'training.json', report)
    with (out/'loss.jsonl').open('a' if resume else 'x') as metrics:
        for step in range(initial, steps):
            if rows:
                if not order:
                    order = list(range(len(rows)))
                    shuffle.shuffle(order)
                row = rows[order.pop()]
                sample_lines.append(row.line)
                ref = row.read(consent)
            else:
                ref = Reference.default()
                sample_lines.append(0)
            batch = make_batch(model, packer, ref)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                result = model(**batch, progress=step/max(1, steps-1))
                diff, stop = result['loss/diff'].float(), result['loss/stop'].float()
                loss = diff + stop
            if not torch.isfinite(loss):
                raise RuntimeError('损失非有限，未发布权重。')
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            record = {'step': step+1, 'diff': diff.item(), 'stop': stop.item(), 'loss': loss.item(),
                      'grad_norm_before_clip': grad.item(), 'audio_sec': round(ref.seconds, 3)}
            metrics.write(json.dumps(record)+'\n')
            history.append(record)
            metrics.flush()
            print(f"step {step+1}/{steps}   loss {loss.item():.5f}   grad {grad.item():.4f}")
            del result, batch, diff, stop, loss
            done = step + 1
            if done < steps and (done == 1 or done % checkpoint_every == 0 or done == pause_after):
                checkpoints.save(out, {'recipe': recipe, 'step': done, 'history': history, 'order': order,
                    'sample_lines': sample_lines, 'rng': checkpoints.get_rng(shuffle),
                    'optimizer': optimizer.state_dict(),
                    'weights': {k: v.detach().cpu() for k,v in model.named_parameters() if v.requires_grad}})
            if done == pause_after:
                print(f'已暂停，检查点已保存至 {out.name}')
                return None
    state = {k: v.cpu().contiguous() for k, v in model.get_lora_state_dict().items()}
    changed = sum(int(v.count_nonzero()) for k, v in state.items() if k.endswith('.lora_B'))
    if not changed or not all(torch.isfinite(v).all() for v in state.values()):
        raise RuntimeError('适配器未有效更新。')
    weights = out/'lora_weights.safetensors'
    tmp = weights.with_suffix('.partial')
    save_file(state, str(tmp), metadata={'model_revision': REVISION, 'recipe': 'voxlab-lm-dit-v1', 'rank': str(rank)})
    tmp.replace(weights)
    model.reset_lora_weights()
    adapter_config(weights)
    report['adapter_sha256'] = load_adapter(model, weights)
    if not all(torch.equal(state[k], v.cpu()) for k, v in model.get_lora_state_dict().items()):
        raise RuntimeError('适配器回读不一致。')
    report.update(nonzero_lora_B=changed, reloaded_exact=True, peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20))
    report['sample_lines'] = sample_lines
    write_json(out/'report.json', report)
    return weights
