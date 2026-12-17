"""Windows and WSL entry point. All relative paths start at the project root."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import time

from pydantic import ValidationError

from .engine import doctor, native_run, streaming_engine
from .errors import AppError
from .paths import ROOT, STATE, local_secret
from .voice.audio import MAX_REFERENCE_BYTES
from .voice.reference import Reference


def local_path(value):
    if re.match(r'^[A-Za-z]:[\\/]', value):
        return Path(subprocess.check_output(['wslpath', '-u', value], text=True).strip())
    return Path(value.replace('\\', '/'))


def new_output(label):
    out = ROOT/'outputs'/(time.strftime('%Y%m%d-%H%M%S') + '-' + label + '-' + secrets.token_hex(2))
    out.mkdir(parents=True)
    print('输出目录', out.relative_to(ROOT))
    return out


def output_for(label, resume):
    if resume is None:
        return new_output(label)
    out = resume.resolve()
    if (not out.is_dir() or out.parent != (ROOT/'outputs').resolve()
            or not re.fullmatch(r'\d{8}-\d{6}-'+re.escape(label)+r'-[a-f0-9]+', out.name)):
        raise ValueError('恢复目录必须是本项目同类命令创建的实验目录。')
    print('恢复目录', out.relative_to(ROOT))
    return out


def reference_for(args):
    transcript_given = args.ref_text is not None or args.ref_text_file is not None
    if args.ref is None and not transcript_given:
        return Reference.default()
    if not args.consent:
        raise ValueError('声音克隆需要本人知情同意，确认后添加 --consent。')
    if not args.ref or not transcript_given:
        raise ValueError('请同时指定 --ref 和 --ref-text 或 --ref-text-file。')
    transcript = args.ref_text_file.read_text(encoding='utf-8-sig') if args.ref_text_file else args.ref_text
    with args.ref.open('rb') as f:
        return Reference.from_audio(f.read(MAX_REFERENCE_BYTES + 1), transcript, args.consent)


def cli():
    parser = argparse.ArgumentParser(prog='lab.cmd', description='VoxCPM2 独立声音克隆与调优',
        epilog='另有 setup、setup-tests、test、setup-eval、python、start、status、stop，由 lab.sh 直接处理。')
    actions = parser.add_subparsers(dest='action')
    actions.add_parser('doctor', help='检查权重、依赖、源码来源和 GPU')
    actions.add_parser('capabilities', help='核对原生和流式后端可用参数')
    studio = actions.add_parser('studio', help='在本机 18193 打开声音调优工作台')
    studio.add_argument('--open', action='store_true', help='启动成功后打开 Windows 浏览器')
    bench = actions.add_parser('benchmark', help='复测多段语音、吞吐、延迟与显存')
    bench.add_argument('--repeat', type=int, default=2)
    bench.add_argument('--evaluate', action='store_true', help='在临时引擎关闭后离线评估基准音频')
    bench.add_argument('--config', type=local_path, default=ROOT/'configs/benchmark.json')
    actions.add_parser('smoke', help='自动启动引擎，验证克隆、HTTP、WebSocket 和取消')
    serve = actions.add_parser('serve', help='在 127.0.0.1:18192 提供单用户流式接口，Ctrl+C 停止')
    serve.add_argument('--no-warmup', action='store_true', help='启动时跳过内置合成音色预热')
    serve.add_argument('--no-http-reuse',action='store_true',help='长文本仍逐段上传参考，沿用旧的 HTTP 处理路径')
    actions.add_parser('lora-smoke', help='用项目生成的参考音频执行一次 LoRA 更新并核对回载')
    train = actions.add_parser('train', help='用已授权的本地 JSONL 数据训练 LoRA')
    train.add_argument('--manifest', required=True, type=local_path)
    train.add_argument('--consent', action='store_true')
    train.add_argument('--steps', required=True, type=int)
    train.add_argument('--lr', type=float, default=1e-4)
    train.add_argument('--rank', type=int, choices=(4, 8, 16, 32), default=8)
    train.add_argument('--seed', type=int, default=42)
    train.add_argument('--checkpoint-every', type=int, default=25)
    train.add_argument('--pause-after', type=int)
    train.add_argument('--resume', type=local_path)
    synth = actions.add_parser('synth', help='用原生 VoxCPM2 合成一个 WAV')
    text = synth.add_mutually_exclusive_group()
    text.add_argument('--text')
    text.add_argument('--text-file', type=local_path)
    synth.add_argument('--steps', type=int, default=10, help='每步生成的扩散采样步数')
    synth.add_argument('--cfg', type=float, default=2.0)
    synth.add_argument('--seed', type=int, default=42)
    synth.add_argument('--mode', choices=('continuation', 'reference', 'ref_continuation'), default='continuation')
    compare = actions.add_parser('compare', help='按实验配置在相同输入和种子下做配对合成')
    compare.add_argument('--config', type=local_path, default=ROOT/'configs/compare.json')
    tune = actions.add_parser('tune', help='按 CFG、步数和参考模式网格搜索')
    tune.add_argument('--config', type=local_path, default=ROOT/'configs/tune.json')
    grid = actions.add_parser('train-grid', help='批量训练多个 LoRA 并用相同留出句验证')
    grid.add_argument('--manifest', type=local_path, required=True)
    grid.add_argument('--config', type=local_path, default=ROOT/'configs/benchmark.json')
    grid.add_argument('--steps', type=int, required=True)
    grid.add_argument('--seed', type=int, default=42)
    grid.add_argument('--ranks', type=int, nargs='+', required=True)
    grid.add_argument('--rates', type=float, nargs='+', required=True)
    grid.add_argument('--checkpoint-every', type=int, default=25)
    for command in (synth, compare, tune):
        command.add_argument('--lora', type=local_path, help='本项目训练的 lora_weights.safetensors')
        command.add_argument('--pause-after', type=int)
    for command in (compare, tune):
        command.add_argument('--include-text', action='store_true', help='在本地试听页保存测试句')
    for command in (synth, compare, tune, grid):
        command.add_argument('--resume', type=local_path)
        command.add_argument('--evaluate', action='store_true', help='在本机执行转写和音色相似度评估')
        command.add_argument('--ref', type=local_path, help='参考音频路径，省略时使用合成测试音色')
        transcript = command.add_mutually_exclusive_group()
        transcript.add_argument('--ref-text', help='参考录音对应全文')
        transcript.add_argument('--ref-text-file', type=local_path, help='UTF-8 参考录音原文')
        command.add_argument('--consent', action='store_true', help='已获本人知情同意使用该录音')
    args = parser.parse_args()
    if not args.action:
        parser.print_help()
        return
    if args.action == 'doctor':
        doctor()
    elif args.action == 'capabilities':
        from .contracts import capabilities
        print(json.dumps(capabilities(), indent=2))
    elif args.action == 'studio':
        from .studio import start
        start(args.open)
    elif args.action in ('smoke', 'serve', 'benchmark'):
        with streaming_engine() as timing:
            if args.action == 'smoke':
                from .smoke import run_smoke
                asyncio.run(run_smoke(new_output('stream'),timing))
            elif args.action == 'benchmark':
                from .benchmark import benchmark
                out = new_output('benchmark')
                plan = asyncio.run(benchmark(out,args.config,args.repeat,timing))
            else:
                import uvicorn
                from .gateway import create_app
                key = local_secret('gateway', create=True)
                print('本机访问凭据文件位于 WSL', STATE/'gateway.key')
                app = create_app(key, reuse=not args.no_http_reuse, warmup=not args.no_warmup)
                uvicorn.run(app, host='127.0.0.1', port=18192, access_log=False,
                            proxy_headers=False, ws_max_size=262144)
        if args.action == 'benchmark' and args.evaluate:
            from .evaluation import evaluate
            with native_run():
                evaluate(out,Reference.default(),plan.prompts)
    elif args.action in ('train', 'lora-smoke'):
        from .lora import train
        training = args.action == 'train'
        if training and not args.consent:
            raise ValueError('使用本人已授权训练的录音并添加 --consent。')
        with native_run():
            weights = train(output_for(args.action, getattr(args,'resume',None)), args.manifest if training else None, training and args.consent,
                            checkpoint_every=getattr(args,'checkpoint_every',25), pause_after=getattr(args,'pause_after',None),
                            resume=bool(getattr(args,'resume',None)),
                            steps=args.steps if training else 1, rank=args.rank if training else 8,
                            lr=args.lr if training else 1e-4, seed=args.seed if training else 42)
        if weights is not None:
            print('已核验适配器', weights.relative_to(ROOT))
    else:
        from .experiments import Plan, Variant, run
        from .search import Grid, release
        reference = reference_for(args)
        requested = None
        if args.action == 'synth':
            prompt = args.text_file.read_text(encoding='utf-8-sig') if args.text_file else args.text
            if prompt is None:
                prompt = '春天到了，我们去河边散步吧。'
            plan = Plan(seed=args.seed, prompts=[prompt], variants=[
                Variant(name='synth', steps=args.steps, cfg=args.cfg, mode=args.mode)])
        elif args.action == 'tune':
            space = Grid.model_validate_json(args.config.read_text(encoding='utf-8-sig'))
            plan = space.plan()
            requested = space.model_dump(exclude={'prompts'})
        else:
            plan = Plan.model_validate_json(args.config.read_text(encoding='utf-8-sig'))
        compare = args.action in ('compare','tune')
        with native_run():
            out = output_for(args.action,args.resume)
            if args.action == 'train-grid':
                from .search import compare_grid
                compare_grid(out,args.manifest,args.consent,args.ranks,args.rates,args.steps,args.seed,
                             plan,reference,args.checkpoint_every,bool(args.resume),args.evaluate)
                return
            report = run(plan,reference,out,compare=compare,adapter=args.lora,requested=requested,
                         resume=bool(args.resume),pause_after=args.pause_after)
            if report is None:
                return
            if args.evaluate:
                release()
                from .evaluation import evaluate
                print(json.dumps(evaluate(out,reference,plan.prompts)['ranking'],ensure_ascii=False))
        if compare:
            from .listen import write_listening_page
            write_listening_page(out, report, plan.prompts if args.include_text else None)
            print('试听对照', (out/'试听对照.html').relative_to(ROOT))


if __name__ == '__main__':
    os.umask(0o077)
    try:
        cli()
    except ValidationError as exc:
        raise SystemExit(json.dumps(exc.errors(include_input=False, include_context=False, include_url=False),
                                    ensure_ascii=False)) from None
    except (AppError, ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None
    except KeyboardInterrupt:
        raise SystemExit(130) from None
