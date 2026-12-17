"""Loopback-only interface for the existing CLI. Never run a user-provided command."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
import secrets
import subprocess
import tempfile
import threading
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field
import uvicorn

from . import catalog
from .contracts import write_json
from .paths import ROOT
from .search import Grid

WEB = Path(__file__).parent / 'web'
HOST = '127.0.0.1:18193'
URL = 'http://' + HOST


class RequestJob(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)
    kind: Literal['tune', 'train']
    grid: Grid | None = None
    adapter: str | None = None
    evaluate: bool = False
    manifest: str | None = None
    consent: bool = False
    rank: Literal[4, 8, 16, 32] = 8
    steps: int = Field(ge=1, le=100000, default=100)
    lr: float = Field(gt=0, le=0.01, default=0.0001)
    seed: int = Field(ge=0, le=2**31 - 1, default=42)

    def command(self):
        if self.kind == 'train':
            manifest = catalog.manifests().get(self.manifest)
            if not self.consent or not manifest or self.adapter or self.grid or self.evaluate:
                raise ValueError('请在 data 目录选择训练清单并确认已获训练授权。')
            return [
                'train',
                '--consent',
                '--manifest',
                str(manifest),
                '--rank',
                str(self.rank),
                '--steps',
                str(self.steps),
                '--lr',
                str(self.lr),
                '--seed',
                str(self.seed),
            ]
        if self.grid is None or self.manifest:
            raise ValueError('请指定合成网格。')
        plan = self.grid.plan()
        if len(plan.prompts) * len(plan.variants) * plan.repeat * (2 if self.adapter else 1) > 256:
            raise ValueError('单个工作台任务最多生成 256 条样音。')
        args = ['tune']
        if self.adapter:
            if not self.consent:
                raise ValueError('需确认已获使用此适配器的授权。')
            args += ['--lora', str(catalog.adapter_path(self.adapter))]
        if self.evaluate:
            args.append('--evaluate')
        return args


class Jobs:
    def __init__(self):
        self.lock = threading.Lock()
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.current = {}

    def submit(self, req):
        args = req.command()
        with self.lock:
            if self.current.get('active'):
                return None
            self.current = dict(kind=req.kind, active=True, phase='正在预检')
            self.worker.submit(self.execute, args, req.grid)
            return dict(self.current)

    def update(self, **kw):
        with self.lock:
            self.current.update(**kw)

    def execute(self, args, grid):
        success = False
        error = '任务失败，请在终端核对模型、清单和显卡占用。'
        try:
            with tempfile.TemporaryDirectory(prefix='voxlab-') as tmp:
                if grid:
                    path = Path(tmp) / 'plan.json'
                    write_json(path, grid.model_dump())
                    args = [*args, '--config', str(path)]
                # stdout is scanned for progress only. No raw command, private input
                # or traceback is sent to the browser or retained in a job database.
                with subprocess.Popen(
                    ['bash', 'lab.sh', *args],
                    cwd=ROOT,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    errors='replace',
                ) as child:
                    for line in child.stdout:
                        if line.startswith('输出目录 outputs/'):
                            name = line.strip().split('/')[-1]
                            if catalog.RUN.fullmatch(name):
                                self.update(run=name, phase='正在加载模型')
                        elif line.startswith('step '):
                            self.update(phase='正在训练')
                        elif '.wav    ' in line:
                            self.update(phase='正在合成')
                        elif line.startswith('已评估'):
                            self.update(phase='正在评估')
                        elif '流式引擎正在运行' in line or '另一个实验' in line:
                            error = '显卡正被占用。请先结束其他实验或关闭流式引擎。'
                        elif '评估模型' in line or 'setup-eval' in line:
                            error = '请检查本机评估模型和 setup-eval 依赖。'
                        elif '训练预检失败' in line:
                            error = '清单预检失败，未执行更新。请检查音频和对应文字。'
                    success = child.wait() == 0
        finally:
            self.update(active=False, ok=success, phase='任务完成' if success else error)


def create_app():
    jobs = Jobs()
    token = secrets.token_hex(32)

    @asynccontextmanager
    async def lifespan(app):
        yield
        jobs.worker.shutdown(wait=True)

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.jobs = jobs

    @app.middleware('http')
    async def local(request: Request, call_next):
        h = request.headers
        if (
            h.get('host') != HOST
            or h.get('origin', URL) != URL
            or h.get('sec-fetch-site') not in (None, 'none', 'same-origin')
            or (
                request.url.path.startswith('/api/')
                and not secrets.compare_digest(h.get('x-studio', '').encode(), token.encode())
            )
        ):
            return Response(status_code=403)
        if request.method == 'POST':
            if not h.get('content-length', '').isdigit() or int(h['content-length']) > 128 * 1024:
                return Response(status_code=413)
        response = await call_next(request)
        response.headers['Content-Security-Policy'] = (
            "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; "
            "media-src 'self' blob:; form-action 'none'"
        )
        response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse({'detail': '参数无效，请检查取值范围和输入类型。'}, 422)

    @app.get('/')
    def home():
        return HTMLResponse((WEB / 'index.html').read_text().replace('__SESSION__', token))

    @app.get('/app.css')
    def styles():
        return Response((WEB / 'app.css').read_bytes(), media_type='text/css')

    @app.get('/app.js')
    def script():
        return Response((WEB / 'app.js').read_bytes(), media_type='text/javascript')

    @app.get('/favicon.ico')
    def favicon():
        return Response(status_code=204)

    @app.get('/api/library')
    def library():
        data = catalog.library()
        with jobs.lock:
            data['job'] = dict(jobs.current)
        return data

    @app.get('/api/run/{key}')
    def detail(key: str):
        try:
            return catalog.run_detail(key)
        except (OSError, ValueError, KeyError, TypeError):
            return Response(status_code=404)

    @app.get('/api/audio/{key}/{index}/{sha}')
    def audio(key: str, index: int, sha: str):
        try:
            return Response(catalog.audio(key, index, sha), media_type='audio/wav')
        except (OSError, ValueError, KeyError, TypeError):
            return Response(status_code=404)

    @app.post('/api/jobs')
    def submit(job: RequestJob):
        try:
            info = jobs.submit(job)
        except (ValueError, OSError):
            return JSONResponse({'detail': '请检查参数、组合数量、授权和文件完整性。'}, 422)
        if info is None:
            return JSONResponse({'detail': '已有任务正在运行。'}, 409)
        return JSONResponse(info, 202)

    return app


def start(open_browser=False):
    print('本机工作台', URL, '  按 Ctrl+C 关闭')

    class StudioServer(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets)
            if open_browser and self.started:
                subprocess.Popen(
                    [
                        'powershell.exe',
                        '-NoProfile',
                        '-NonInteractive',
                        '-WindowStyle',
                        'Hidden',
                        '-Command',
                        "Start-Process '" + URL + "'",
                    ]
                )

    StudioServer(
        uvicorn.Config(create_app(), host='127.0.0.1', port=18193, access_log=False, proxy_headers=False)
    ).run()
