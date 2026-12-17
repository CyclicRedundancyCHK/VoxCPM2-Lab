"""Restrict speech patches to this project's pinned, single-model vLLM-Omni venv."""
import importlib.metadata
from pathlib import Path
import sysconfig
from tempfile import NamedTemporaryFile

from scripts.voxcpm2 import patch_cancellation

POLICY = 'voxlab-v5-causal-first-patch'
TALKER = 'model_executor/models/voxcpm2/voxcpm2_talker.py'
SPEECH = 'entrypoints/openai/serving_speech.py'
SESSION_HOOKS = {
    'entrypoints/openai/serving_speech.py': ('reuse',
        '    async def _resolve_ref_audio(self, ref_audio_str: str) -> tuple[list[float], int]:'),
    'entrypoints/openai/serving_speech_stream.py': ('scoped',
        '    async def handle_session(self, websocket: WebSocket) -> None:'),
}
CHANGES = (
    # _put_resolved_ref_audio() returns immediately with a zero entry limit.
    ('entrypoints/openai/serving_speech.py', '_REF_AUDIO_RESOLVE_CACHE_MAX_ENTRIES = 256',
     '_REF_AUDIO_RESOLVE_CACHE_MAX_ENTRIES = 0  # VoxLab: ephemeral references'),
    # The pinned speech handler advertises a constant 24 kHz even when the
    # dedicated VoxCPM2 decoder emits 48 kHz. This changes metadata only.
    ('entrypoints/openai/serving_speech_stream.py', '_PCM_SAMPLE_RATE = 24000',
     '_PCM_SAMPLE_RATE = 48000  # VoxLab: VoxCPM2 output rate'),
    # An unbounded Queue.get can keep the Python signal handler from running
    # before the controller's five-second grace period expires on WSL.
    ('engine/stage_engine_core_proc.py', '            engine_core.run_busy_loop()',
     '''            from scripts.voxcpm2.patch_runtime import run_interruptible
            run_interruptible(engine_core)'''),
)

# Use the existing top-level tensor transport instead of constructing a Python
# float and a msgpack entry for every reference sample. Rebuild the original
# pair on the GPU worker before it reaches the stock encoder. Non-voice-clone
# calls and offline list inputs still use the upstream representation.
FAST_PATH = {
    SPEECH: (
        ('        wav_list = wav_np.tolist()',
         '''        wav_list = (torch.from_numpy(wav_np) if self._tts_model_type == "voxcpm2"
                    else wav_np.tolist())  # VoxLab: tensor reference'''),
    ),
    TALKER: (
        ('import torch.nn as nn',
         '''import torch.nn as nn  # VoxLab
from scripts.voxcpm2 import first_audio as _voxlab_audio'''),
        ('                state.decode_pad = None',
         '''                state.decode_pad = None  # VoxLab: reset on fresh prefill
                state.pending_vae_latents_gpu.clear()
                state.voxlab_sent_samples = 0'''),
        ('            if not is_stopping and len(state.pending_vae_latents_gpu) < vae_decode_every:',
         '''            if not is_stopping and len(state.pending_vae_latents_gpu) < vae_decode_every:  # VoxLab scalar
                early = _voxlab_audio.prefix(self, state)
                if early is not None:
                    return early'''),
        ('                if not is_stopping and len(state.pending_vae_latents_gpu) < vae_decode_every:',
         '''                if not is_stopping and len(state.pending_vae_latents_gpu) < vae_decode_every:  # VoxLab batch
                    early = _voxlab_audio.prefix(self, state)
                    if early is not None:
                        outputs[state.request_id] = early
                        continue'''),
        ('            new_audio = audio[pad_frames * dcs : (pad_frames + n_new) * dcs]',
         '''            new_audio = _voxlab_audio.remaining(
                state, audio[pad_frames * dcs : (pad_frames + n_new) * dcs]
            )'''),
        ('                    new_audio = audio[pad_frames * dcs : (pad_frames + n_new) * dcs]',
         '''                    new_audio = _voxlab_audio.remaining(
                        state, audio[pad_frames * dcs : (pad_frames + n_new) * dcs]
                    )'''),
        # Match _capture_unified_decode_graph: the normal estimator may itself
        # replay an Inductor graph, which CUDA forbids inside another capture.
        ('            graph = self._capture_cfm_graph(mu, cond, batch_size=batch_size, dit_hidden=dit_hidden)',
         '''            decoder = self.tts.feat_decoder
            saved_estimator = decoder.estimator
            try:
                if self._enable_unified_decode_graph:
                    decoder.estimator = self._voxcpm2_compile_unified_capture_estimator(saved_estimator)
                graph = self._capture_cfm_graph(mu, cond, batch_size=batch_size, dit_hidden=dit_hidden)
            finally:
                decoder.estimator = saved_estimator'''),
        ('            additional["prompt_audio"] = [[ref_audio, ref_sr]]',
         '''            if isinstance(ref_audio, torch.Tensor) and ref_audio.ndim == 1:
                additional["voxlab_prompt_pcm"] = ref_audio
                additional["voxlab_prompt_sr"] = int(ref_sr)
            else:
                additional["prompt_audio"] = [[ref_audio, ref_sr]]'''),
        ('            additional["reference_audio"] = [[ref_audio, ref_sr]]',
         '''            samples = ref_audio.tolist() if isinstance(ref_audio, torch.Tensor) else ref_audio
            additional["reference_audio"] = [[samples, ref_sr]]'''),
        ('            prompt_audio = info_dict.get("prompt_audio")',
         '''            if "voxlab_prompt_pcm" in info_dict:
                prompt_audio = (info_dict["voxlab_prompt_pcm"].cpu(), int(info_dict["voxlab_prompt_sr"]))
            else:
                prompt_audio = info_dict.get("prompt_audio")'''),
        # The unified graph only handles decode. The single-request prefill
        # tail has a fixed shape too. Use the stock solver and its own graph
        # buffers there without disabling batched decoding or changing RNG.
        ('        pred_feat = self._run_cfm_for_state(state, dit_h, prefix_feat_cond.transpose(1, 2).contiguous())',
         '''        prefill_cond = prefix_feat_cond.transpose(1, 2).contiguous()
        if (self._enable_unified_decode_graph and self._cfm_buffers is not None
                and not self._deterministic_cfm_noise and dit_h.shape[0] == 1 and dit_h.is_cuda):
            pred_feat = self._run_cfm_cuda_graph(dit_h, prefill_cond).transpose(1, 2)
        else:
            pred_feat = self._run_cfm_for_state(state, dit_h, prefill_cond)'''),
    ),
}


def run_interruptible(core):
    """Wake only this worker's idle input wait. Preserve non-blocking drains."""
    from queue import Empty
    inbox = core.input_queue
    get = inbox.get

    def receive(block=True, timeout=None):
        if not block or timeout is not None:
            return get(block=block, timeout=timeout)
        while True:
            try:
                return get(timeout=0.5)
            except Empty:
                continue

    inbox.get = receive
    try:
        core.run_busy_loop()
    finally:
        del inbox.get


def _target(name):
    root = Path(sysconfig.get_path('purelib'))/'vllm_omni'
    path = root/name
    patch_cancellation.require_owned_environment(path.resolve())
    if path.resolve() != path or not path.is_file():
        raise RuntimeError('Unexpected speech module location')
    return path


def _check_version():
    if importlib.metadata.version('vllm-omni') != patch_cancellation.SUPPORTED_VERSION:
        raise RuntimeError('Unexpected vLLM-Omni version')


def _rewrite(source, old, new):
    if ('\n' + source + '\n').count('\n' + new + '\n') == 1 and old not in source:
        return source
    if new in source or source.splitlines().count(old) != 1:
        raise RuntimeError('Unexpected upstream runtime source')
    return patch_cancellation.replace_once(source, old, new, 'speech runtime policy')


def apply_policy(name, source, old, new):
    source = _rewrite(source, old, new)
    if name in SESSION_HOOKS:
        hook, target = SESSION_HOOKS[name]
        prefix = ('    from scripts.voxcpm2.session_reference import '+hook+' as _voxlab_'+hook+
                  '\n    @_voxlab_'+hook+'\n')
        if source.splitlines().count(target) != 1:
            raise RuntimeError('Unexpected upstream method signature')
        if prefix + target not in source:
            if '_voxlab_'+hook in source:
                raise RuntimeError('Incomplete session policy')
            source = source.replace(target,prefix+target,1)
    return source


def fast_path(name, source):
    for old, new in FAST_PATH.get(name, ()):
        lines = source.splitlines()
        if source.count(new) == 1 and old not in lines:
            continue
        if new in source or lines.count(old) != 1:
            raise RuntimeError('Unexpected VoxCPM2 prefill implementation')
        index = lines.index(old)
        lines[index] = new
        source = '\n'.join(lines) + ('\n' if source.endswith('\n') else '')
    return source


def modules():
    for name, old, new in (*CHANGES, (TALKER, None, None)):
        path = _target(name)
        source = path.read_text(encoding='utf-8')
        updated = apply_policy(name, source, old, new) if old is not None else source
        yield path, source, fast_path(name, updated)


def verify():
    _check_version()
    talker = _target('model_executor/models/voxcpm2/voxcpm2_talker.py').read_text()
    for expected in ('self._inference_timesteps = 10', 'self._cfg_value = 2.0',
                     'self._sample_rate = getattr(self.config, "sample_rate", 48000)'):
        if [line.strip() for line in talker.splitlines()
                if line.strip().startswith(expected.split(' = ')[0] + ' = ')] != [expected]:
            raise RuntimeError('流式后端与声明的采样参数不一致。')
    for path, source, updated in modules():
        if updated != source:
            raise RuntimeError('流式音频补丁未安装，请执行 lab.cmd setup。')
        if path.name == 'serving_speech_stream.py' and patch_cancellation.MARKER not in source:
            raise RuntimeError('缺少流式取消补丁。')


def main():
    _check_version()
    patch_cancellation.main()
    changes = []
    for path, source, updated in modules():
        if updated != source:
            compile(updated, str(path), 'exec')
            changes.append((path, source, updated))
    for path, source, updated in changes:
        backup = path.with_suffix('.py.voxlab-original')
        if not backup.exists():
            with backup.open('x', encoding='utf-8') as f:
                f.write(source)
        with NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as f:
            f.write(updated)
        Path(f.name).replace(path)
    verify()


if __name__ == '__main__':
    main()
