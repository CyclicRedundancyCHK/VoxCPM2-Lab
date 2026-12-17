"""Offline speech review. Keep generated transcripts and embeddings in memory only."""

from pathlib import Path
import io
import os
import statistics
import sys
import unicodedata

import numpy as np

from .contracts import digest, read_json, write_json, signature
from .checkpoints import checksum
from .paths import RUNTIME

ASR = 'models--Qwen--Qwen3-ASR-0.6B/snapshots/5eb144179a02acc5e5ba31e748d22b0cf3e303b0'
SPEAKER = 'models--speechbrain--spkrec-ecapa-voxceleb/snapshots/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286'
ASR_HASH = '79d6cbd4c98c7bbffe9db2edac07f56cd6637d0d5944b27f6c2b8353840323ea'
SPK_HASH = '0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2'


def hub():
    roots = (
        [Path(os.environ['VOXLAB_EVAL_HUB'])]
        if os.getenv('VOXLAB_EVAL_HUB')
        else [RUNTIME / 'evaluation-models', Path.home() / '.cache/huggingface/hub']
    )
    if not os.getenv('VOXLAB_EVAL_HUB'):
        # A Windows shared public model cache is mounted by WSL.
        import subprocess

        try:
            home = (
                subprocess.check_output(
                    ['cmd.exe', '/d', '/c', 'echo', '%USERPROFILE%'], stderr=subprocess.DEVNULL, timeout=3
                )
                .decode()
                .strip()
            )
            windows = Path(subprocess.check_output(['wslpath', '-u', home], text=True).strip())
            roots.append(windows / '.cache/huggingface/hub')
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    for root in roots:
        if (root / ASR / 'model.safetensors').is_file() and (
            root / SPEAKER / 'embedding_model.ckpt'
        ).is_file():
            return root
    raise ValueError('缺少离线评估模型。请检查 VOXLAB_EVAL_HUB 和评估模型版本。')


def normalize(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', text).casefold() if c.isalnum())


def error_rate(expected, heard):
    from rapidfuzz.distance import Levenshtein

    target = normalize(expected)
    if not target:
        raise ValueError('评测原文中没有可比较的文字。')
    return Levenshtein.distance(target, normalize(heard)) / len(target)


def waveform(raw):
    from scipy.signal import resample_poly
    import soundfile as sf

    samples, sr = sf.read(io.BytesIO(raw), dtype='float32')
    if samples.ndim != 1 or sr not in (24000, 48000) or not samples.size or not np.isfinite(samples).all():
        raise ValueError('评估需要完整的单声道音频。')
    return resample_poly(samples, 16000, sr).astype('float32')


def asr_model(root, device):
    """Adapt the original Qwen checkpoint names to the pinned Transformers classes."""
    import torch
    from safetensors.torch import load_file
    from transformers import Qwen3ASRConfig, Qwen3ASRForConditionalGeneration, Qwen3ASRProcessor

    cfg = read_json(root / 'config.json')['thinker_config']

    def choose(src, keys):
        return {k: src[k] for k in keys.split()}

    audio = choose(
        cfg['audio_config'],
        'd_model encoder_attention_heads encoder_ffn_dim encoder_layers downsample_hidden_size n_window n_window_infer num_mel_bins output_dim',
    )
    text = choose(
        cfg['text_config'],
        'hidden_size head_dim num_attention_heads num_hidden_layers intermediate_size num_key_value_heads rms_norm_eps vocab_size',
    )
    text['rope_parameters'] = {'rope_type': 'default', 'rope_theta': cfg['text_config']['rope_theta']}
    config = Qwen3ASRConfig(
        text_config=text,
        audio_config=audio,
        tie_word_embeddings=False,
        pad_token_id=151643,
        eos_token_id=[151643, 151645],
    )
    model_keys = {
        'thinker.audio_tower.proj1.': 'model.multi_modal_projector.linear_1.',
        'thinker.audio_tower.proj2.': 'model.multi_modal_projector.linear_2.',
        'thinker.audio_tower.': 'model.audio_tower.',
        'thinker.model.': 'model.language_model.',
        'thinker.lm_head.': 'lm_head.',
    }

    def convert(k):
        for prefix, name in model_keys.items():
            if k.startswith(prefix):
                return name + k[len(prefix) :]
        raise ValueError('未知的 ASR 权重格式。')

    # Build small non-persistent buffers on CPU, allocate large parameters lazily.
    from accelerate import init_empty_weights

    with init_empty_weights():
        model = Qwen3ASRForConditionalGeneration(config)
    state = load_file(str(root / 'model.safetensors'))
    model.load_state_dict({convert(k): v for k, v in state.items()}, strict=True, assign=True)
    model = model.eval().to(device=device, dtype=torch.bfloat16 if device == 'cuda' else torch.float32)
    processor = Qwen3ASRProcessor.from_pretrained(str(root), local_files_only=True)
    return processor, model


class Reviewer:
    def __init__(self, device='cuda'):
        import torch

        root = hub()
        path = root / SPEAKER / 'embedding_model.ckpt'
        if checksum(path) != SPK_HASH or checksum(root / ASR / 'model.safetensors') != ASR_HASH:
            raise ValueError('评估模型的摘要不匹配。')
        sys.path.append(str(RUNTIME / 'evaluation-deps'))
        try:
            from speechbrain.lobes.features import Fbank
            from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
        except ImportError:
            raise RuntimeError('请先运行 lab.cmd setup-eval。') from None
        self.device = device
        self.fbank = Fbank(n_mels=80).to(device)
        self.encoder = ECAPA_TDNN(
            input_size=80,
            channels=[1024, 1024, 1024, 1024, 3072],
            kernel_sizes=[5, 3, 3, 3, 1],
            dilations=[1, 2, 3, 4, 1],
            attention_channels=128,
            lin_neurons=192,
        )
        self.encoder.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        self.encoder.eval().to(device)
        self.processor, self.asr = asr_model(root / ASR, device)

    def embed(self, samples):
        import torch

        with torch.inference_mode():
            x = self.fbank(torch.from_numpy(samples).unsqueeze(0).to(self.device))
            return self.encoder(x - x.mean(dim=1, keepdim=True)).flatten()

    def transcribe(self, samples):
        import torch

        messages = [{'role': 'system', 'content': ''}, {'role': 'user', 'content': [{'type': 'audio'}]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        heard = []
        with torch.inference_mode():
            for block in np.array_split(samples, 1 + (len(samples) - 1) // (25 * 16000)):
                args = self.processor(
                    text=[prompt],
                    audio=[block],
                    sampling_rate=16000,
                    audio_kwargs={'pad_to_multiple_of': 16000},
                    return_tensors='pt',
                ).to(self.device)
                args['input_features'] = args['input_features'].to(self.asr.dtype)
                result = self.asr.generate(**args, do_sample=False, max_new_tokens=448)
                tokens = result[0, args['input_ids'].shape[1] :]
                decoded = self.processor.decode(tokens, skip_special_tokens=False)
                heard.append(decoded.split('<asr_text>')[-1].split('<|im_end|>')[0].split('<|endoftext|>')[0])
        return ''.join(heard)


def rank(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row['variant'], []).append(row)
    ranking = []
    for name, batch in groups.items():
        median = lambda field: round(statistics.median(s[field] for s in batch), 6)
        ranking.append(
            dict(
                variant=name,
                samples=len(batch),
                rtf=median('rtf'),
                cer=round(statistics.mean(s['cer'] for s in batch), 6),
                similarity=median('similarity'),
                flagged=sum(bool(r['limit_reached'] or r['clipped_fraction']) for r in batch),
            )
        )
    return sorted(ranking, key=lambda r: (r['flagged'], r['cer'], -r['similarity'], r['rtf']))


def evaluate(out, reference, prompts, reviewer=None):
    import torch

    report = read_json(out / 'report.json')
    if (
        report['reference_sha256'] != reference.digest()
        or report.get('reference_text_sha256', digest(reference.text.encode()))
        != digest(reference.text.encode())
        or report['prompts_sha256'] != [digest(t.encode()) for t in prompts]
    ):
        raise ValueError('评估原文或参考与实验不一致。')
    metrics = {'asr': ASR, 'speaker': SPEAKER, 'manual': 'NOT_RUN', 'source': signature(report), 'items': []}
    reviewer = reviewer or Reviewer()
    original = reviewer.embed(waveform(reference.wav))
    for row in report['measurements']:
        file = out / row['wav']
        if file.parent != out or file.is_symlink():
            raise ValueError('评估音频摘要不匹配。')
        raw = file.read_bytes()
        if digest(raw) != row['sha256']:
            raise ValueError('评估音频摘要不匹配。')
        audio = waveform(raw)
        heard = reviewer.transcribe(audio)
        similarity = torch.nn.functional.cosine_similarity(original, reviewer.embed(audio), dim=0).item()
        metrics['items'].append(
            {
                **row,
                'cer': round(error_rate(prompts[row['prompt'] - 1], heard), 6),
                'similarity': round(similarity, 6),
            }
        )
        print('已评估', file.name, flush=True)
    metrics['ranking'] = rank(metrics['items'])
    write_json(out / 'quality.json', metrics)
    return metrics
