"""Send the causal prefix once, preserving the pinned decoder's window boundaries."""


def prefix(talker, state):
    """Called only while waiting for a non-final VAE group, after appending a patch."""
    pending = state.pending_vae_latents_gpu
    if (state.decode_pad is not None or len(pending) != 1 or talker._vae_decode_every != 3
            or talker._audio_emit_every != 1 or talker._enable_delayed_audio_copy):
        return None

    import torch

    # Match the normal first window's shape, precision and convolution kernels.
    # Causal decoding cannot use the right-hand context in these first samples.
    # Keep all real latents pending for the normal pass and its rolling context.
    patch = pending[0]
    count = patch.shape[0] * int(talker.tts.audio_vae.decode_chunk_size)
    with torch.no_grad():
        window = torch.nn.functional.pad(patch, (0, 0, 0, patch.shape[0] * 2))
        feat = window.unsqueeze(0).transpose(1, 2).contiguous().to(talker._device)
        decoded = talker._run_vae_decode(feat).reshape(-1)
        if decoded.numel() != 3 * count or count <= 0:
            raise RuntimeError('Unexpected VoxCPM2 VAE window size')
        # The graph may overwrite its output before the next device-to-host copy.
        audio = decoded[:count].detach()
        output = audio.clone() if talker._coalesce_audio_d2h else audio.cpu().float()
    state.voxlab_sent_samples = count
    return output


def remaining(state, audio):
    """Trim only samples actually sent, including a two-patch early stop."""
    sent = getattr(state, 'voxlab_sent_samples', 0)
    if not sent:
        return audio
    if audio.numel() <= sent:
        raise RuntimeError('Incomplete VoxCPM2 VAE window')
    state.voxlab_sent_samples = 0
    return audio[sent:]
