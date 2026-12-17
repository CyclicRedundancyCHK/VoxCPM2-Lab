"""Run with lab.cmd python examples/stream.py while lab.cmd serve is running."""
import io
import wave

import httpx

from voxlab.__main__ import new_output
from voxlab.paths import local_secret
from voxlab.voice.reference import Reference


def main():
    token = local_secret('gateway')
    if not token:
        raise SystemExit('请在另一个终端运行 lab.cmd serve。')
    auth = {'Authorization': 'Bearer ' + token}
    reference = Reference.default()  # Only the project's synthetic fixture.
    with httpx.Client(base_url='http://127.0.0.1:18192/v1/voice/', headers=auth, timeout=150, trust_env=False) as client:
        result = client.post('profiles',
                             data={'name': '测试音色', 'reference_text': reference.text, 'consent_confirmed': 'true'},
                             files={'file': ('reference.wav', reference.wav, 'audio/wav')})
        profile_id = result.raise_for_status().json()['profile']['id']
        try:
            pcm = io.BytesIO()
            with client.stream('POST', 'tts/stream', json={'text': '远处传来了清脆的风铃声。', 'profile_id': profile_id}) as resp:
                resp.raise_for_status()
                if resp.headers.get('X-Audio-Format') != 'pcm_s16le' or resp.headers.get('X-Audio-Sample-Rate') != '48000':
                    raise RuntimeError('音频格式异常。')
                for block in resp.iter_bytes():
                    pcm.write(block)
            if pcm.tell() < 2 or pcm.tell() % 2:
                raise RuntimeError('PCM 长度异常。')
            target = new_output('http')/'speech.wav'
            with wave.open(str(target), 'wb') as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(48000)
                wav.writeframes(pcm.getvalue())
            print(target)
        finally:
            client.delete('profiles/' + profile_id).raise_for_status()


if __name__ == '__main__':
    main()
