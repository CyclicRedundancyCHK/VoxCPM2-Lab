"""Real GPU acceptance with generated references, an ephemeral profile store and loopback API."""
import asyncio
from contextlib import nullcontext
import hashlib
import io
import json
import secrets
from pathlib import Path
import socket
import time
import wave

import httpx
import uvicorn
from websockets.asyncio.client import connect
from .gateway import create_app


class Server(uvicorn.Server):
    def capture_signals(self):
        return nullcontext()


def wav_bytes(pcm):
    output = io.BytesIO()
    with wave.open(output, 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(48000)
        wav.writeframes(pcm)
    return output.getvalue()


async def check_isolation(uri, auth, profile_id, output, slots):
    """Use identical downstream IDs on two connections. Only A may be cleared."""
    async def send(ws, kind, **extra):
        await ws.send(json.dumps({'type':kind, **extra}))

    async def first_frame(ws):
        while True:
            event = json.loads(await ws.recv())
            assert event['type'] not in ('playback.clear','error','speech.cancelled','session.done')
            assert event['request_id'] == 'shared'
            if event['type'] == 'audio.chunk':
                data = await ws.recv()
                assert isinstance(data, bytes) and len(data) == event['byte_length'] and not len(data) % 2
                assert event['audio_sequence_id'] == 0
                return data

    async with (asyncio.timeout(150),
                connect(uri, additional_headers=auth, proxy=None) as a,
                connect(uri, additional_headers=auth, proxy=None) as b):
        for ws in (a, b):
            assert json.loads(await ws.recv())['type'] == 'session.ready'
            await send(ws, 'session.configure', profile_id=profile_id)
            assert json.loads(await ws.recv())['type'] == 'session.configured'
        await send(a, 'session.configure', profile_id='missing-profile')
        await send(a, 'text.append', request_id='invalid', sequence_id=0, text='不应合成。')
        await send(a, 'text.commit', request_id='invalid')
        for _ in range(3):
            assert json.loads(await a.recv())['type'] == 'error'
        await send(a, 'session.configure', profile_id=profile_id)
        assert json.loads(await a.recv())['type'] == 'session.configured'

        await send(a, 'text.append', request_id='shared', sequence_id=0,
                   text='我们正在进行两个连接的同时合成测试，第一条语音要中途停止，第二条语音应当继续播放。')
        await send(b, 'text.append', request_id='shared', sequence_id=0,
                   text='窗外的小鸟从一棵树飞到另一棵树，河面上吹过一阵微风，草地上散落着几片金黄色的树叶。')
        await send(b, 'text.commit', request_id='shared')
        _, first = await asyncio.gather(first_frame(a), first_frame(b))
        assert slots.locked(), 'Both requests must be active at cancellation'
        await send(a, 'speech.cancel', request_id='shared')
        cleared = False
        while True:
            raw = await a.recv()
            if isinstance(raw, bytes):
                assert not cleared
                continue
            event = json.loads(raw)
            assert event['request_id'] == 'shared' and event['type'] not in ('error','session.done')
            if event['type'] == 'playback.clear':
                cleared = True
            if event['type'] == 'speech.cancelled':
                assert cleared and event['upstream_acknowledged'] is True
                break
        pcm = bytearray(first)
        frames = 1
        while True:
            event = json.loads(await b.recv())
            assert event['request_id'] == 'shared' and event['type'] not in ('playback.clear','error','speech.cancelled')
            if event['type'] == 'audio.chunk':
                data = await b.recv()
                assert isinstance(data, bytes) and len(data) == event['byte_length'] and not len(data) % 2
                assert event['audio_sequence_id'] == frames
                pcm.extend(data)
                frames += 1
            if event['type'] == 'session.done':
                assert frames > 1 and event['status'] == 'completed' and event['final_audio_sequence_id'] == frames-1
                break
        (output/'concurrent-survivor.wav').write_bytes(wav_bytes(pcm))
        return {'status':'PASS','failed_switch_blocked':True,'same_client_id':True,
                'both_active':True, 'cancel_ack':True,'survivor_frames':frames,'survivor_bytes':len(pcm),
                'survivor_sha256':hashlib.sha256(pcm).hexdigest()}


async def run_smoke(output: Path, timing=None):
    from .contracts import stream_contract
    token = secrets.token_hex(32)
    app = create_app(token)
    auth = {'Authorization': 'Bearer ' + token}
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP)
    listener.bind(('127.0.0.1', 0))
    listener.listen(128)
    port = listener.getsockname()[1]
    server = Server(uvicorn.Config(app, host='127.0.0.1', port=port, access_log=False,
                                  log_level='critical', log_config=None, ws_max_size=262144))
    server_task = asyncio.create_task(server.serve(sockets=[listener]))
    report = {**stream_contract(), 'startup': timing, 'real_model': 'openbmb/VoxCPM2', 'reference': 'model_generated',
              'human_listening': 'NOT_RUN', 'real_person_similarity': 'NOT_RUN', 'device': 'NOT_RUN'}
    profile_id = None
    started = time.monotonic()
    try:
        while not server.started:
            if server_task.done():
                await server_task
                raise RuntimeError('Temporary API failed to start')
            await asyncio.sleep(.05)
        async with httpx.AsyncClient(base_url=f'http://127.0.0.1:{port}', headers=auth, timeout=150, trust_env=False) as client:
            async with asyncio.timeout(240):
                while True:
                    status = await client.get('/v1/voice/status')
                    if status.json().get('upstream_reachable'):
                        break
                    await asyncio.sleep(2)

            async def synth(label, text, profile=None):
                pcm = bytearray()
                beginning = time.monotonic()
                first = None
                chunks = 0
                async with client.stream('POST', '/v1/voice/tts/stream', json={'text': text, 'profile_id':profile}) as response:
                    if response.status_code != 200:
                        raise RuntimeError(label + ': HTTP ' + str(response.status_code))
                    assert response.headers['x-audio-sample-rate'] == '48000'
                    async for chunk in response.aiter_bytes():
                        if chunk:
                            first = first or time.monotonic()
                            pcm.extend(chunk)
                            chunks += 1
                assert len(pcm) > 48000 and len(pcm) % 2 == 0
                (output / (label + '.wav')).write_bytes(wav_bytes(bytes(pcm)))
                report[label] = {'status':'PASS', 'first_audio_ms':round((first-beginning)*1000),
                                 'elapsed_ms':round((time.monotonic()-beginning)*1000), 'bytes':len(pcm),
                                 'duration_seconds':round(len(pcm)/96000,3), 'chunks':chunks,
                                 'sha256':hashlib.sha256(pcm).hexdigest()}
                print(json.dumps({'completed':label, **report[label]}), flush=True)
                return bytes(pcm)

            reference_text = '你好，欢迎试听。这是一段用于测试声音克隆的合成录音。'
            reference = await synth('default', reference_text)
            created = await client.post('/v1/voice/profiles', data={'name':'Synthetic model reference',
                'reference_text':reference_text, 'consent_confirmed':'true'},
                files={'file':('synthetic.wav', wav_bytes(reference), 'audio/wav')})
            if created.status_code != 201:
                raise RuntimeError('Profile creation: HTTP ' + str(created.status_code))
            profile_id = created.json()['profile']['id']
            report['enrollment'] = {'status':'PASS', 'reference_seconds':created.json()['profile']['duration_seconds']}
            await synth('clone-http', '欢迎使用声音实验室。声音克隆和流式合成已经接通。', profile_id)
            uri = f'ws://127.0.0.1:{port}/v1/voice/tts/stream/ws'
            async with connect(uri, additional_headers=auth, proxy=None, max_size=4*1024*1024) as ws:
                async def event(kind):
                    async with asyncio.timeout(150):
                        while True:
                            raw = await ws.recv()
                            if isinstance(raw, bytes):
                                continue
                            value = json.loads(raw)
                            if value['type'] == 'error':
                                raise RuntimeError('WebSocket reported an error')
                            if value['type'] == kind:
                                return value
                await event('session.ready')
                await ws.send(json.dumps({'type':'session.configure', 'profile_id':profile_id}))
                await event('session.configured')
                beginning = time.monotonic()
                await ws.send(json.dumps({'type':'text.append','request_id':'live-stream','sequence_id':0,
                                          'text':'我们先听一听下面这句英文怎么读，'}))
                pcm, frames, segments = bytearray(), 0, 0
                async def collect_until(kind):
                    nonlocal frames, segments
                    first_pcm = expected_bytes = None
                    async with asyncio.timeout(150):
                        while True:
                            raw = await ws.recv()
                            if isinstance(raw, bytes):
                                assert raw and len(raw) == expected_bytes and len(raw) % 2 == 0
                                first_pcm = first_pcm or time.monotonic()
                                pcm.extend(raw)
                                frames += 1
                                expected_bytes = None
                                continue
                            value = json.loads(raw)
                            assert value['type'] not in {'error', 'playback.clear', 'speech.cancelled'}
                            if value['type'] == 'audio.chunk':
                                assert expected_bytes is None and value['audio_sequence_id'] == frames
                                expected_bytes = value['byte_length']
                            if value['type'] == 'audio.end':
                                segments += 1
                            if value['type'] == kind:
                                assert value['request_id'] == 'live-stream' and value['status'] == 'completed'
                                assert value['final_audio_sequence_id'] == frames-1 and expected_bytes is None
                                assert first_pcm is not None
                                return first_pcm

                first = await collect_until('audio.end')
                await asyncio.sleep(1.35)
                free_while_paused = app.state.voices.slots._value
                assert free_while_paused == 2
                resumed = time.monotonic()
                await ws.send(json.dumps({'type':'text.append','request_id':'live-stream','sequence_id':1,
                                          'text':'Meet Ms. Green at 4 p.m. today.'}))
                await ws.send(json.dumps({'type':'text.commit','request_id':'live-stream'}))
                resumed_pcm = await collect_until('session.done')
                assert segments == 2
                (output/'clone-websocket.wav').write_bytes(wav_bytes(bytes(pcm)))
                report['websocket']={'status':'PASS','pcm_before_commit':True,'pcm_before_second_append':True,
                                     'first_audio_ms':round((first-beginning)*1000),
                                     'resume_first_audio_ms':round((resumed_pcm-resumed)*1000),
                                     'free_slots_while_paused':free_while_paused,'segments':segments,
                                     'elapsed_ms':round((time.monotonic()-beginning)*1000),'frames':frames,'bytes':len(pcm)}
                print(json.dumps({'completed':'websocket',**report['websocket']}),flush=True)
                await ws.send(json.dumps({'type':'text.append','request_id':'cancel-me','sequence_id':0,'text':'这是一段需要中途停止的测试语音。'*8}))
                await event('audio.start')
                await ws.send(json.dumps({'type':'speech.cancel','request_id':'cancel-me'}))
                await event('playback.clear')
                async with asyncio.timeout(10):
                    while True:
                        raw=await ws.recv()
                        assert not isinstance(raw,bytes), 'PCM after playback.clear'
                        cancelled = json.loads(raw)
                        if cancelled['type']=='speech.cancelled':
                            assert cancelled['upstream_acknowledged'] is True
                            break
                await ws.send(json.dumps({'type':'text.append','request_id':'after-cancel','sequence_id':0,'text':'取消后可以继续合成。'}))
                await ws.send(json.dumps({'type':'text.commit','request_id':'after-cancel'}))
                done=await event('session.done')
                assert done['request_id']=='after-cancel' and done['status']=='completed'
                report['cancel_and_reuse']={'status':'PASS','no_pcm_after_clear':True, 'upstream_acknowledged':True,
                                            'remote_compute_abort_measured':False}
                print(json.dumps({'completed':'cancel_and_reuse','status':'PASS'}),flush=True)
            report['isolation'] = await check_isolation(uri, auth, profile_id, output, app.state.voices.slots)
            print(json.dumps({'completed':'isolation', **report['isolation']}),flush=True)
            deleted=await client.delete('/v1/voice/profiles/'+profile_id)
            assert deleted.status_code==200
            denied=await client.post('/v1/voice/tts/stream',json={'text':'测试','profile_id':profile_id})
            assert denied.status_code==404
            report['delete_and_deny']={'status':'PASS'}
            assert app.state.voices.slots._value==2
            report['status']='PASS'
    except BaseException as exc:
        report['status']='FAILED'
        report['failure_type']=type(exc).__name__
        # Fixed diagnostic only; do not serialize request bodies or credentials.
        print(json.dumps({'status':'FAILED','failure_type':type(exc).__name__}),flush=True)
        raise
    finally:
        report['total_seconds']=round(time.monotonic()-started,2)
        (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        server.should_exit=True
        await server_task
        listener.close()
        print(json.dumps({'report':str(output/'report.json')}),flush=True)
