import io
import wave

import numpy as np
import pytest
from voxlab.errors import AppError
from voxlab.voice.audio import normalize_reference
from voxlab.voice.protocol import _tts_sentence_chunks, _voxcpm2_speech_input


def recording(seconds=3, rate=16000, amplitude=0.2):
    t = np.arange(int(seconds * rate)) / rate
    pcm = (np.sin(t * 2 * np.pi * 220) * amplitude * 32767).astype('<i2')
    output = io.BytesIO()
    with wave.open(output, 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm.tobytes())
    return output.getvalue()



@pytest.mark.parametrize('seconds,amplitude,code', [(1, .2, 'VOICE_AUDIO_DURATION'), (31, .2, 'VOICE_AUDIO_LIMIT'), (3, 0, 'VOICE_AUDIO_QUIET')])
def test_reference_limits(seconds, amplitude, code):
    with pytest.raises(AppError) as error:
        normalize_reference(recording(seconds, amplitude=amplitude))
    assert error.value.code == code


@pytest.mark.parametrize('data,code', [(b'', 'VOICE_AUDIO_EMPTY'), (b'not audio', 'VOICE_AUDIO_INVALID'), (b'x' * (20 * 1024 * 1024 + 1), 'VOICE_AUDIO_TOO_LARGE')], ids=['empty', 'invalid', 'oversize'])
def test_invalid_reference(data, code):
    with pytest.raises(AppError) as error:
        normalize_reference(data)
    assert error.value.code == code




@pytest.mark.parametrize('source,spoken', [
    ('Open the blue box and press start.', 'Open the blue box and press start.'),
    ('把blue box放到桌上，再按Start。', '把blue box放到桌上，再按Start。'),
    ('苹果（apple），香蕉 (banana) 都在这里。', '苹果， apple，香蕉， banana，都在这里。'),
    ('(Hello, my friend!) 你好。', 'Hello, my friend! 你好。'),
    ('公式 f(x) 和 (x + y)。', '公式 f(x) 和 (x + y)。'),
    ('Meet Ms. Green and Dr. Li at 4 p.m. today.', 'Meet Miz Green and Doctor Li at 4 p.m. today.'),
    ('The address is 23 Park Dr.', 'The address is 23 Park Dr.'),
    ('23 Park Dr. Turn left.', '23 Park Dr. Turn left.'),
    ('启动Python，然后按 Start。', '启动pie-thon，然后按 Start。'),
    ('再启动 Python。', '再启动 pie-thon.'),
    ('I use Python.', 'I use Python.'),
    ('检查 CPython、Python3 和 Python.org。', '检查 CPython、Python3 和 Python.org。'),
])
def test_english_synthesis_input(source, spoken):
    assert _voxcpm2_speech_input(source) == spoken


@pytest.mark.parametrize('term', ["Python", "Wi-Fi", "don't", "Dr. Li", "Ms. Green", "4 p.m.",
                                  'U.S.', 'e.g.', '1,234.50', '3:15 p.m.',
                                  '（hello, my friend）', '(nice to meet you)'])
def test_streaming_hard_limit_keeps_words_names_and_glosses_whole(term):
    for offset in range(12, 21):
        source = '试' * offset + term + '之后再继续。'
        for parts in ([source], list(source)):
            chunks, rest = [], ''
            for part in parts:
                ready, rest = _tts_sentence_chunks(rest + part, max_chars=20, first_clause=not chunks)
                chunks.extend(ready)
            if rest.strip():
                chunks.append(rest.strip())
            assert any(term in chunk for chunk in chunks), (offset, chunks)
            assert ''.join(chunk.replace(' ', '') for chunk in chunks) == source.replace(' ', '')
            assert all(0 < len(chunk) <= 20 for chunk in chunks)



def test_long_gloss_still_breaks_at_english_word_boundaries():
    words = 'please remember every wonderful afternoon together in the beautiful garden'
    source = '读一读（' + words + '）然后继续。'
    chunks, tail = _tts_sentence_chunks(source, max_chars=20, complete=True)
    assert not tail and max(map(len, chunks)) <= 20
    assert all(any(word in chunk for chunk in chunks) for word in words.split())
    assert '（' not in _voxcpm2_speech_input(chunks[0])


@pytest.mark.parametrize('text,ready', [
    ('稍等，', []),
    ('我们先把窗边那盆植物移到桌上，', ['我们先把窗边那盆植物移到桌上，']),
    ('我们先把窗边那盆植物移到桌上，再看看。', ['我们先把窗边那盆植物移到桌上，再看看。']),
    ('Write down what you see, ', ['Write down what you see,']),
    ('请打开 Wi-Fi，用 USB 连接电脑，', []),
    ('It costs about 1,234.50', []),
    ('这次统计得到的数字是123，000', []),
])
def test_first_clause_requires_an_unambiguous_boundary(text, ready):
    chunks, tail = _tts_sentence_chunks(text, max_chars=80, first_clause=True)
    assert chunks == ready and tail == ('' if ready else text)


def test_complete_text_obeys_chunk_limit_and_preserves_all_characters():
    text = '先开始。' + '轻轻观察叶片的颜色。' * 8 + '云' * 43 + '仔细记好'
    ready, tail = _tts_sentence_chunks(text, max_chars=20, complete=True)
    assert ready[0] == '先开始。'
    assert all(0 < len(chunk) <= 20 for chunk in ready)
    assert ''.join(ready) == text and not tail
    edge = 'a' * 19 + '. next'
    assert _tts_sentence_chunks(edge, max_chars=20) == ([edge[:20]], 'next')


@pytest.mark.parametrize('text,expected', [
    ('Dr. Li counted 3.14 meters.', ['Dr. Li counted 3.14 meters.']),
    ('Meet Ms. Green at 4 p.m. today.', ['Meet Ms. Green at 4 p.m. today.']),
    ('It ends at 4 p.m. Then we leave.', ['It ends at 4 p.m.', 'Then we leave.']),
    ('请问 Dr. Li 读数。 It is 1,234.50.', ['请问 Dr. Li 读数。', 'It is 1,234.50.']),
    ('We meet at 8 A.M. sharp. Come along!', ['We meet at 8 A.M. sharp.', 'Come along!']),
])
def test_english_boundaries_for_http_and_every_append_boundary(text, expected):
    assert _tts_sentence_chunks(text, max_chars=80, complete=True) == (expected, '')
    for cut in range(1, len(text)):
        segments = []
        pending = ''
        for part in (text[:cut], text[cut:]):
            ready, pending = _tts_sentence_chunks(pending + part, max_chars=80, first_clause=not segments)
            segments.extend(ready)
        if pending.strip():
            segments.append(pending.strip())
        assert segments == expected, cut


def test_hard_length_prefers_a_break_before_title_or_number():
    for text, phrase in [('Please walk next to Dr.  Li today.', 'Dr.  Li'),
                         ('The value was 123,456.78 units.', '123,456.78')]:
        chunks, tail = _tts_sentence_chunks(text, max_chars=20, complete=True)
        assert not tail and max(map(len, chunks)) <= 20
        assert any(phrase in chunk for chunk in chunks)

