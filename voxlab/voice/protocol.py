"""VoxCPM2 protocol primitives extracted from the source streaming adapter."""
import asyncio
import re
from typing import Awaitable, Any
from fastapi import HTTPException

REALTIME_PROTOCOL_VERSION = 'yundou.tts.v1'
REALTIME_ENCODING = 'pcm_s16le'
REALTIME_CHANNELS = 1
MAX_APPEND_CHARS = 20_000
_SENTENCE_END = re.compile(r"""[。！？!?；;]+["'”’）)\]】》」』]*|\.(?=\s)""")
_SOFT_BREAK = re.compile(r"[，、,:：]|\s+")
# A comma inside a number is not a stable place to start speaking.
_FIRST_CLAUSE_END = re.compile(r"(?<!\d)，|，(?=\D)|,(?=\s)")
_MIN_FIRST_CLAUSE_CHARS = 12
_LATIN_LETTER = re.compile(r"[A-Za-z]")
_ABBREVIATION = re.compile(
    r"(?<![a-z.])(?:(?P<prefix>mr|mrs|ms|dr|prof|sr|jr|st|e\.g|i\.e)|[ap]\.m)\.$",
    re.IGNORECASE | re.ASCII,
)
_DOTTED_INITIALISM = re.compile(r"(?<![a-z.])(?:[a-z]\.){2,}$", re.IGNORECASE | re.ASCII)
_NONSPACE = re.compile(r"\S")
# Match a prose aside, including an unfinished one at the end of an append.
# An expression such as f(x) or (x + y) retains its mathematical punctuation.
_ENGLISH_GLOSS = re.compile(
    r"(?<![A-Za-z0-9_])[(（]\s*(?:(?P<words>[A-Za-z][A-Za-z0-9\s'’.,?!:;‐‑–-]*)"
    r"(?P<close>[)）]|\Z)|\Z)"
)
_PAUSES = "，,、。！？!?；;：:.…"
# Spoken title forms retain the distinction between Ms., Miss and Mrs.
_NAME_TITLE = re.compile(r"(?<![A-Za-z0-9_.])(?:Dr|Ms)\.(?=[ \t]+[A-Z][a-z'’])")
_NUMBERED_STREET = re.compile(r"\b\d+[A-Za-z]?(?:[ \t]+[A-Z][\w'’-]*){1,5}[ \t]+$")
_HAN = re.compile(r"[\u3400-\u9fff]")
_PYTHON_NAME = re.compile(r"(?<![A-Za-z0-9_.])Python(?![A-Za-z0-9_]|\.[A-Za-z0-9])(?P<stop>。)?")
_SPOKEN_UNIT = re.compile(
    r"(?:mr|mrs|ms|dr|prof|sr|jr|st)\.(?:[ \t]+[a-z'’‐‑-]*)?"
    r"|\d+(?:[,，.:]\d+)*[,，.:]?(?:[ \t]+(?:[ap](?:\.(?:m\.?)?)?)?)?(?![a-z0-9])"
    r"|(?:[a-z]\.)+(?:[a-z](?=\.|\Z))?"
    r"|[a-z0-9]+(?:['’.‐‑-][a-z0-9]+)*['’‐‑-]?",
    re.IGNORECASE | re.ASCII,
)


def _continues_abbreviation(text: str, period: int) -> bool:
    token = _ABBREVIATION.search(text, max(0, period - 5), period + 1)
    if token is None:
        return _DOTTED_INITIALISM.search(text, max(0, period - 15), period + 1) is not None
    if token['prefix']:
        return True
    # A clock suffix can also end a sentence. With only trailing whitespace
    # available, keep it pending until the next append or the final commit.
    following = _NONSPACE.search(text, period + 1)
    return following is None or not following.group().isupper()


def _length_break(text: str, start: int, limit: int, *, complete: bool) -> int:
    last_break = start
    protected = text[limit - 1] == '.' and _continues_abbreviation(text, limit - 1)
    for soft in _SOFT_BREAK.finditer(text, start, limit):
        pos = soft.start()
        if pos > start and text[pos - 1] == '.' and _continues_abbreviation(text, pos - 1):
            protected = True
            continue
        if (text[pos] in ',，' and pos > start and pos + 1 < len(text)
                and text[pos - 1].isdigit() and text[pos + 1].isdigit()):
            protected = True
            continue
        last_break = soft.end()
    cut = limit
    if last_break > start and (protected or last_break - start >= (limit - start) // 2):
        cut = last_break
    # Keep a word, name or time expression together even when it directly
    # follows Chinese. An append can finish midway through the unit.
    for unit in _SPOKEN_UNIT.finditer(text, start, min(len(text), limit + limit - start + 1)):
        if unit.start() >= cut:
            break
        pending = not complete and cut == len(text) == unit.end()
        if cut < unit.end() or pending:
            if unit.start() > start:
                return unit.start()
            if pending:
                return start  # One more character (or commit) resolves the boundary.
            return min(unit.end(), limit)  # Bounded progress for an oversized token.
    return cut


def _voxcpm2_speech_input(text: str) -> str:
    """Prepare spoken punctuation and readings; never add a VoxCPM2 style prompt."""
    parts = []
    start = 0
    for match in _ENGLISH_GLOSS.finditer(text):
        if not match['words']:
            continue
        before = text[start:match.start()]
        previous = before.rstrip()
        parts.append(previous + '， ' if previous and previous[-1] not in _PAUSES else before)
        words = match['words'].strip()
        parts.append(words)
        start = match.end()
        following = _NONSPACE.search(text, start)
        if following and words[-1] not in _PAUSES:
            start = following.start()
            if following[0] not in _PAUSES:
                parts.append('，')
    spoken = ''.join(parts) + text[start:]
    def spoken_title(match):
        if match[0] == 'Ms.':
            return 'Miz'
        if _NUMBERED_STREET.search(spoken, max(0, match.start() - 80), match.start()):
            return match[0]
        return 'Doctor'

    spoken = _NAME_TITLE.sub(spoken_title, spoken)
    # This name was inconsistently pronounced in mixed Mandarin sentences.
    # Keep the pronunciation aid out of pure English, identifiers and the UI.
    if _HAN.search(spoken):
        spoken = _PYTHON_NAME.sub(lambda m: 'pie-thon.' if m['stop'] else 'pie-thon', spoken)
    return spoken


def _tts_sentence_chunks(buffered_text: str, *, max_chars: int, first_clause: bool = False,
                         complete: bool = False) -> tuple[list[str], str]:
    """Split stable spans. Only a complete HTTP input can pack follow-on sentences."""
    max_chars = max(20, int(max_chars))
    chunks: list[str] = []
    size = len(buffered_text)
    # Only use the mask to locate cuts. An aside may contain its own comma
    # or period. Yield slices of the unmodified text for SSE and synthesis.
    boundaries = buffered_text
    if '(' in boundaries or '（' in boundaries:
        # A long parenthetical sentence still needs real word boundaries.
        boundaries = _ENGLISH_GLOSS.sub(lambda m: 'a' * len(m[0]) if len(m[0]) <= max_chars else m[0],
                                        boundaries)
    start = group_start = 0
    while start < size:
        limit = min(size, start + max_chars)
        # One lookahead character lets a period at the limit see the next space.
        lookahead = min(size, limit + 1)
        match = _SENTENCE_END.search(boundaries, start, lookahead)
        while (match is not None and boundaries[match.start()] == '.'
               and _continues_abbreviation(boundaries, match.start())):
            match = _SENTENCE_END.search(boundaries, match.end(), lookahead)
        if match is None and first_clause and not chunks:
            match = _FIRST_CLAUSE_END.search(boundaries, start + _MIN_FIRST_CLAUSE_CHARS, lookahead)
            # A late comma in a code-switching sentence can strand a short
            # English name in the next request. Keep its bilingual context.
            if (match and _HAN.search(buffered_text, start, match.end())
                    and _LATIN_LETTER.search(buffered_text, start, match.end())):
                match = None
        if match is not None and match.end() <= limit:
            end = match.end()
        elif limit - start == max_chars:
            if not complete and limit == size:
                # Look ahead across append boundaries before flushing a hard cut.
                return chunks, buffered_text[start:]
            cut = limit
            if limit < size and boundaries[limit] in _PAUSES + '"\'”’）)]】》」』':
                # Keep a few words with trailing punctuation, even when the
                # sentence terminator is the first character over the limit.
                cut = limit - max_chars // 4
            end = _length_break(boundaries, start, cut, complete=complete)
            if end == start:
                return chunks, buffered_text[start:]
        elif complete:
            end = size
        else:
            return chunks, buffered_text[start:]
        chunk = buffered_text[start:end].strip()
        if chunk:
            # Keep the first sentence independent. Pack later non-Latin spans
            # verbatim, keeping their original spacing and punctuation.
            if (complete and len(chunks) >= 2 and end - group_start <= max_chars
                    and not _LATIN_LETTER.search(buffered_text, group_start, end)):
                chunks[-1] = buffered_text[group_start:end].strip()
            else:
                chunks.append(chunk)
                group_start = start
        start = end
        while start < size and buffered_text[start].isspace():
            start += 1
    return chunks, ""


def _bearer_header(value: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {value}"} if value else {}


async def _acquire_slot(slot: asyncio.Semaphore, timeout_seconds: float) -> None:
    try:
        async with asyncio.timeout(timeout_seconds):
            await slot.acquire()
    except TimeoutError as exc:
        raise HTTPException(
            status_code=429,
            detail="Voice inference queue is busy; retry shortly",
            headers={"Retry-After": str(max(1, int(timeout_seconds)))},
        ) from exc


async def _bounded_cleanup(operation: Awaitable[Any], timeout: float) -> bool:
    """Do not let a broken transport hold a local inference lease forever."""
    task = asyncio.ensure_future(operation)

    def consume_result(done: asyncio.Future[Any]) -> None:
        if not done.cancelled():
            done.exception()

    task.add_done_callback(consume_result)
    try:
        done, _ = await asyncio.wait({task}, timeout=max(0, timeout))
    except BaseException:
        task.cancel()
        raise
    if not done:
        task.cancel()
        return False
    return not task.cancelled() and task.exception() is None


