"""One decoded reference per upstream socket, never a cross-request cache."""

from contextvars import ContextVar
from functools import wraps

_current = ContextVar('voxlab_reference', default=None)


class _Scope:
    active = True
    value = None
    key = None

    def clear(self):
        self.active = False
        self.value = self.key = None


def scoped(handler):
    @wraps(handler)
    async def run(*args, **kwargs):
        scope = _Scope()
        token = _current.set(scope)
        try:
            return await handler(*args, **kwargs)
        finally:
            # Also invalidate child tasks whose context outlives the socket.
            scope.clear()
            _current.reset(token)

    return run


def reuse(resolver):
    @wraps(resolver)
    async def resolve(self, ref_audio_str):
        scope = _current.get()
        if scope is None or not scope.active:
            return await resolver(self, ref_audio_str)
        if scope.key == ref_audio_str and scope.value is not None:
            return scope.value
        result = await resolver(self, ref_audio_str)
        if scope.active:
            scope.key, scope.value = ref_audio_str, result
        return result

    return resolve
