"""Lightweight NVTX scopes shared by the framework and profiling sessions."""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import cached_property, wraps
import os


NVTX_DOMAIN = "eneuro"
_NO_RANGE = nullcontext()
_PROCESS_ENABLED = os.environ.get("ENEURO_NVTX", "").strip().lower() in {"1", "true", "yes", "on"}
_ACTIVE_NVTX = ContextVar("eneuro_active_nvtx", default=None)


class NVTX:
    """Create scoped annotations without synchronizing CUDA streams."""

    def __init__(self, enabled: bool = False):
        self.enabled = enabled

    @cached_property
    def _provider(self):
        try:
            from nvtx import annotate

            if callable(annotate):
                return "nvtx", annotate
        except Exception:
            pass

        try:
            from cupy.cuda import nvtx
            from cupyx.profiler import time_range

            if nvtx.available:
                return "cupy", time_range
        except Exception:
            pass
        return None, None

    @property
    def backend(self) -> str | None:
        """The annotation provider, if enabled and available."""
        return self._provider[0] if self.enabled else None

    @property
    def domain(self) -> str | None:
        """The named NVTX domain, or None for the default domain."""
        return NVTX_DOMAIN if self.backend == "nvtx" else None

    def range(self, name: str):
        """Return an annotation context, or a no-op when unavailable."""
        if self.enabled:
            backend, factory = self._provider
            if backend == "nvtx":
                return factory(name, domain=NVTX_DOMAIN)
            if backend == "cupy":
                return factory(name)
        return _NO_RANGE


_DEFAULT_NVTX = NVTX(enabled=True)
_PROCESS_NVTX = _DEFAULT_NVTX if _PROCESS_ENABLED else None


def nvtx_enabled() -> bool:
    return _PROCESS_NVTX is not None or _ACTIVE_NVTX.get() is not None


@contextmanager
def nvtx_scope(enabled: bool = True):
    """Enable ranges for work entered on another thread or process."""
    if not enabled or nvtx_enabled():
        yield
        return
    token = _ACTIVE_NVTX.set(_DEFAULT_NVTX)
    try:
        yield
    finally:
        _ACTIVE_NVTX.reset(token)


def nvtx_range(name: str, operation: type | None = None):
    """Annotate a synchronous host region, optionally naming the operation class."""
    markers = _ACTIVE_NVTX.get() or _PROCESS_NVTX
    if markers is None:
        return _NO_RANGE
    if operation is not None:
        name = f"{name}:{operation.__name__}"
    return markers.range(name)


def nvtx_annotate(name: str):
    """Annotate a synchronous function for the duration of its call."""
    def decorate(func):
        @wraps(func)
        def wrapped(*args, **kwargs):
            if not nvtx_enabled():
                return func(*args, **kwargs)
            with nvtx_range(name):
                return func(*args, **kwargs)
        return wrapped
    return decorate
