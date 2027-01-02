"""Values that are built when they are read."""

from __future__ import annotations

import os
from threading import RLock
from typing import TYPE_CHECKING, Generic, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable

_T = TypeVar("_T")

#: Held while a value is built. The expressions are memoized by ``id``, so two threads
#: must not build one value twice: the discarded expression would leave its ``id`` to
#: another one. One value can need others, in any order, so all share one lock.
BUILD_LOCK = RLock()

# A child process would wait forever for a thread of its parent that builds a value.
if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=BUILD_LOCK.acquire,
        after_in_parent=BUILD_LOCK.release,
        after_in_child=BUILD_LOCK.release,
    )


class Deferred(Generic[_T]):
    """A value that is built at the first call and then kept."""

    __slots__ = ("_pending", "_value")

    def __init__(self, build: Callable[..., _T], *args: object) -> None:
        self._pending: tuple[Callable[..., _T], tuple[object, ...]] | None = (
            build,
            args,
        )
        self._value: _T | None = None

    def __call__(self) -> _T:
        if self._pending is not None:
            with BUILD_LOCK:
                pending = self._pending
                if pending is not None:
                    build, args = pending
                    self._value = build(*args)
                    self._pending = None
        return self._value  # type: ignore[return-value]
