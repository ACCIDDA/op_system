"""Values of expanded transitions that are built when they are read."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Generic, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable, ItemsView, Iterator, ValuesView
    from typing import Self

_T = TypeVar("_T")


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
        # One read and one write, in this order, so that threads can share the value.
        pending = self._pending
        if pending is not None:
            build, args = pending
            self._value = build(*args)
            self._pending = None
        return self._value  # type: ignore[return-value]


class TransitionRecord(dict[str, Any]):  # ruff: ignore[subclass-builtin]
    """An expanded transition whose ``rate`` text is written when it is read.

    A sum in a rate has one term for each summed coordinate, and each cell has its own
    text, so writing all of them can take most of the time of a compilation. Each method
    that gives out values writes the text first. A copy is a plain ``dict``.
    """

    __slots__ = ("_rate",)

    def __init__(self, record: dict[str, Any], rate: Callable[[], str]) -> None:
        super().__init__(record)
        self._rate: Callable[[], str] | None = rate

    def _filled(self) -> None:
        rate = self._rate
        if rate is not None:
            super().__setitem__("rate", rate())
            self._rate = None

    def __getitem__(self, key: str) -> Any:  # ruff: ignore[any-type]
        if key == "rate":
            self._filled()
        return super().__getitem__(key)

    def __setitem__(self, key: str, value: object) -> None:
        self._filled()
        super().__setitem__(key, value)

    def __delitem__(self, key: str) -> None:
        self._filled()
        super().__delitem__(key)

    # ``dict(record)`` and ``{**record}`` use ``keys`` and ``__getitem__`` only if the
    # class has its own ``__iter__``. They read the stored values otherwise.
    def __iter__(self) -> Iterator[str]:
        return super().__iter__()

    def get(self, key: str, default: Any = None) -> Any:  # ruff: ignore[any-type]
        if key == "rate":
            self._filled()
        return super().get(key, default)

    def items(self) -> ItemsView[str, Any]:  # type: ignore[override]
        self._filled()
        return super().items()

    def values(self) -> ValuesView[Any]:  # type: ignore[override]
        self._filled()
        return super().values()

    def copy(self) -> dict[str, Any]:
        return dict(self)

    def pop(self, *args: Any) -> Any:  # ruff: ignore[any-type]
        self._filled()
        return super().pop(*args)

    def popitem(self) -> tuple[str, Any]:
        self._filled()
        return super().popitem()

    def setdefault(self, key: str, default: Any = None) -> Any:  # ruff: ignore[any-type]
        self._filled()
        return super().setdefault(key, default)

    def update(self, *args: Any, **kwargs: Any) -> None:  # ruff: ignore[any-type]
        self._filled()
        super().update(*args, **kwargs)

    def clear(self) -> None:
        self._rate = None
        super().clear()

    def __or__(self, other: Any) -> Any:  # ruff: ignore[any-type]
        return dict(self) | other

    def __ior__(self, other: Any) -> Self:  # type: ignore[override]  # ruff: ignore[any-type]
        self.update(other)
        return self

    def __eq__(self, other: object) -> bool:
        self._filled()
        if isinstance(other, TransitionRecord):
            other._filled()
        return super().__eq__(other)

    def __ne__(self, other: object) -> bool:
        return not self == other

    __hash__ = None

    def __repr__(self) -> str:
        return repr(dict(self))

    def __reduce_ex__(self, _protocol: object) -> tuple[Any, ...]:
        return (dict, (dict(self),))
