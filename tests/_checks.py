"""Narrow optional results and heterogeneous metadata at test assertions."""

from collections.abc import Mapping
from typing import Protocol, runtime_checkable


def required[T](value: T | None) -> T:
    assert value is not None
    return value


def mapping(value: object) -> Mapping:
    assert isinstance(value, Mapping)
    return value


def sequence(value: object) -> list | tuple:
    assert isinstance(value, list | tuple)
    return value


def number(value: object) -> float:
    assert isinstance(value, int | float)
    return value


@runtime_checkable
class JitCache(Protocol):
    def _cache_size(self) -> int: ...
    def clear_cache(self) -> None: ...


def jit_cache(program: object) -> JitCache:
    """JAX exposes these compilation counters on jitted callables at runtime."""
    assert isinstance(program, JitCache)
    return program
