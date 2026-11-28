"""Typed access to the injector.

``inject.instance`` returns an untyped object; resolving through here gives every
caller the bound type and fails loudly if a binding was configured with the
wrong implementation.
"""

from typing import TypeVar

import inject

T = TypeVar("T")


def resolve(interface: type[T]) -> T:
    """The instance bound to ``interface``.

    Raises:
        TypeError: If the bound object does not implement ``interface``.
    """
    instance = inject.instance(interface)
    if not isinstance(instance, interface):
        raise TypeError(f"{interface.__name__} is bound to {type(instance).__name__}")
    return instance
