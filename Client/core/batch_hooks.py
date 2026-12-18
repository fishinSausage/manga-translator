"""Optional per-page observation for desktop and other streaming clients."""
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Optional


@dataclass
class PageHooks:
    observer: Optional[Callable] = None
    cleanup_options_factory: Optional[Callable] = None
    on_started: Optional[Callable] = None
    on_finished: Optional[Callable] = None


page_executors = ContextVar("page_executors", default=None)


def register_page_executor(executor: Any) -> None:
    registry = page_executors.get()
    if registry is not None:
        registry.append(executor)
