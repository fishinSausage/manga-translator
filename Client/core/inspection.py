"""Opt-in, thread-local observation of the original translation pipeline.

Payloads are borrowed read-only values. Observers must copy retained values.
Normal translation has no observer and does not store inspection data.
"""
from contextlib import contextmanager
from contextvars import ContextVar

_observer = ContextVar("preprocessing_observer", default=None)


def inspection_enabled():
    return _observer.get() is not None


@contextmanager
def observe_preprocessing(callback):
    token = _observer.set(callback)
    try:
        yield
    finally:
        _observer.reset(token)


def emit_inspection(stage, **payload):
    callback = _observer.get()
    if callback is not None:
        callback(stage, payload)
