"""Shared local lock for the classic, multiagent and virtual cycles."""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
from typing import Iterator

try:  # pragma: no cover - platform branch
    import msvcrt
    from msvcrt import LK_NBLCK, LK_UNLCK, locking as _locking
except ImportError:  # pragma: no cover
    msvcrt = None
    LK_NBLCK = LK_UNLCK = _locking = None


LOCK_PATH = Path(__file__).resolve().parent / "data" / "prospective-family.lock"


@contextmanager
def process_lock() -> Iterator[None]:
    """Acquire one non-blocking lock shared by all prospective cycles."""

    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    if msvcrt is None:  # pragma: no cover - platform fallback
        try:
            handle = LOCK_PATH.open("x", encoding="ascii")
        except FileExistsError as exc:
            raise RuntimeError("Ya existe otra ejecución de un ciclo prospectivo.") from exc
        try:
            handle.write(str(os.getpid()))
            handle.flush()
            yield
        finally:
            handle.close()
            try:
                LOCK_PATH.unlink()
            except FileNotFoundError:
                pass
        return

    handle = LOCK_PATH.open("a+", encoding="ascii")
    try:
        handle.seek(0)
        if handle.read(1) == "":
            handle.seek(0)
            handle.write("0")
            handle.flush()
        handle.seek(0)
        _locking(handle.fileno(), LK_NBLCK, 1)
    except OSError as exc:
        handle.close()
        raise RuntimeError("Ya existe otra ejecución de un ciclo prospectivo.") from exc
    try:
        yield
    finally:
        try:
            handle.seek(0)
            _locking(handle.fileno(), LK_UNLCK, 1)
        finally:
            handle.close()
