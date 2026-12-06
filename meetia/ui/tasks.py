"""Tareas en segundo plano (Whisper, LM Studio) con resultado en el hilo de Qt."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import TypeVar

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

T = TypeVar("T")


class _Relay(QObject):
    """Vive en el hilo principal: sus señales emitidas desde el pool llegan en cola."""

    finished = Signal(object)
    failed = Signal(object)


class _Job(QRunnable):
    def __init__(self, work: Callable[[], object], relay: _Relay) -> None:
        super().__init__()
        self._work = work
        self._relay = relay

    def run(self) -> None:
        try:
            result = self._work()
        except Exception as exc:  # noqa: BLE001
            # Límite del hilo: la excepción se entrega al hilo principal, que
            # decide si es un error esperado o un fallo a registrar.
            self._relay.failed.emit(exc)
        else:
            self._relay.finished.emit(result)


class BackgroundTasks(QObject):
    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._pool = QThreadPool(self)
        # 2: una transcripción y una consulta al modelo pueden ir a la vez.
        self._pool.setMaxThreadCount(2)
        self._cancel = threading.Event()
        self._relays: set[_Relay] = set()

    def submit(
        self,
        work: Callable[[threading.Event], T],
        on_done: Callable[[T], None],
        on_error: Callable[[Exception], None],
    ) -> None:
        """``work`` recibe un Event que se activa al cerrar la aplicación."""
        relay = _Relay()
        self._relays.add(relay)

        def finish(handler: Callable, value: object) -> None:
            self._relays.discard(relay)
            handler(value)

        relay.finished.connect(lambda value: finish(on_done, value))
        relay.failed.connect(lambda exc: finish(on_error, exc))
        self._pool.start(_Job(lambda: work(self._cancel), relay))

    def shutdown(self, timeout_ms: int = 10_000) -> None:
        self._cancel.set()
        self._pool.waitForDone(timeout_ms)
