"""Cancellable background submissions for the local Qiskit backend."""

from concurrent.futures import CancelledError, Future, TimeoutError
from contextlib import contextmanager
from threading import Lock, Thread, Timer

from qiskit.providers import JobStatus, JobTimeoutError, JobV1


class RustAsyncJob(JobV1):
    def __init__(self, backend, job_id, execute, timeout):
        super().__init__(backend, job_id)
        self._execute = execute
        self._timeout = timeout
        self._future = Future()
        self._lock = Lock()
        self._worker = None
        self._thread = Thread(target=self._run, daemon=True, name=f"rust-job-{job_id}")
        self.submit()

    def submit(self):
        self._thread.start()

    def _run(self):
        timer = None if self._timeout is None else Timer(self._timeout, self._expire)
        if timer is not None:
            timer.daemon = True
            timer.start()
        try:
            result = self._execute(self)
        except Exception as exc:
            with self._lock:
                if not self._future.done():
                    self._future.set_exception(exc)
        else:
            with self._lock:
                if not self._future.done():
                    self._future.set_result(result)
        finally:
            if timer is not None:
                timer.cancel()

    def _expire(self):
        with self._lock:
            if not self._future.done():
                self._future.set_exception(JobTimeoutError(f"simulation exceeded {self._timeout:g} seconds"))
                if self._worker is not None:
                    self._worker.interrupt()

    @contextmanager
    def worker(self, runner):
        # Each asynchronous submission owns its worker. Cancellation leaves
        # the context-managed backend's shared worker available for other jobs.
        with self._lock:
            if self._future.done():
                raise CancelledError()
            self._worker = runner
        try:
            yield
        finally:
            with self._lock:
                self._worker = None

    def cancel(self):
        with self._lock:
            if self._future.done():
                return False
            self._future.cancel()
            if self._worker is not None:
                self._worker.interrupt()
            return True

    def result(self, timeout=None):
        try:
            return self._future.result(timeout)
        except TimeoutError as exc:
            raise JobTimeoutError("timed out waiting for the local simulation") from exc

    def status(self):
        with self._lock:
            if self._future.cancelled():
                return JobStatus.CANCELLED
            if not self._future.done():
                return JobStatus.RUNNING
            if self._future.exception() is not None:
                return JobStatus.ERROR
            return JobStatus.DONE if self._future.result().success else JobStatus.ERROR
