"""Shared transport for long-lived statevector JSON-lines workers."""

import json
import os
import subprocess
import tempfile
import time


class RustRequestError(RuntimeError):
    """One request was rejected. The worker can still accept more requests."""


class RustWorkerError(RuntimeError):
    """The process stopped or broke the request/response protocol."""


class RustSession:
    """One native process with synchronous, ordered request/response pairs.

    Each line starts a fresh simulation. Use a separate session per caller
    when sending requests concurrently.
    """

    def __init__(self, binary, *args):
        # A pipe that isn't drained concurrently can deadlock the worker before
        # it emits a response. Spool diagnostics to a file and read the tail on
        # failure, keeping stderr out of the protocol.
        self._stderr = tempfile.TemporaryFile()
        try:
            self._proc = subprocess.Popen([str(binary), *map(str, args)], stdin=subprocess.PIPE,
                                          stdout=subprocess.PIPE, stderr=self._stderr)
        except BaseException:
            self._stderr.close()
            raise
        self._closed = False
        self._rejected = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            self.close()
        except RustWorkerError:
            if exc_type is None:
                raise

    def run(self, request):
        """Return the response and elapsed seconds, excluding JSON encoding."""
        if isinstance(request, (list, tuple)):
            raise TypeError("use run_batch for multiple requests")
        encoded = json.dumps(request, allow_nan=False) + '\n'
        start = time.perf_counter()
        self._write(encoded)
        value = self._read()
        if isinstance(value, RustRequestError):
            raise value
        return value, time.perf_counter() - start

    def run_batch(self, requests, *, response_count=None):
        """Return one response or RustRequestError per submitted request, in order."""
        requests = list(requests)
        self._write(json.dumps(requests, allow_nan=False) + '\n')
        count = len(requests) if response_count is None else response_count
        return [self._read() for _ in range(count)]

    def _write(self, encoded):
        if self._closed:
            raise RustWorkerError('Rust session is closed')
        try:
            self._proc.stdin.write(encoded.encode('utf-8'))
            self._proc.stdin.flush()
        except (OSError, UnicodeError) as exc:
            raise self._stop('Rust worker I/O failed') from exc

    def _read(self):
        try:
            line = self._proc.stdout.readline()
        except (OSError, UnicodeError) as exc:
            raise self._stop('Rust worker I/O failed') from exc
        if not line:
            raise self._stop('Rust worker stopped before responding')
        try:
            if not line.endswith(b'\n'):
                raise ValueError('unterminated JSON line')
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError('expected a JSON object')
            for field in ('results', 'snapshots'):
                # The CLI emits raw payloads in the same order as the JSON
                # map entries. Read them before the next response header.
                entries = value.get(field)
                if not isinstance(entries, dict):
                    continue
                for entry in entries.values():
                    if isinstance(entry, dict) and entry.get('encoding') == 'complex_f64_le':
                        size = entry.get('byte_length')
                        if type(size) is not int or size <= 0 or size % 16:
                            raise ValueError('invalid binary statevector length')
                        payload = bytearray(size)
                        if self._proc.stdout.readinto(payload) != size:
                            raise ValueError('truncated binary statevector')
                        entry['data'] = payload
        except (OSError, ValueError, OverflowError, MemoryError) as exc:
            raise self._stop(f'Invalid Rust worker response ({exc})', abort=True) from exc
        if 'error' in value:
            self._rejected = True
            return RustRequestError(value['error'])
        return value

    def _stop(self, reason=None, *, abort=False):
        self._closed = True
        try:
            if abort:
                self._proc.kill()
            try:
                self._proc.stdin.close()
            except OSError:
                pass  # A failed write may also fail when closing the pipe.
            try:
                status = self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                status = self._proc.wait()
                reason = reason or 'Rust worker did not exit after stdin closed'

            # The CLI uses exit 1 at EOF if any line was rejected. Its error
            # was already reported inline and doesn't invalidate later results.
            if reason is None and (status == 0 or (status == 1 and self._rejected)):
                return None
            self._stderr.seek(0, os.SEEK_END)
            self._stderr.seek(max(0, self._stderr.tell() - 4096))
            details = self._stderr.read().decode('utf-8', errors='replace').strip()
            message = f'{reason or "Rust worker failed"} (exit {status})'
            return RustWorkerError(f'{message}: {details}' if details else message)
        finally:
            self._proc.stdout.close()
            self._stderr.close()

    def close(self):
        """Close the child, reporting unexpected exit statuses once."""
        if not self._closed:
            error = self._stop()
            if error is not None:
                raise error

    def interrupt(self):
        """Terminate the worker. Its owning thread closes the protocol streams."""
        self._proc.kill()
