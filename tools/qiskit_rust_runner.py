"""Reuse one Rust worker for Qiskit circuits or native simulator programs."""

from functools import partial
from importlib.metadata import PackageNotFoundError, distribution
import os
from pathlib import Path

if __package__:
    from .rust_jsonl import RustRequestError, RustSession, RustWorkerError
else:
    from rust_jsonl import RustRequestError, RustSession, RustWorkerError

__all__ = ["RustRunner", "RustRequestError", "RustWorkerError"]

def _default_binary():
    suffix = ".exe" if os.name == "nt" else ""
    if __package__ == "qiskit_rust":
        try:
            package = distribution("qiskit-rust")
        except PackageNotFoundError:
            pass
        else:
            for entry in package.files or ():
                if entry.name == f"qiskit-rust-statevector{suffix}":
                    binary = Path(package.locate_file(entry)).resolve()
                    if binary.is_file():
                        return binary
    return Path(__file__).resolve().parents[1] / "target" / "release" / f"statevector{suffix}"


DEFAULT_BINARY = _default_binary()


class RustRunner:
    """A context-managed worker for serial, independent simulations."""

    def __init__(self, *, binary=DEFAULT_BINARY):
        self.binary = binary
        self._session = None
        self._binary_statevectors = None

    def __enter__(self):
        if self._session is not None:
            raise RustWorkerError("RustRunner is already active")
        self._session = RustSession(self.binary)
        self._binary_statevectors = None
        return self

    def __exit__(self, *exc):
        session, self._session = self._session, None
        return session.__exit__(*exc)

    def run_program(self, program):
        """Execute one native request without changing its numeric or bit ordering."""
        if self._session is None:
            raise RustWorkerError("Use RustRunner inside a with block")
        result, _ = self._session.run(program)
        return result

    def run_programs(self, programs, *, response_count=None):
        """Submit a batch of native programs and return ordered results or request errors."""
        if self._session is None:
            raise RustWorkerError("Use RustRunner inside a with block")
        return self._session.run_batch(programs, response_count=response_count)

    def supports_binary_statevectors(self):
        if self._binary_statevectors is None:
            try:
                self.run_program({
                    "schema_version": 1, "num_qubits": 1, "instructions": [],
                    "results": [{"label": "probe", "query": {"kind": "binary_statevector"}}],
                })
            except RustRequestError:
                self._binary_statevectors = False
            else:
                self._binary_statevectors = True
        return self._binary_statevectors

    def simulate(self, circuit, *, gate_errors=None, **options):
        """Lower a bound Qiskit circuit and run it through the open worker."""
        if __package__:
            from .qiskit_rust_adapter import _simulate
        else:
            from qiskit_rust_adapter import _simulate

        return _simulate(circuit, self.run_program, gate_errors=gate_errors, **options)

    def run_many(self, circuits, *, gate_errors=None, **options):
        """Yield results in input order, one bound circuit per advance.

        Consume the iterator inside the runner's context. An exception reported
        by next() for one circuit does not discard subsequent input circuits.
        A RustWorkerError means the worker itself can no longer be used.
        """
        return map(partial(self.simulate, gate_errors=gate_errors, **options), circuits)
