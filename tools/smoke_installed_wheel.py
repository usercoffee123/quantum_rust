"""Exercise the packaged Rust worker using a wheel installed in a fresh venv."""

from math import pi
from pathlib import Path
import sys

from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit_rust import RustBackend, RustSamplerV2
from qiskit_rust.qiskit_rust_runner import DEFAULT_BINARY


def main():
    if not DEFAULT_BINARY.is_file() or not DEFAULT_BINARY.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError(f"worker did not come from the installed wheel: {DEFAULT_BINARY}")

    angle = Parameter("angle")
    circuit = QuantumCircuit(2, 2)
    circuit.ry(angle, 0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    with RustBackend(num_qubits=2, method="statevector", precision="double") as backend:
        compiled = transpile(circuit, backend, optimization_level=0)
        result = backend.run(
            compiled, parameter_binds=[{angle: [0.0, pi]}], shots=4,
            memory=True, seed_simulator=42,
        ).result()
        sampled = RustSamplerV2(backend=backend, seed=42).run(
            [(compiled, [[0.0], [pi]])], shots=4,
        ).result()[0].data.c

    assert result.success, result.status
    assert result.get_counts() == [{"00": 4}, {"11": 4}]
    assert result.get_memory(1) == ["11"] * 4
    assert all(row.metadata.get("prepared_parameter_bind") for row in result.results)
    assert sampled.get_counts(0) == {"00": 4}
    assert sampled.get_counts(1) == {"11": 4}
    print(f"Installed {DEFAULT_BINARY.name} passed transpilation, parameter binding, and sampling.")


if __name__ == "__main__":
    main()
