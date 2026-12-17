"""Exercise the packaged Rust worker using a wheel installed in a fresh venv."""

from math import pi
from pathlib import Path
import sys

from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit_rust import RustBackend, RustEstimatorV2, RustSamplerV2
from qiskit_rust.qiskit_rust_runner import DEFAULT_BINARY


def main():
    if not DEFAULT_BINARY.is_file() or not DEFAULT_BINARY.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError(f"worker did not come from the installed wheel: {DEFAULT_BINARY}")

    angle = Parameter("angle")
    circuit = QuantumCircuit(2, 2)
    circuit.ry(angle, 0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    with RustBackend(num_qubits=2, method="statevector", precision="double", shots=4,
                     memory_limit_bytes=1024) as backend:
        compiled = transpile(circuit, backend, optimization_level=0)
        result = backend.run(
            compiled, parameter_binds=[{angle: [0.0, pi]}], shots=4,
            memory=True, seed_simulator=42,
        ).result()
        sampler = backend.sampler(seed=42)
        assert isinstance(sampler, RustSamplerV2)
        sampled = sampler.run([(compiled, [[0.0], [pi]])]).result()[0].data.c

        estimator = backend.estimator()
        assert isinstance(estimator, RustEstimatorV2)
        ideal = QuantumCircuit(1)
        ideal.x(0)
        estimate = estimator.run([(ideal, "Z")]).result()[0].data.evs

    assert result.success, result.status
    assert result.get_counts() == [{"00": 4}, {"11": 4}]
    assert result.get_memory(1) == ["11"] * 4
    assert all(row.metadata.get("prepared_parameter_bind") for row in result.results)
    assert sampled.get_counts(0) == {"00": 4}
    assert sampled.get_counts(1) == {"11": 4}
    assert estimate == -1
    print(f"Installed {DEFAULT_BINARY.name} passed transpilation, parameter binding, sampling, and estimation.")


if __name__ == "__main__":
    main()
