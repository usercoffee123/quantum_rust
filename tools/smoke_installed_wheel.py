"""Exercise the packaged Rust worker using a wheel installed in a fresh venv."""

import argparse
import json
from math import pi
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import venv


def verify_wheel(wheel_dir):
    wheel, = wheel_dir.resolve().glob("qiskit_rust-*.whl")
    script = Path(__file__).resolve()
    with TemporaryDirectory(prefix="qiskit-rust-wheel-") as temporary:
        root = Path(temporary)
        venv.EnvBuilder(with_pip=True).create(root / "venv")
        python = root / ("venv/Scripts/python.exe" if os.name == "nt" else "venv/bin/python")
        subprocess.run([str(python), "-m", "pip", "install", "-c", str(script.with_name("requirements-rebuild.txt")),
                        str(wheel)], cwd=root, check=True)
        subprocess.run([str(python), "-I", str(script)], cwd=root, check=True)


def verify_cli():
    executable = Path(sys.executable).with_name("qiskit-rust.exe" if os.name == "nt" else "qiskit-rust")
    with TemporaryDirectory(prefix="qiskit-rust-qasm-") as temporary:
        path = Path(temporary) / "circuit.qasm"
        path.write_text('OPENQASM 3.0; include "stdgates.inc"; qubit[26] q; x q[0];')
        result = subprocess.check_output([
            str(executable), str(path), "--qasm-version", "3", "--precision", "f32",
            "--memory-limit-mib", "512", "--amplitudes", "0", "1",
        ], text=True, timeout=60)
        assert json.loads(result)["results"]["final"] == [[0, 0], [1, 0]]

        path.write_text('''OPENQASM 3.0; include "stdgates.inc";
qubit[2] q; bit[2] c;
h q[0]; c[0] = measure q[0];
if (c[0] == true) { x q[1]; }
c[1] = measure q[1];
''')
        result = subprocess.check_output([
            str(executable), str(path), "--qasm-version", "3", "--shots", "32", "--seed", "42",
        ], text=True, timeout=60)
        counts = json.loads(result)["counts"]
        assert set(counts) == {"00", "11"} and sum(counts.values()) == 32

        path.write_text('''OPENQASM 3.0; include "stdgates.inc";
qubit q; bit c;
for int i in [0:3] { x q; break; }
c = measure q;
''')
        result = subprocess.check_output([
            str(executable), str(path), "--qasm-version", "3", "--shots", "4",
        ], text=True, timeout=60)
        assert json.loads(result)["counts"] == {"1": 4}

        path.write_text('OPENQASM 2.0; include "qelib1.inc"; qreg q[1]; creg c[1]; x q[0]; measure q[0] -> c[0];')
        result = subprocess.check_output([str(executable), str(path), "--shots", "4"], text=True, timeout=60)
        assert json.loads(result)["counts"] == {"1": 4}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel-dir", type=Path)
    args = parser.parse_args()
    if args.wheel_dir:
        verify_wheel(args.wheel_dir)
        return

    import numpy as np
    from qiskit import QuantumCircuit, transpile
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import QFTGate
    from qiskit.quantum_info import Statevector
    from qiskit_rust import RustBackend, RustEstimatorV2, RustSamplerV2
    from qiskit_rust.qiskit_rust_runner import DEFAULT_BINARY, RustRunner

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

    fourier = QuantumCircuit(4)
    fourier.x(1)
    fourier.append(QFTGate(4), range(4))
    with RustRunner() as runner:
        output = runner.simulate(fourier, results=[{"label": "fourier", "query": {"kind": "statevector"}}])
    amplitudes = np.asarray(output["results"]["fourier"]).view(np.complex128).ravel()
    np.testing.assert_allclose(amplitudes, Statevector.from_instruction(fourier).data, atol=1e-12)
    verify_cli()
    print(f"Installed {DEFAULT_BINARY.name} passed backend, primitive, and OpenQASM CLI checks.")


if __name__ == "__main__":
    main()
