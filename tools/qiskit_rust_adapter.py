#!/usr/bin/env python3
"""Translate bound Qiskit circuits into the Rust statevector program API."""

import argparse
import json
from operator import index as integer_index
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
BASIS = ["h", "x", "y", "z", "s", "t", "rx", "ry", "rz", "cx", "cz"]


class UnsupportedInstruction(ValueError):
    """An input circuit could not be lowered without changing its meaning."""


class _Lower:
    def __init__(self):
        from qiskit import QuantumCircuit, transpile
        from qiskit.circuit import Barrier, ClassicalRegister, Clbit, Gate, IfElseOp, Measure, Reset
        from qiskit.circuit import library

        self.circuit_type = QuantumCircuit
        self.transpile = transpile
        self.gate_type = Gate
        self.measure_type = Measure
        self.reset_type = Reset
        self.if_type = IfElseOp
        self.clbit_type = Clbit
        self.creg_type = ClassicalRegister
        self.unitary_type = library.UnitaryGate
        self.noops = (Barrier, library.IGate)
        self.native = {getattr(library, name.upper() + "Gate"): name for name in BASIS}

    def gate(self, op, wires):
        name = self.native.get(op.base_class)
        if name in ("cx", "cz"):
            return {"gate": name, "control": wires[0], "target": wires[1]}
        if name:
            result = {"gate": name, "target": wires[0]}
            if name in ("rx", "ry", "rz"):
                result["theta"] = float(op.params[0])
            return result
        if isinstance(op, self.unitary_type) and len(wires) == 1:
            matrix = [[[float(z.real), float(z.imag)] for z in row] for row in op.to_matrix()]
            return {"gate": "u", "target": wires[0], "matrix": matrix}
        return None

    def condition(self, circuit, bits, condition):
        if not isinstance(condition, tuple):
            raise UnsupportedInstruction("if_else needs a classical bit or register equality")
        operand, value = condition
        if isinstance(operand, self.clbit_type):
            operand = (operand,)
        elif not isinstance(operand, self.creg_type):
            raise UnsupportedInstruction("if_else needs a classical bit or register equality")
        value = integer_index(value)
        if len(operand) == 0 or not 0 <= value < (1 << len(operand)):
            raise UnsupportedInstruction("if_else value must fit the classical bit or register")
        mask = positioned_value = 0
        for index, bit in enumerate(operand):
            flag = 1 << bits[circuit.find_bit(bit).index]
            mask |= flag
            if (value >> index) & 1:
                positioned_value |= flag
        return mask, positioned_value

    def lower(self, circuit, wires, bits, *, gates_only=False, basis_only=False):
        from qiskit.exceptions import QiskitError

        phase = float(circuit.global_phase)
        result = []
        for index, item in enumerate(circuit.data):
            op = item.operation
            qargs = [wires[circuit.find_bit(q).index] for q in item.qubits]
            cargs = [bits[circuit.find_bit(c).index] for c in item.clbits]
            try:
                if isinstance(op, self.noops):
                    continue
                gate = self.gate(op, qargs)
                if gate is not None:
                    result.append({"op": "gate", "gate": gate})
                elif not gates_only and isinstance(op, self.measure_type):
                    result.append({"op": "measure", "qubit": qargs[0], "bit": cargs[0]})
                elif not gates_only and isinstance(op, self.reset_type):
                    result.append({"op": "reset", "qubit": qargs[0]})
                elif not gates_only and isinstance(op, self.if_type):
                    mask, value = self.condition(circuit, bits, op.condition)
                    candidate = {"op": "if_else", "mask": mask, "value": value}
                    for branch, block in zip(("then", "else"), op.blocks):
                        instructions, branch_phase = self.lower(block, qargs, cargs)
                        candidate[f"{branch}_instructions"] = instructions
                        candidate[f"{branch}_phase"] = branch_phase
                    result.append(candidate)
                elif isinstance(op, self.gate_type) and not basis_only and not cargs:
                    # Lower this gate in isolation and retain the decomposition phase.
                    local = self.circuit_type(len(qargs))
                    local.append(op, range(len(qargs)))
                    lowered = self.transpile(local, basis_gates=BASIS, optimization_level=0)
                    gates, extra_phase = self.lower(
                        lowered, qargs, (), gates_only=True, basis_only=True
                    )
                    result.extend(gates)
                    phase += extra_phase
                else:
                    raise UnsupportedInstruction(f"unsupported operation {op.name!r}")
            except (ValueError, TypeError, IndexError, QiskitError) as exc:
                raise UnsupportedInstruction(f"instruction {index} ({op.name}): {exc}") from exc
        return result, phase


def to_program(circuit, *, shots=None, memory=False, seed=0, precision="f64", threads=1,
               results=(), estimates=(), initial_state=None, readout_errors=(), backend_options=None):
    """Lower a bound QuantumCircuit with optional native results and Pauli estimates."""
    if circuit.parameters:
        raise ValueError("bind all circuit parameters before sending the circuit to Rust")
    instructions, phase = _Lower().lower(
        circuit, range(circuit.num_qubits), range(circuit.num_clbits)
    )
    program = {
        "schema_version": 1, "num_qubits": circuit.num_qubits, "num_clbits": circuit.num_clbits,
        "instructions": instructions, "global_phase": phase, "precision": precision,
        "threads": threads, "seed": seed, "results": list(results),
        "readout_errors": list(readout_errors),
    }
    if shots is not None:
        program["shots"] = shots
    if memory:
        program["memory"] = memory
    if estimate_requests := list(estimates):
        program["estimates"] = estimate_requests
    if initial_state is not None:
        program["initial_state"] = initial_state
    if backend_options:
        allowed = {"parallel_threshold", "memory_limit_bytes", "workspace_limit_bytes",
                   "result_limit_bytes", "optimize", "fusion", "trajectory_checkpoint",
                   "trajectory_parallelism"}
        if set(backend_options) - allowed:
            raise ValueError("unknown Rust backend option")
        program.update(backend_options)
    return program


def attach_gate_noise(program, gate_errors):
    """Add local channels after named lowered gates, never after fused gates.

    Each rule is a channel dictionary with an operand instead of a target.
    Operand zero is the control of a two-wire gate and the target of a one-wire gate.
    """
    if set(gate_errors) - (set(BASIS) | {"u"}):
        raise ValueError("gate noise rules must name lowered Rust gates")

    def with_noise(instructions):
        for item in instructions:
            if item["op"] == "if_else":
                item = dict(item)
                for branch in ("then_instructions", "else_instructions"):
                    if branch in item:
                        item[branch] = list(with_noise(item[branch]))
            elif item["op"] == "if" and any(
                gate["gate"] in gate_errors
                for key in ("then_gates", "else_gates") for gate in item.get(key, ())
            ):
                # Upgrade a legacy gate-only conditional only when its body needs channels.
                flag = 1 << item["bit"]
                item = {
                    "op": "if_else", "mask": flag, "value": flag if item["value"] else 0,
                    **{key: item[key] for key in ("then_phase", "else_phase") if key in item},
                    **{f"{branch}_instructions": list(with_noise(
                        {"op": "gate", "gate": gate} for gate in item.get(f"{branch}_gates", ())
                    )) for branch in ("then", "else")},
                }
            yield item
            if item["op"] != "gate":
                continue
            gate = item["gate"]
            wires = (gate["control"], gate["target"]) if "control" in gate else (gate["target"],)
            for rule in gate_errors.get(gate["gate"], ()):
                if "target" in rule:
                    raise ValueError("use an operand rather than a target in gate noise rules")
                channel = dict(rule)
                operand = channel.pop("operand")
                if type(operand) is not int or not 0 <= operand < len(wires):
                    raise ValueError("gate noise operand outside gate")
                channel["target"] = wires[operand]
                yield {"op": "channel", "channel": channel}
    return dict(program, instructions=list(with_noise(program["instructions"])))


def _outcome_labels(circuit, outcomes):
    groups = [[circuit.find_bit(bit).index for bit in reversed(reg)]
              for reg in reversed(circuit.cregs)]
    canonical = list(range(circuit.num_clbits))
    if groups == [canonical[::-1]] or sorted(index for group in groups for index in group) != canonical:
        return None
    return {bits: " ".join("".join(bits[-1 - index] for index in group) for group in groups)
            for bits in outcomes}


def format_counts(circuit, counts):
    """Group canonical Rust bitstrings by classical register when unambiguous."""
    labels = _outcome_labels(circuit, counts)
    return counts if labels is None else {labels[bits]: count for bits, count in counts.items()}


def run_program(program, *, binary=ROOT / "target/release/statevector"):
    """Run one versioned request with the existing JSON-lines executable."""
    done = subprocess.run(
        [str(binary)], input=json.dumps(program, allow_nan=False) + "\n",
        capture_output=True, text=True, check=False,
    )
    if not done.stdout.strip():
        raise RuntimeError(done.stderr.strip() or "Rust simulator returned no result")
    result = json.loads(done.stdout)
    if done.returncode or "error" in result:
        raise RuntimeError(result.get("error", done.stderr.strip() or "Rust simulator failed"))
    return result


def simulate(circuit, *, binary=ROOT / "target/release/statevector", gate_errors=None, **options):
    """Run a Qiskit circuit and return Rust results with Qiskit-style count groups."""
    return _simulate(circuit, lambda program: run_program(program, binary=binary),
                     gate_errors=gate_errors, **options)


def _simulate(circuit, execute, *, gate_errors=None, **options):
    program = to_program(circuit, **options)
    if gate_errors:
        program = attach_gate_noise(program, gate_errors)
    result = execute(program)
    if "counts" in result:
        labels = _outcome_labels(circuit, result["counts"])
        if labels is not None:
            result["counts"] = {labels[bits]: count for bits, count in result["counts"].items()}
            if "memory" in result:
                result["memory"] = [labels[bits] for bits in result["memory"]]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("circuit", type=Path, help="OpenQASM circuit")
    parser.add_argument("--qasm-version", type=int, choices=(2, 3), default=2)
    parser.add_argument("--shots", type=int)
    parser.add_argument("--memory", action="store_true", help="return the final classical bits per shot")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--precision", choices=("f64", "f32", "f16"), default="f64")
    parser.add_argument("--statevector", action="store_true")
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/statevector")
    args = parser.parse_args()
    if args.qasm_version == 3:
        from qiskit import qasm3 as qasm
    else:
        from qiskit import qasm2 as qasm

    results = [{"label": "final", "query": {"kind": "statevector"}}] if args.statevector else []
    print(json.dumps(simulate(
        qasm.load(str(args.circuit)), binary=args.binary, shots=args.shots, memory=args.memory,
        seed=args.seed, threads=args.threads, precision=args.precision, results=results,
    ), indent=2))


if __name__ == "__main__":
    main()
