#!/usr/bin/env python3
"""Translate bound Qiskit circuits into the Rust statevector program API."""

import argparse
from base64 import b64encode
import json
import math
from functools import cached_property
from itertools import islice
from operator import index as integer_index
from pathlib import Path
import subprocess

if __package__:
    from .qiskit_rust_classical import loop_parameters, lower_expression, lower_switch
    from .qiskit_rust_options import BLAS_BACKENDS, DEFAULT_SHOTS, METHODS, PRECISIONS, normalize_backend_options
    from .qiskit_rust_runner import DEFAULT_BINARY
    from .qiskit_rust_saves import SAVE_NAMES, save_query
else:
    from qiskit_rust_classical import loop_parameters, lower_expression, lower_switch
    from qiskit_rust_options import BLAS_BACKENDS, DEFAULT_SHOTS, METHODS, PRECISIONS, normalize_backend_options
    from qiskit_rust_runner import DEFAULT_BINARY
    from qiskit_rust_saves import SAVE_NAMES, save_query


ROOT = Path(__file__).resolve().parents[1]
BASIS = ["h", "x", "y", "z", "s", "t", "rx", "ry", "rz", "cx", "cz"]
CLIFFORD_BASIS = ["h", "x", "y", "z", "s", "cx", "cz"]
_COMPLEX_SAVES = frozenset(("save_statevector", "save_statevector_dict", "save_amplitudes"))


class UnsupportedInstruction(ValueError):
    """An input circuit could not be lowered without changing its meaning."""


class _Lower:
    def __init__(self, noise=None, *, basis=BASIS, angle_expressions=None, native_pairs=True,
                 deferred_pairs=None):
        from qiskit import QuantumCircuit, transpile
        from qiskit.circuit import (
            Barrier, ClassicalRegister, Clbit, Delay, ForLoopOp, Gate, IfElseOp,
            Measure, Reset, SwitchCaseOp, WhileLoopOp,
        )
        from qiskit.circuit import library

        self.circuit_type = QuantumCircuit
        self.transpile = transpile
        self.gate_type = Gate
        self.measure_type = Measure
        self.reset_type = Reset
        self.delay_type = Delay
        self.if_type = IfElseOp
        self.switch_type = SwitchCaseOp
        self.for_type = ForLoopOp
        self.while_type = WhileLoopOp
        self.clbit_type = Clbit
        self.creg_type = ClassicalRegister
        self.unitary_type = library.UnitaryGate
        self.isometry_type = library.Isometry
        self.initialize_type = library.Initialize
        self.phase_gate_type = library.PhaseGate
        self.rzz_gate_type = library.RZZGate
        self.sx_gate_type = library.SXGate
        self.sxdg_gate_type = library.SXdgGate
        self.noops = (Barrier, library.IGate)
        self.basis = basis
        self.native = {getattr(library, name.upper() + "Gate"): name for name in basis}
        self.noise = noise
        self.angle_expressions = angle_expressions
        self.native_pairs = native_pairs
        self.deferred_pairs = deferred_pairs

    @cached_property
    def standard(self):
        from qiskit.circuit.library.standard_gates import get_standard_gate_name_mapping

        return {
            name: (gate.base_class, gate.num_qubits)
            for name, gate in get_standard_gate_name_mapping().items()
            if 1 <= gate.num_qubits <= 2
        }

    @staticmethod
    def noise_key(op):
        # Aer matches a labeled gate by its label instead of its operation name.
        return getattr(op, "label", None) or op.name

    def gate(self, op, wires):
        name = self.native.get(op.base_class)
        if name in ("cx", "cz"):
            return {"gate": name, "control": wires[0], "target": wires[1]}
        if name:
            result = {"gate": name, "target": wires[0]}
            if name in ("rx", "ry", "rz"):
                angle = op.params[0]
                result["theta"] = (
                    None if self.angle_expressions is not None and getattr(angle, "parameters", ())
                    else float(angle)
                )
            return result
        return None

    @staticmethod
    def unitary_matrix(op, width):
        import numpy as np

        matrix = np.asarray(op.to_matrix(), dtype=np.complex128)
        if matrix.shape != (1 << width, 1 << width) or not np.isfinite(matrix).all():
            raise UnsupportedInstruction("unitary matrix must be finite and match its qubit operands")
        gram_error = np.conj(matrix.T).dot(matrix)
        gram_error.flat[::matrix.shape[0] + 1] -= 1.0
        if not np.all(np.abs(gram_error) <= 1e-6):
            raise UnsupportedInstruction("matrix must be unitary")
        return matrix

    @staticmethod
    def matrix_pairs(matrix):
        import numpy as np

        values = np.ascontiguousarray(matrix, dtype=np.complex128)
        return values.view(np.float64).reshape(*values.shape, 2).tolist()

    def matrix_gate(self, wire, matrix):
        return {"gate": "u", "target": wire, "matrix": self.matrix_pairs(matrix)}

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

    def leading_initialize(self, circuit, initial_state):
        """Extract a leading initialize without synthesizing its reset or isometry."""
        for index, item in enumerate(circuit.data):
            op = item.operation
            noop = isinstance(op, self.noops)
            initialize = op.base_class is self.initialize_type
            if self.noise is not None and (noop or initialize):
                wires = tuple(circuit.find_bit(q).index for q in item.qubits)
                if self.noise.channel(self.noise_key(op), wires, native=noop and op.name == "id"):
                    # A noisy identity must execute before a later initialize.
                    break
            if noop:
                continue
            if not initialize:
                break
            prefix = f"instruction {index} (initialize): "
            wires = tuple(circuit.find_bit(q).index for q in item.qubits)
            if not wires or sorted(wires) != list(range(circuit.num_qubits)):
                return initial_state, 0
            if initial_state is not None:
                raise UnsupportedInstruction(prefix + "conflicts with explicit initial_state")
            try:
                return self.initialize_state(op.params, wires), index + 1
            except (TypeError, ValueError) as exc:
                raise UnsupportedInstruction(prefix + str(exc)) from exc
        return initial_state, 0

    @staticmethod
    def initialize_state(params, wires):
        width = len(wires)
        basis = None
        if params and isinstance(params[0], str):
            label = "".join(params)
            if len(label) != width or any(bit not in "01+-rl" for bit in label):
                raise UnsupportedInstruction("initialize label must match its operands and use 0, 1, +, -, r, or l")
            if all(bit in "01" for bit in label):
                basis = int(label, 2)
            else:
                from qiskit.quantum_info import Statevector

                params = Statevector.from_label(label).data
        elif len(params) == 1:
            raw = params[0]
            if isinstance(raw, int):
                basis = raw
            else:
                # Qiskit stores the integer bitmap as a complex parameter.
                value = complex(raw)
                if value.imag or not value.real.is_integer():
                    raise UnsupportedInstruction("initialize needs an integer basis index")
                basis = int(value.real)
        if basis is None:
            import numpy as np

            values = np.asarray(params, dtype=np.complex128)
            if values.shape != (1 << width,) or not np.isfinite(values).all():
                raise UnsupportedInstruction("initialize needs a finite full-register statevector")
            if wires != tuple(range(width)):
                # Qiskit argument k is the local index bit k. NumPy tensor axes run MSB first.
                axes = [0] * width
                for local, physical in enumerate(wires):
                    axes[width - 1 - physical] = width - 1 - local
                values = values.reshape((2,) * width).transpose(axes).reshape(-1)
            pairs = np.ascontiguousarray(values).view(np.float64).reshape(-1, 2)
            return {"kind": "amplitudes", "values": pairs.tolist()}

        if not 0 <= basis < 1 << width:
            raise UnsupportedInstruction("initialize basis index must fit the quantum register")
        physical_index = sum(((basis >> local) & 1) << wire for local, wire in enumerate(wires))
        return {"kind": "basis", "index": physical_index}

    def lower(self, circuit, wires, bits, *, gates_only=False, basis_only=False, start=0,
              allow_saves=False):
        from qiskit.exceptions import QiskitError

        phase = circuit.global_phase
        phase = (
            0.0 if self.angle_expressions is not None and getattr(phase, "parameters", ())
            else float(phase)
        )
        if not math.isfinite(phase):
            raise UnsupportedInstruction("circuit global phase must be finite")
        result = []
        complex_saved = False
        for index, item in enumerate(islice(circuit.data, start, None), start):
            op = item.operation
            qargs = [wires[circuit.find_bit(q).index] for q in item.qubits]
            cargs = [bits[circuit.find_bit(c).index] for c in item.clbits]
            try:
                extra_phase = 0.0
                noop = isinstance(op, self.noops)
                matrix = self.unitary_matrix(op, len(qargs)) if isinstance(op, self.unitary_type) else None
                gate = None if noop else self.gate(op, qargs)
                if matrix is not None and self.basis != CLIFFORD_BASIS:
                    if len(qargs) == 1:
                        gate = self.matrix_gate(qargs[0], matrix)
                    elif len(qargs) == 2 and self.native_pairs:
                        gate = {"gate": "unitary2", "targets": qargs, "matrix": matrix}
                        if self.deferred_pairs is None:
                            gate["matrix"] = self.matrix_pairs(matrix)
                        else:
                            self.deferred_pairs.append(gate)
                if self.basis != CLIFFORD_BASIS and isinstance(op, self.phase_gate_type):
                    if self.angle_expressions is not None and getattr(op.params[0], "parameters", ()):
                        raise UnsupportedInstruction(
                            "prepared binding requires native rotation parameters"
                        )
                    theta = float(op.params[0])
                    gate = {"gate": "rz", "target": qargs[0], "theta": theta}
                    extra_phase = theta / 2
                elif self.basis != CLIFFORD_BASIS and isinstance(op, (self.sx_gate_type, self.sxdg_gate_type)):
                    sign = -1 if isinstance(op, self.sxdg_gate_type) else 1
                    gate = {"gate": "rx", "target": qargs[0],
                            "theta": sign * math.pi / 2}
                    extra_phase = sign * math.pi / 4
                channel = None
                if self.noise is not None and not basis_only:
                    native_name = None if gate is None else gate["gate"]
                    if native_name == "u":
                        native_name = "unitary"
                    channel = self.noise.channel(
                        self.noise_key(op), qargs,
                        native=(op.name == native_name
                                or self.standard.get(op.name) == (op.base_class, len(qargs))),
                    )
                if noop:
                    if channel is not None:
                        result.append({"op": "channel", "channel": channel})
                    continue
                if matrix is not None and not qargs:
                    scalar = matrix[0, 0]
                    extra_phase = math.atan2(scalar.imag, scalar.real)
                elif isinstance(op, self.initialize_type) and op.base_class is self.initialize_type:
                    local = self.initialize_state(op.params, tuple(range(len(qargs))))
                    result.append({"op": "initialize", "targets": qargs, "state": local})
                elif gate is not None:
                    if "theta" in gate:
                        if gate["theta"] is None:
                            self.angle_expressions[len(result)] = op.params[0]
                            gate["theta"] = 0.0
                        elif not math.isfinite(gate["theta"]):
                            raise UnsupportedInstruction("rotation angle must be finite")
                    result.append({"op": "gate", "gate": gate})
                elif self.basis != CLIFFORD_BASIS and op.base_class is self.rzz_gate_type:
                    # CNOT conjugation maps Rz on the target to RZZ without a phase.
                    control, target = qargs
                    angle = op.params[0]
                    if self.angle_expressions is not None and getattr(angle, "parameters", ()):
                        self.angle_expressions[len(result) + 1] = angle
                        theta = 0.0
                    else:
                        theta = float(angle)
                        if not math.isfinite(theta):
                            raise UnsupportedInstruction("rotation angle must be finite")
                    cx = {"gate": "cx", "control": control, "target": target}
                    result.extend((
                        {"op": "gate", "gate": cx},
                        {"op": "gate", "gate": {"gate": "rz", "target": target, "theta": theta}},
                        {"op": "gate", "gate": cx.copy()},
                    ))
                elif not gates_only and isinstance(op, self.measure_type):
                    if channel is not None:
                        result.append({"op": "channel", "channel": channel})
                    result.append({"op": "measure", "qubit": qargs[0], "bit": cargs[0]})
                    channel = None
                elif not gates_only and isinstance(op, self.reset_type):
                    result.append({"op": "reset", "qubit": qargs[0]})
                elif not gates_only and isinstance(op, self.delay_type):
                    if self.noise is not None:
                        if channel is not None:
                            result.append({"op": "channel", "channel": channel})
                            channel = None
                        result.extend({"op": "channel", "channel": error}
                                      for error in self.noise.delay_channels(op, qargs))
                elif allow_saves and op.name in SAVE_NAMES:
                    query = save_query(op, qargs, len(wires))
                    result.append({"op": "save", "label": op.label, "query": query})
                    complex_saved |= op.name in _COMPLEX_SAVES
                elif allow_saves and op.name == "save_expval":
                    from qiskit_aer.library import SaveExpectationValue

                    if not isinstance(op, SaveExpectationValue) or op._subtype != "average":
                        raise UnsupportedInstruction("expected an unconditional average Pauli save")
                    terms = []
                    for local, (real, imag) in op.params:
                        if imag != 0:
                            raise UnsupportedInstruction("Pauli save weights must be real")
                        label = ["I"] * len(wires)
                        for wire, factor in zip(qargs, reversed(local)):
                            label[len(wires) - 1 - wire] = factor
                        terms.append({"pauli": "".join(label), "weight": float(real)})
                    result.append({"op": "save_estimate", "label": op.label, "terms": terms})
                elif not gates_only and isinstance(op, self.if_type):
                    if isinstance(op.condition, tuple):
                        mask, value = self.condition(circuit, bits, op.condition)
                    else:
                        mask = 0
                    if 0 < mask < 1 << 64:
                        candidate = {"op": "if_else", "mask": mask, "value": value}
                    else:
                        candidate = {"op": "if_expr",
                                     "condition": lower_expression(circuit, bits, op.condition)}
                    for branch, block in zip(("then", "else"), op.blocks):
                        instructions, branch_phase = self.lower(block, qargs, cargs)
                        candidate[f"{branch}_instructions"] = instructions
                        candidate[f"{branch}_phase"] = branch_phase
                    result.append(candidate)
                elif not gates_only and isinstance(op, self.switch_type):
                    instructions, block_phase = lower_switch(
                        circuit, bits, op, lambda block: self.lower(block, qargs, cargs),
                    )
                    result.extend(instructions)
                    extra_phase = block_phase
                elif not gates_only and isinstance(op, self.for_type):
                    values, parameter, block = op.params
                    for value in values:
                        bound = block
                        if parameter is not None and parameter in block.parameters:
                            bound = block.assign_parameters({parameter: value})
                        instructions, block_phase = self.lower(bound, qargs, cargs)
                        result.extend(instructions)
                        extra_phase += block_phase
                elif not gates_only and isinstance(op, self.while_type):
                    instructions, block_phase = self.lower(op.blocks[0], qargs, cargs)
                    result.append({
                        "op": "while", "condition": lower_expression(circuit, bits, op.condition),
                        "instructions": instructions, "phase": block_phase,
                    })
                elif (not basis_only and not cargs
                      and (isinstance(op, self.gate_type) or op.base_class is self.isometry_type)):
                    # Lower this gate in isolation and retain the decomposition phase.
                    if self.angle_expressions is not None and op.is_parameterized():
                        raise UnsupportedInstruction("prepared binding requires native rotation parameters")
                    local = self.circuit_type(len(qargs))
                    local.append(op, range(len(qargs)))
                    try:
                        lowered = self.transpile(
                            local, basis_gates=self.basis, optimization_level=0,
                            approximation_degree=1.0,
                        )
                    except QiskitError as exc:
                        raise UnsupportedInstruction(f"transpilation to the Rust basis failed: {exc}") from exc
                    if matrix is not None:
                        import numpy as np
                        from qiskit.quantum_info import Operator

                        if not np.allclose(Operator(lowered).data, matrix, atol=1e-8, rtol=0):
                            raise UnsupportedInstruction("transpilation did not preserve the unitary matrix")
                    gates, extra_phase = self.lower(
                        lowered, qargs, (), gates_only=True, basis_only=True
                    )
                    result.extend(gates)
                else:
                    raise UnsupportedInstruction(f"unsupported operation {op.name!r}")
                if channel is not None:
                    result.append({"op": "channel", "channel": channel})
                if extra_phase and complex_saved:
                    # A save observes the phase of the prefix that precedes it.
                    if not wires:
                        raise UnsupportedInstruction("cannot apply phase after a zero-qubit save")
                    scalar = complex(math.cos(extra_phase), math.sin(extra_phase))
                    result.append({"op": "gate", "gate": self.matrix_gate(
                        wires[0], ((scalar, 0), (0, scalar)),
                    )})
                else:
                    phase += extra_phase
            except (ValueError, TypeError, IndexError, QiskitError) as exc:
                raise UnsupportedInstruction(f"instruction {index} ({op.name}): {exc}") from exc
        return result, phase


def _measured_wires(instructions):
    for item in instructions:
        if item["op"] == "measure":
            yield item["qubit"]
        elif item["op"] in ("if_else", "if_expr"):
            yield from _measured_wires(item.get("then_instructions", ()))
            yield from _measured_wires(item.get("else_instructions", ()))
        elif item["op"] == "while":
            yield from _measured_wires(item["instructions"])


def to_program(circuit, *, shots=None, memory=False, seed=0, precision="f64", threads=1,
               method="statevector",
               results=(), estimates=(), initial_state=None, readout_errors=(),
               correlated_readout=(), noise_model=None,
               backend_options=None, _angle_expressions=None, _native_pairs=True, _deferred_pairs=None,
               **executor_options):
    """Lower a bound circuit with result queries and optional Rust executor settings."""
    executor_options = normalize_backend_options(backend_options, executor_options) or {}
    if (_angle_expressions is None and circuit.parameters
            and set(circuit.parameters) - loop_parameters(circuit)):
        raise ValueError("bind all circuit parameters before sending the circuit to Rust")
    if method not in METHODS:
        raise ValueError("unknown Rust simulation method")
    basis = CLIFFORD_BASIS if method == "stabilizer" else BASIS
    readout_errors = list(readout_errors)
    correlated_readout = list(correlated_readout)
    noise = None
    # Keep the previous decomposition when noise rules depend on gate names or arity.
    lower = _Lower(basis=basis, angle_expressions=_angle_expressions,
                   native_pairs=_native_pairs and noise_model is None, deferred_pairs=_deferred_pairs)
    if noise_model is not None:
        if __package__:
            from .qiskit_rust_noise import AerPauliNoise
        else:
            from qiskit_rust_noise import AerPauliNoise

        widths = {name: width for name, (_, width) in lower.standard.items()}
        noise = AerPauliNoise(noise_model, circuit.num_qubits, {*basis, "unitary"},
                             operation_widths=widths)
        lower.noise = noise
    initial_state, start = lower.leading_initialize(circuit, initial_state)
    instructions, phase = lower.lower(
        circuit, range(circuit.num_qubits), range(circuit.num_clbits), start=start,
        allow_saves=True,
    )
    if noise is not None:
        terminal_start = len(instructions)
        while terminal_start > 0 and instructions[terminal_start - 1]["op"] == "measure":
            terminal_start -= 1
        imported_readout, imported_groups = noise.readout_for(
            instructions[terminal_start:], set(_measured_wires(instructions)),
        )
        if {rule["qubit"] for rule in readout_errors} & {rule["qubit"] for rule in imported_readout}:
            raise ValueError("explicit readout_errors overlap the Aer noise model")
        readout_errors.extend(imported_readout)
        correlated_readout.extend(imported_groups)
    program = {
        "schema_version": 1, "num_qubits": circuit.num_qubits, "num_clbits": circuit.num_clbits,
        "instructions": instructions, "global_phase": phase, "precision": precision,
        "threads": threads, "seed": seed, "results": list(results),
        "readout_errors": readout_errors,
    }
    if method != "statevector":
        program["method"] = method
    if correlated_readout:
        program["correlated_readout"] = correlated_readout
    if shots is not None:
        program["shots"] = shots
    if memory:
        program["memory"] = memory
    if estimate_requests := list(estimates):
        program["estimates"] = estimate_requests
    if initial_state is not None:
        program["initial_state"] = initial_state
    program.update(executor_options)
    return program


def encode_unitary_pairs(gates, packed):
    """Finish encoding matrices for the worker's supported request format."""
    for gate in gates:
        matrix = gate["matrix"]
        gate["matrix"] = (b64encode(matrix.astype("<c16", copy=False).tobytes()).decode("ascii")
                          if packed else _Lower.matrix_pairs(matrix))


def attach_gate_noise(program, gate_errors):
    """Add local channels after named lowered gates, never after fused gates.

    Each rule is a channel dictionary with an operand instead of a target.
    Operand zero is the control of a two-wire gate and the target of a one-wire gate.
    """
    if set(gate_errors) - (set(BASIS) | {"u"}):
        raise ValueError("gate noise rules must name lowered Rust gates")

    def with_noise(instructions):
        for item in instructions:
            if item["op"] in ("if_else", "if_expr"):
                item = dict(item)
                for branch in ("then_instructions", "else_instructions"):
                    if branch in item:
                        item[branch] = list(with_noise(item[branch]))
            elif item["op"] == "while":
                item = dict(item, instructions=list(with_noise(item["instructions"])))
            elif item["op"] == "if" and any(
                gate["gate"] in gate_errors
                for key in ("then_gates", "else_gates") for gate in item.get(key, ())
            ):
                # Upgrade a legacy gate-only conditional only when its body needs channels.
                flag = 1 << item["bit"]
                condition = {"op": "if_else", "mask": flag, "value": flag if item["value"] else 0}
                if item["bit"] >= 64:
                    condition = {"op": "if_expr", "condition": {
                        "kind": "matches", "bits": [item["bit"]], "values": [item["value"]],
                    }}
                item = {
                    **condition,
                    **{key: item[key] for key in ("then_phase", "else_phase") if key in item},
                    **{f"{branch}_instructions": list(with_noise(
                        {"op": "gate", "gate": gate} for gate in item.get(f"{branch}_gates", ())
                    )) for branch in ("then", "else")},
                }
            yield item
            if item["op"] != "gate":
                continue
            gate = item["gate"]
            rules = gate_errors.get(gate["gate"], ())
            if not rules:
                continue
            wires = (gate["control"], gate["target"]) if "control" in gate else (gate["target"],)
            for rule in rules:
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


def run_program(program, *, binary=DEFAULT_BINARY):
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


def simulate(circuit, *, binary=DEFAULT_BINARY, gate_errors=None, **options):
    """Run a Qiskit circuit and return Rust results with Qiskit-style count groups."""
    return _simulate(circuit, lambda program: run_program(program, binary=binary),
                     gate_errors=gate_errors, **options)


def _simulate(circuit, execute, *, gate_errors=None, **options):
    if gate_errors and options.get("noise_model") is not None:
        raise ValueError("use either gate_errors or an Aer noise_model")
    program = to_program(circuit, _native_pairs=not gate_errors, **options)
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
    parser = argparse.ArgumentParser(description="Simulate an OpenQASM circuit with the Rust backend.")
    parser.add_argument("circuit", type=Path, help="OpenQASM circuit")
    parser.add_argument("--qasm-version", type=int, choices=(2, 3), default=2)
    parser.add_argument("--shots", type=int, help=f"shot count for sampling (default {DEFAULT_SHOTS})")
    parser.add_argument("--memory", action="store_true", help="return the final classical bits per shot")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--precision", choices=PRECISIONS, default="f64")
    parser.add_argument("--method", choices=METHODS, default="statevector")
    parser.add_argument("--blas-backend", choices=BLAS_BACKENDS, help="select the dense statevector kernel")
    parser.add_argument("--statevector", action="store_true", help="return the final statevector")
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    args = parser.parse_args()
    if args.qasm_version == 3:
        from qiskit import qasm3 as qasm
    else:
        from qiskit import qasm2 as qasm

    def execute(program):
        if args.shots is None and next(_measured_wires(program["instructions"]), None) is not None:
            program["shots"] = DEFAULT_SHOTS
        return run_program(program, binary=args.binary)

    results = [{"label": "final", "query": {"kind": "statevector"}}] if args.statevector else []
    executor_options = {} if args.blas_backend is None else {"blas_backend": args.blas_backend}
    print(json.dumps(_simulate(
        qasm.load(str(args.circuit)), execute, shots=args.shots, memory=args.memory,
        seed=args.seed, threads=args.threads, precision=args.precision, method=args.method,
        results=results, **executor_options,
    ), indent=2))


if __name__ == "__main__":
    main()
