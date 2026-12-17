"""Prepare batches of Qiskit parameter bindings for the native worker."""

from collections.abc import Mapping
from math import isfinite, tau

from qiskit.circuit import ControlFlowOp, Gate
from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary
from qiskit.transpiler import PassManager, TranspilerError
from qiskit.transpiler.passes import BasisTranslator, UnrollCustomDefinitions

if __package__:
    from .qiskit_rust_adapter import BASIS, UnsupportedInstruction, to_program
    from .qiskit_rust_options import statevector_capacity
else:
    from qiskit_rust_adapter import BASIS, UnsupportedInstruction, to_program
    from qiskit_rust_options import statevector_capacity


def binding_rows(circuits, parameter_binds):
    """Validate the Aer column-oriented binding format and yield rows per circuit."""
    if parameter_binds is None:
        return [None] * len(circuits)
    tables = list(parameter_binds)
    if not tables and all(not circuit.parameters for circuit in circuits):
        return [None] * len(circuits)
    if len(tables) != len(circuits):
        raise ValueError("parameter_binds requires one dictionary per input circuit")

    rows = []
    for circuit, table in zip(circuits, tables):
        if not isinstance(table, Mapping):
            raise TypeError("parameter_binds entries must map parameters to sequences")
        parameters = tuple(circuit.parameters)
        if not parameters:
            rows.append(None)
            continue
        if set(parameters) - table.keys():
            raise ValueError("parameter_binds must supply all circuit parameters")
        columns = [tuple(float(value) for value in table[parameter]) for parameter in parameters]
        if not columns[0] or any(len(column) != len(columns[0]) for column in columns):
            raise ValueError("parameter_binds columns must be nonempty and have the same length")
        if not all(isfinite(value) for column in columns for value in column):
            raise ValueError("parameter_binds values must be finite")
        rows.append([dict(zip(parameters, values)) for values in zip(*columns)])
    return rows


def _phase_after_snapshot(circuit, gate_basis, translate):
    """Check whether translation would move a phase across a complex save."""
    segment = None
    for item in circuit.data:
        name = item.operation.name
        if name in ("save_statevector", "save_statevector_dict", "save_amplitudes"):
            if segment is not None and segment.data and translate.run(segment).global_phase != 0:
                return True
            segment = circuit.copy_empty_like()
            segment.global_phase = 0
        elif segment is not None and isinstance(item.operation, Gate) and name not in gate_basis:
            segment.append(item.operation, item.qubits)
    return segment is not None and bool(segment.data) and translate.run(segment).global_phase != 0


def prepared_request(circuit, rows, seeds, options):
    """Share symbolic lowering and plan preparation for ideal circuits."""
    if (options["method"] not in ("statevector", "automatic") or options["noise_model"] is not None
            or any(isinstance(item.operation, ControlFlowOp) for item in circuit.data)):
        return None
    expressions = {}
    try:
        program = to_program(circuit, _angle_expressions=expressions, **options)
    except UnsupportedInstruction:
        # A basis translation keeps the register and snapshot positions while
        # exposing symbolic rotations and any phase from their decomposition.
        gate_basis = {*BASIS, "id", "unitary"}
        basis = sorted(gate_basis | {
            item.operation.name for item in circuit.data
            if not isinstance(item.operation, Gate)
        })
        translate = PassManager([
            UnrollCustomDefinitions(SessionEquivalenceLibrary, basis),
            BasisTranslator(SessionEquivalenceLibrary, basis),
        ])
        expressions.clear()
        try:
            if _phase_after_snapshot(circuit, gate_basis, translate):
                return None
            circuit = translate.run(circuit)
            program = to_program(circuit, _angle_expressions=expressions, **options)
        except (TranspilerError, UnsupportedInstruction):
            return None

    instructions = program["instructions"]
    if (options["method"] == "automatic" and program["precision"] == "f64"
            and any(item["op"] == "measure" for item in instructions)):
        width = program["num_qubits"]
        # The dispatcher can select MPS for wide or memory-limited terminal
        # circuits. Bind conventionally so each experiment keeps that option.
        if width >= 20 or width > statevector_capacity("f64", options["backend_options"]):
            return None
    first_measurement = next(
        (i for i, item in enumerate(instructions) if item["op"] == "measure"), len(instructions)
    )
    if any(item["op"] not in ("gate", "save", "save_estimate")
           for item in instructions[:first_measurement]) or any(
        item["op"] != "measure" for item in instructions[first_measurement:]
    ):
        return None
    if not expressions and options["method"] == "automatic":
        return None
    omit_unused_shots(program)

    phase = circuit.global_phase
    phase_expression = phase if getattr(phase, "parameters", ()) else None
    distinct_expressions = tuple(dict.fromkeys(expressions.values()))
    bindings = []
    for row, seed in zip(rows, seeds):
        angles = {expr: _bind(expr, row) for expr in distinct_expressions}
        global_phase = program["global_phase"]
        if phase_expression is not None:
            global_phase = (global_phase + _bind(phase_expression, row)) % tau
        if not isfinite(global_phase) or not all(isfinite(angle) for angle in angles.values()):
            raise ValueError("bound gate angles and global phase must be finite")
        bindings.append({
            "angles": [angles[expr] for expr in expressions.values()],
            "phase": global_phase,
            "seed": seed,
        })

    return {
        "prepared_program": program,
        "rotation_instructions": list(expressions),
        "bindings": bindings,
    }


def omit_unused_shots(program):
    if all(item["op"] in ("gate", "save") for item in program["instructions"]):
        program.pop("shots", None)
        program.pop("memory", None)


def _bind(expression, row):
    if expression in row:
        return row[expression]
    return float(expression.bind({parameter: row[parameter] for parameter in expression.parameters}))
