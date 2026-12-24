"""Lower Aer save instructions to Rust queries and restore their result types."""

from base64 import b64decode


SAVE_NAMES = frozenset((
    "save_statevector", "save_statevector_dict", "save_amplitudes", "save_amplitudes_sq",
    "save_probabilities", "save_probabilities_dict", "save_density_matrix",
))


def add_save_instructions(target):
    from qiskit.circuit import Instruction

    # The Aer package is only needed when constructing or lowering its saves.
    # Variable-width target entries keep their operands through transpilation.
    for name in sorted(SAVE_NAMES | {"save_expval"}):
        target.add_instruction(Instruction, name=name)


def save_query(operation, wires, width):
    from qiskit_aer.library import (
        SaveAmplitudes, SaveAmplitudesSquared, SaveDensityMatrix, SaveProbabilities, SaveProbabilitiesDict,
        SaveStatevector, SaveStatevectorDict,
    )

    if isinstance(operation, (SaveStatevector, SaveStatevectorDict)) and operation._subtype in (
        "single", "list", "c_single", "c_list",
    ):
        if tuple(wires) != tuple(range(width)):
            raise ValueError("save_statevector requires all qubits in circuit order")
        return {"kind": "statevector"}
    amplitudes = isinstance(operation, SaveAmplitudes) and operation._subtype in ("single", "list", "c_single", "c_list")
    average_modes = ("average", "c_average", "list", "c_list")
    squared = isinstance(operation, SaveAmplitudesSquared) and operation._subtype in average_modes
    if amplitudes or squared:
        if tuple(wires) != tuple(range(width)):
            raise ValueError(f"{operation.name} requires all qubits in circuit order")
        return {"kind": "amplitudes_squared" if squared else "amplitudes",
                "indices": list(operation.params)}
    if isinstance(operation, (SaveProbabilities, SaveProbabilitiesDict)) and operation._subtype in average_modes:
        return {"kind": "probabilities", "qubits": list(wires)}
    if isinstance(operation, SaveDensityMatrix) and operation._subtype in average_modes:
        query = {"kind": "density_matrix"}
        if list(wires) != list(range(width)):
            query["qubits"] = list(wires)
        return query
    raise ValueError(f"unsupported save instruction or result subtype for {operation.name!r}")


def pack_statevector_saves(request):
    """Select compact transport for a backend request, including prepared batches."""
    program = request.get("prepared_program", request)
    packed = []
    for item in program["instructions"]:
        if item["op"] == "save" and item["query"]["kind"] == "statevector":
            item["query"]["kind"] = "packed_statevector"
            packed.append(item["query"])
    return packed


def saved_data(circuit, output, zero_threshold=1e-10):
    """Return each requested snapshot with the corresponding Aer result type."""
    values = output.get("snapshots", {})
    if not values:
        return {}, {}, {}

    import numpy as np
    from qiskit.quantum_info import DensityMatrix, Statevector

    data, types, subtypes = {}, {}, {}

    def convert(operation, value):
        if operation.name == "save_expval":
            return float(value)
        if operation.name in ("save_probabilities", "save_amplitudes_sq"):
            return np.asarray(value, dtype=np.float64)
        elif operation.name == "save_probabilities_dict":
            return {i: float(p) for i, p in enumerate(value) if p > zero_threshold}
        elif operation.name == "save_density_matrix":
            pairs = np.asarray(value, dtype=np.float64)
            return DensityMatrix(pairs[..., 0] + 1j * pairs[..., 1])
        else:
            if isinstance(value, dict):
                encoding = value.get("encoding")
                if encoding == "complex_f64_le":
                    vector = np.frombuffer(value["data"], dtype="<c16").astype(np.complex128, copy=False)
                elif encoding == "complex_f64_le_base64":
                    vector = np.frombuffer(b64decode(value["data"], validate=True), dtype="<c16").astype(
                        np.complex128, copy=True
                    )
                else:
                    raise ValueError("unsupported saved statevector encoding")
                if vector.size != 1 << circuit.num_qubits:
                    raise ValueError("saved statevector length does not match circuit width")
            else:
                pairs = np.asarray(value, dtype=np.float64).reshape(-1, 2)
                vector = pairs.view(np.complex128).reshape(-1)
            if operation.name == "save_statevector":
                return Statevector(vector)
            elif operation.name == "save_statevector_dict":
                # Aer removes small real and imaginary components before testing magnitude.
                vector.real[np.abs(vector.real) < zero_threshold] = 0
                vector.imag[np.abs(vector.imag) < zero_threshold] = 0
                return {hex(int(i)): complex(vector[i]) for i in np.flatnonzero(np.abs(vector) > zero_threshold)}
            else:
                return vector

    for operation in save_operations(circuit):
        label = operation.label
        if label not in values:
            continue
        value = values[label]
        subtype = operation._subtype
        if subtype == "c_list":
            data[label] = {word: [convert(operation, item) for item in items] for word, items in value.items()}
        elif subtype in ("c_single", "c_average"):
            data[label] = {word: convert(operation, item) for word, item in value.items()}
        elif subtype == "list":
            data[label] = [convert(operation, item) for item in value]
        else:
            data[label] = convert(operation, value)
        types[label] = operation.name
        subtypes[label] = subtype
    return data, types, subtypes


def save_operations(circuit):
    from qiskit.circuit import ControlFlowOp

    for item in circuit.data:
        operation = item.operation
        if operation.name in SAVE_NAMES or operation.name == "save_expval":
            yield operation
        elif isinstance(operation, ControlFlowOp):
            for block in operation.blocks:
                yield from save_operations(block)
