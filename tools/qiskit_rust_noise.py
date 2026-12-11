"""Import a bounded Aer Pauli and independent-readout noise model for the Rust adapter."""

import math


class UnsupportedNoiseModel(ValueError):
    """An Aer noise rule has no equivalent in the supported Rust subset."""


_FACTOR_GATES = {"id": "I", "x": "X", "y": "Y", "z": "Z"}


def _distribution(weights, size, context):
    if not size or len(weights) != size:
        raise UnsupportedNoiseModel(f"{context} needs one probability per outcome")
    if any(not math.isfinite(p) or not 0.0 <= p <= 1.0 for p in weights):
        raise UnsupportedNoiseModel(f"{context} probabilities must be finite and in [0, 1]")
    total = math.fsum(weights)
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise UnsupportedNoiseModel(f"{context} probabilities must sum to one")
    return (p / total for p in weights)


def _wire_tuple(wires, width, n, context):
    if (len(wires) != width or len(set(wires)) != width
            or any(type(q) is not int or not 0 <= q < n for q in wires)):
        raise UnsupportedNoiseModel(f"{context} needs {width} distinct ordered qubit operands")
    return tuple(wires)


def _pauli_product(branch, width, operation):
    context = f"Aer quantum error on {operation!r}"
    factors = ["I"] * width
    assigned = set()
    for instruction in branch:
        name = instruction["name"]
        if set(instruction) - {"name", "qubits", "params"}:
            raise UnsupportedNoiseModel(f"{context} contains an unsupported instruction attribute")
        operands = instruction["qubits"]
        params = instruction.get("params", ())
        if name == "pauli" and len(params) == 1 and isinstance(params[0], str):
            label = params[0]
        elif name in _FACTOR_GATES and not params:
            label = _FACTOR_GATES[name]
        else:
            raise UnsupportedNoiseModel(f"{context} contains unsupported instruction {name!r}")
        if not label or any(factor not in "IXYZ" for factor in label):
            raise UnsupportedNoiseModel(f"{context} contains a noncanonical Pauli label")
        local = _wire_tuple(operands, len(label), width, context)
        if assigned.intersection(local):
            raise UnsupportedNoiseModel(f"{context} repeats an operand within a Pauli product")
        assigned.update(local)
        for q, factor in zip(local, reversed(label)):
            factors[q] = factor
    return "".join(reversed(factors))


def _pauli_terms(entry, width, operation):
    branches = entry["instructions"]
    probabilities = _distribution(entry["probabilities"], len(branches), "Aer quantum error")
    grouped = {}
    for branch, probability in zip(branches, probabilities):
        label = _pauli_product(branch, width, operation)
        if probability > 0:
            grouped.setdefault(label, []).append(probability)
    return {label: math.fsum(values) for label, values in grouped.items()}


def _readout_pair(entry):
    context = "Aer single-qubit readout error"
    matrix = entry["probabilities"]
    if len(matrix) != 2 or any(len(row) != 2 for row in matrix):
        raise UnsupportedNoiseModel(f"{context} needs a 2-by-2 probability matrix")
    row0, row1 = (list(_distribution(row, 2, context)) for row in matrix)
    return row0[1], row1[0]


def _insert(mapping, key, value):
    if key in mapping:
        raise UnsupportedNoiseModel(f"duplicate Aer noise rule for {key!r}")
    mapping[key] = value


class AerPauliNoise:
    """Lower Aer Pauli distributions on supported *original* native gate operands.

    The adapter calls channel() only on original circuit instructions, including
    those nested in conditional blocks. Aer local rules override all-qubit rules
    on the same operation and ordered wire tuple. Unsupported rules are rejected,
    even if the particular circuit would not execute them.
    """

    def __init__(self, noise_model, num_qubits, native_gates):
        from qiskit_aer.noise import NoiseModel

        if not isinstance(noise_model, NoiseModel):
            raise TypeError("noise_model must be a Qiskit Aer NoiseModel")
        # Aer does not serialize custom circuit rewrites, including delay relaxation.
        if getattr(noise_model, "_custom_noise_passes", ()):
            raise UnsupportedNoiseModel("Aer custom noise passes are not supported")
        self._default = {}
        self._local = {}
        default_readout = None
        local_readout = {}
        for entry in noise_model.to_dict(serializable=True)["errors"]:
            kind, operations = entry["type"], entry["operations"]
            wire_sets = entry.get("gate_qubits")
            if kind == "qerror":
                if set(entry) - {"type", "operations", "gate_qubits", "id", "instructions", "probabilities"}:
                    raise UnsupportedNoiseModel("unsupported Aer quantum error placement")
                for operation in operations:
                    if operation not in native_gates:
                        raise UnsupportedNoiseModel(f"unsupported Aer quantum error operation {operation!r}")
                    width = 2 if operation in ("cx", "cz") else 1
                    terms = _pauli_terms(entry, width, operation)
                    if wire_sets is None:
                        _insert(self._default, operation, terms)
                    else:
                        for wires in wire_sets:
                            ordered = _wire_tuple(wires, width, num_qubits, f"Aer {operation!r} error")
                            _insert(self._local, (operation, ordered), terms)
            elif kind == "roerror" and operations == ["measure"]:
                if set(entry) - {"type", "operations", "gate_qubits", "probabilities"}:
                    raise UnsupportedNoiseModel("unsupported Aer readout error placement")
                pair = _readout_pair(entry)
                if wire_sets is None:
                    if default_readout is not None:
                        raise UnsupportedNoiseModel("duplicate Aer all-qubit readout error")
                    default_readout = pair
                else:
                    for wires in wire_sets:
                        (qubit,) = _wire_tuple(wires, 1, num_qubits, "Aer readout error")
                        _insert(local_readout, qubit, pair)
            else:
                raise UnsupportedNoiseModel(f"unsupported Aer noise rule {kind!r} on {operations!r}")
        self.readout_errors = []
        for qubit in range(num_qubits):
            pair = local_readout.get(qubit, default_readout)
            if pair is not None:
                self.readout_errors.append({"qubit": qubit, "p_1_given_0": pair[0], "p_0_given_1": pair[1]})

    def channel(self, operation_name, qargs, *, native):
        ordered = tuple(qargs)
        terms = self._local.get((operation_name, ordered), self._default.get(operation_name))
        if terms is None:
            return None
        if not native or len(ordered) != len(next(iter(terms))):
            raise UnsupportedNoiseModel(f"Aer quantum error on {operation_name!r} requires a native Rust gate")
        if len(ordered) == 1:
            return {"kind": "pauli", "target": ordered[0],
                    **{factor.lower(): p for factor, p in terms.items() if factor != "I"}}
        return {"kind": "pauli_pair", "targets": list(ordered), "terms": [
            {"pauli": label, "probability": p} for label, p in terms.items()
        ]}
