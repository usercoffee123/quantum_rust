"""Translate Aer errors into one- and two-qubit Rust noise channels."""

from collections import OrderedDict
import math
from threading import Lock


class UnsupportedNoiseModel(ValueError):
    """An Aer noise rule has no equivalent in the supported Rust subset."""


_FACTOR_GATES = {"id": "I", "x": "X", "y": "Y", "z": "Z"}
_KRAUS_CACHE = OrderedDict()
_KRAUS_CACHE_LOCK = Lock()
_KRAUS_CACHE_CAPACITY = 128
_MAX_KRAUS_KEY_BYTES = 32 << 10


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


def _readout_matrix(entry, size):
    matrix = entry["probabilities"]
    if len(matrix) != size:
        raise UnsupportedNoiseModel(f"Aer readout error needs a {size}-by-{size} probability matrix")
    return [list(_distribution(row, size, "Aer readout error")) for row in matrix]


def _kraus_key(error, width):
    """Snapshot canonical error semantics, ignoring circuit and error object identity."""
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit import Instruction, Reset
    from qiskit.circuit.library import IGate, PauliGate, XGate, YGate, ZGate
    from qiskit_aer.noise import QuantumError

    if type(error) is not QuantumError or error.num_qubits != width or error.size > 64:
        return None
    factor_types = {
        "id": (IGate, type(IGate())), "x": (XGate, type(XGate())),
        "y": (YGate, type(YGate())), "z": (ZGate, type(ZGate())),
        "reset": (Reset, type(Reset())),
    }
    chunks = []
    matrix_bytes = 0
    for circuit, probability in zip(error.circuits, error.probabilities):
        if (type(circuit) is not QuantumCircuit or circuit.num_qubits != width
                or circuit.num_clbits or len(circuit.data) > 16):
            return None
        instructions = []
        for item in circuit.data:
            op = item.operation
            if item.clbits or getattr(op, "condition", None) is not None:
                return None
            payload = ()
            if (op.name == "kraus" and type(op) is Instruction
                    and 1 <= op.num_qubits <= width and 1 <= len(op.params) <= 16):
                shape = (1 << op.num_qubits,) * 2
                if any(type(p) is not np.ndarray or p.shape != shape or p.dtype.kind not in "iufc"
                       for p in op.params):
                    return None
                matrix_bytes += sum(p.nbytes for p in op.params)
                if matrix_bytes > _MAX_KRAUS_KEY_BYTES:
                    return None
                payload = tuple((p.dtype.str, p.tobytes()) for p in op.params)
            elif op.name == "pauli" and type(op) is PauliGate:
                if len(op.params) != 1 or not isinstance(op.params[0], str):
                    return None
                payload = tuple(op.params)
            elif type(op) not in factor_types.get(op.name, ()) or op.params:
                return None
            operands = tuple(circuit.find_bit(qubit).index for qubit in item.qubits)
            instructions.append((op.name, operands, payload))
        # Superoperators are insensitive to a Kraus branch's global phase.
        chunks.append((float(probability), tuple(instructions)))
    return width, tuple(chunks)


def kraus_operators(error, width):
    """Return Kraus operators ordered by the original instruction operands."""
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info import Kraus

    key = _kraus_key(error, width)
    if key is not None:
        key = (Kraus.atol, Kraus.rtol, key)
        with _KRAUS_CACHE_LOCK:
            cached = _KRAUS_CACHE.get(key)
            if cached is not None:
                _KRAUS_CACHE.move_to_end(key)
                return [[[list(value) for value in row] for row in matrix] for matrix in cached]
    try:
        channel = Kraus(error)
    except (TypeError, ValueError, QiskitError) as exc:
        raise UnsupportedNoiseModel("could not convert an Aer error to Kraus operators") from exc
    if channel.dim != (1 << width, 1 << width) or not channel.is_cptp():
        raise UnsupportedNoiseModel("Aer error must be trace preserving and match its operands")
    operators = [[[[float(z.real), float(z.imag)] for z in row] for row in matrix]
                 for matrix in channel.data]
    if key is not None and _kraus_key(error, width) == key[-1]:
        immutable = tuple(tuple(tuple(tuple(value) for value in row) for row in matrix)
                          for matrix in operators)
        with _KRAUS_CACHE_LOCK:
            _KRAUS_CACHE[key] = immutable
            if len(_KRAUS_CACHE) > _KRAUS_CACHE_CAPACITY:
                _KRAUS_CACHE.popitem(last=False)
    return operators


def _insert(mapping, key, value):
    if key in mapping:
        raise UnsupportedNoiseModel(f"duplicate Aer noise rule for {key!r}")
    mapping[key] = value


class AerPauliNoise:
    """Resolve original instruction names, labels and ordered operands as Aer does."""

    def __init__(self, noise_model, num_qubits, native_gates, *, operation_widths=None):
        from qiskit.circuit import Delay
        from qiskit_aer.noise import NoiseModel, RelaxationNoisePass

        if not isinstance(noise_model, NoiseModel):
            raise TypeError("noise_model must be a Qiskit Aer NoiseModel")
        self._relaxation = tuple(getattr(noise_model, "_custom_noise_passes", ()))
        if any(type(p) is not RelaxationNoisePass or p._ops != (Delay,) for p in self._relaxation):
            raise UnsupportedNoiseModel("Aer custom noise passes other than delay relaxation are not supported")

        self._default = {}
        self._local = {}
        default_readout = None
        local_readout = {}
        correlated_readout = {}
        widths = {name: 2 if name in ("cx", "cz") else 1 for name in native_gates}
        widths.update(operation_widths or {})
        for entry in noise_model.to_dict()["errors"]:
            kind, operations = entry["type"], entry["operations"]
            wire_sets = entry.get("gate_qubits")
            if kind == "qerror":
                if set(entry) - {"type", "operations", "gate_qubits", "id", "instructions", "probabilities"}:
                    raise UnsupportedNoiseModel("unsupported Aer quantum error placement")
                for operation in operations:
                    if operation not in widths:
                        raise UnsupportedNoiseModel(f"unsupported Aer quantum error operation {operation!r}")
                    width = widths[operation]
                    if wire_sets is None:
                        original = noise_model._default_quantum_errors[operation]
                        _insert(self._default, operation, self._quantum_rule(entry, width, operation, original))
                    else:
                        for wires in wire_sets:
                            ordered = _wire_tuple(wires, width, num_qubits, f"Aer {operation!r} error")
                            original = noise_model._local_quantum_errors[operation][ordered]
                            rule = self._quantum_rule(entry, width, operation, original)
                            _insert(self._local, (operation, ordered), rule)
            elif kind == "roerror" and operations == ["measure"]:
                if set(entry) - {"type", "operations", "gate_qubits", "probabilities"}:
                    raise UnsupportedNoiseModel("unsupported Aer readout error placement")
                size = len(entry["probabilities"])
                if size not in (2, 4) or (wire_sets is None and size != 2):
                    raise UnsupportedNoiseModel("Aer readout errors support one or two ordered qubits")
                matrix = _readout_matrix(entry, size)
                if size == 4:
                    for wires in wire_sets:
                        pair = _wire_tuple(wires, 2, num_qubits, "Aer correlated readout error")
                        _insert(correlated_readout, pair, matrix)
                elif wire_sets is None:
                    if default_readout is not None:
                        raise UnsupportedNoiseModel("duplicate Aer all-qubit readout error")
                    default_readout = matrix
                else:
                    for wires in wire_sets:
                        (qubit,) = _wire_tuple(wires, 1, num_qubits, "Aer readout error")
                        _insert(local_readout, qubit, matrix)
            else:
                raise UnsupportedNoiseModel(f"unsupported Aer noise rule {kind!r} on {operations!r}")
        self._default_readout = default_readout
        self._local_readout = local_readout
        self._correlated_readout = correlated_readout
        self.num_qubits = num_qubits

    @staticmethod
    def _quantum_rule(entry, width, operation, original):
        if original.num_qubits != width:
            raise UnsupportedNoiseModel(f"Aer {operation!r} error must match its gate arity")
        try:
            return width, "pauli", _pauli_terms(entry, width, operation)
        except UnsupportedNoiseModel:
            # Converting an Aer error can form a dense superoperator. A calibrated
            # model may contain errors for many gates the circuit never reaches.
            return width, "uncompiled_kraus", original

    @property
    def readout_errors(self):
        return self.readout_for(())[0]

    def readout_for(self, terminal, measured_qubits=None):
        """Apply eligible pairs to terminal measurements in noise-model operand order."""
        measured = {item["qubit"] for item in terminal}
        pairs = [pair for pair in self._correlated_readout if measured.issuperset(pair)]
        paired = {qubit for pair in pairs for qubit in pair}
        independent = []
        qubits = range(self.num_qubits) if measured_qubits is None else sorted(measured_qubits)
        for qubit in qubits:
            matrix = self._local_readout.get(qubit, self._default_readout)
            if matrix is not None and qubit not in paired:
                independent.append({"qubit": qubit, "p_1_given_0": matrix[0][1], "p_0_given_1": matrix[1][0]})
        return independent, [
            {"qubits": list(pair), "probabilities": self._correlated_readout[pair]}
            for pair in pairs
        ]

    def delay_channels(self, delay, qargs):
        for noise_pass in self._relaxation:
            error = noise_pass._thermal_relaxation_error(delay, list(qargs))
            if error is not None and not error.ideal():
                yield {"kind": "kraus", "targets": qargs, "operators": kraus_operators(error, 1)}

    def channel(self, operation_name, qargs, *, native):
        ordered = tuple(qargs)
        local_key = (operation_name, ordered)
        if local_key in self._local:
            rules, key = self._local, local_key
        else:
            rules, key = self._default, operation_name
        rule = rules.get(key)
        if rule is None:
            return None
        width, kind, terms = rule
        if not native or len(ordered) != width:
            raise UnsupportedNoiseModel(
                f"Aer quantum error on {operation_name!r} requires a native Rust gate or supported standard gate"
            )
        if kind == "uncompiled_kraus":
            terms = kraus_operators(terms, width)
            kind = "kraus"
            rules[key] = (width, kind, terms)
        if kind == "kraus":
            return {"kind": "kraus", "targets": list(ordered), "operators": terms}
        if len(ordered) == 1:
            return {"kind": "pauli", "target": ordered[0],
                    **{factor.lower(): p for factor, p in terms.items() if factor != "I"}}
        return {"kind": "pauli_pair", "targets": list(ordered), "terms": [
            {"pauli": label, "probability": p} for label, p in terms.items()
        ]}
