"""Qiskit V2 sampling and expectation-value primitives for the Rust backend."""

from math import isfinite
from numbers import Integral, Real

import numpy as np
from qiskit.circuit import Barrier, Delay, Gate
from qiskit.primitives import (
    BaseEstimatorV2, BaseSamplerV2, BitArray, DataBin, PrimitiveJob, PrimitiveResult,
    PubResult, SamplerPubResult,
)
from qiskit.primitives.containers.estimator_pub import EstimatorPub
from qiskit.primitives.containers.sampler_pub import SamplerPub

if __package__:
    from .qiskit_rust_adapter import to_program
    from .qiskit_rust_backend import RustBackend
    from .qiskit_rust_options import DEFAULT_SHOTS
    from .qiskit_rust_parameters import prepared_request
    from .qiskit_rust_runner import RustRequestError
else:
    from qiskit_rust_adapter import to_program
    from qiskit_rust_backend import RustBackend
    from qiskit_rust_options import DEFAULT_SHOTS
    from qiskit_rust_parameters import prepared_request
    from qiskit_rust_runner import RustRequestError


class RustSamplerV2(BaseSamplerV2):
    """Sample circuits through RustBackend with one BitArray per named register."""

    def __init__(self, *, backend=None, default_shots=DEFAULT_SHOTS, seed=None):
        if not isinstance(default_shots, Integral) or isinstance(default_shots, bool):
            raise TypeError("default_shots must be an integer")
        if default_shots <= 0:
            raise ValueError("default_shots must be positive")
        self._backend = RustBackend() if backend is None else backend
        self._default_shots = default_shots
        self._seed = seed

    @property
    def backend(self):
        return self._backend

    def run(self, pubs, *, shots=None):
        if self._backend.options.device != "CPU":
            raise ValueError("RustSamplerV2 requires the CPU backend")
        shots = self._default_shots if shots is None else shots
        pubs = [SamplerPub.coerce(pub, shots) for pub in pubs]
        job = PrimitiveJob(self._run, pubs)
        job._submit()
        return job

    def _run(self, pubs):
        by_shots = {}
        for index, pub in enumerate(pubs):
            by_shots.setdefault(pub.shots, []).append((index, pub))

        results = [None] * len(pubs)
        seed_options = {} if self._seed is None else {"seed_simulator": self._seed}
        for shots, group in by_shots.items():
            circuits = [
                circuit for _, pub in group
                for circuit in pub.parameter_values.bind_all(pub.circuit).flat
            ]
            result = (
                self._backend.run(circuits, shots=shots, memory=True, **seed_options).result()
                if circuits else None
            )
            offset = 0
            for index, pub in group:
                size = pub.parameter_values.size
                memories = (result.data(i).get("memory") for i in range(offset, offset + size))
                results[index] = _sampler_result(pub, memories)
                offset += size

        return PrimitiveResult(results, metadata={"version": 2})


def _sampler_result(pub, memories):
    width = pub.circuit.num_clbits
    num_bytes = (width + 7) // 8
    raw = np.zeros((pub.parameter_values.size, pub.shots, num_bytes), dtype=np.uint8)
    for row, memory in enumerate(memories):
        if memory is not None:
            raw[row] = BitArray.from_samples(memory, num_bits=width).array
    shots = BitArray(raw.reshape((*pub.shape, pub.shots, num_bytes)), width)
    data = {
        reg.name: shots.slice_bits([pub.circuit.find_bit(bit).index for bit in reg])
        for reg in pub.circuit.cregs
    }
    return SamplerPubResult(DataBin(**data, shape=pub.shape), metadata={
        "shots": pub.shots, "circuit_metadata": pub.circuit.metadata,
    })


class RustEstimatorV2(BaseEstimatorV2):
    """Evaluate weighted Pauli observables for ideal, unitary circuits.

    Precision zero returns exact simulator expectations. Positive precision
    adds seeded Gaussian noise with the requested standard deviation.
    """

    def __init__(self, *, backend=None, default_precision=0.0, seed=None):
        self._backend = RustBackend() if backend is None else backend
        self._default_precision = _precision(default_precision)
        self._seed = seed

    def run(self, pubs, *, precision=None):
        precision = self._default_precision if precision is None else _precision(precision)
        pubs = [EstimatorPub.coerce(pub, precision) for pub in pubs]
        width = self._backend._width
        for pub in pubs:
            _precision(pub.precision)
            if width is not None and pub.circuit.num_qubits > width:
                raise ValueError(f"circuit exceeds the backend width of {width} qubits")
            if any(not isinstance(item.operation, (Gate, Barrier, Delay)) for item in pub.circuit.data):
                raise ValueError("RustEstimatorV2 requires an ideal circuit without measurement or reset")
        settings = dict(self._backend.options)
        if settings.pop("device") != "CPU":
            raise ValueError("RustEstimatorV2 requires the CPU backend")
        if settings["noise_model"] is not None:
            raise ValueError("RustEstimatorV2 requires a backend without a noise model")
        prepare = settings.pop("runtime_parameter_bind_enable")
        settings.pop("zero_threshold")
        settings.pop("seed_simulator")
        settings.update(shots=None, memory=False, seed=0)
        job = PrimitiveJob(self._run, pubs, settings, prepare)
        job._submit()
        return job

    def _run(self, pubs, settings, prepare):
        requests = []
        placements = []
        arrays = [np.empty(pub.shape, dtype=float) for pub in pubs]
        for pub, evs in zip(pubs, arrays):
            for group, rows in _observable_groups(pub).items():
                queries = [
                    {"label": str(i), "query": {"kind": "expectation", "terms": [
                        {"pauli": pauli, "weight": coefficient}
                        for pauli, coefficient in observable
                    ]}}
                    for i, observable in enumerate(group)
                ]
                options = dict(settings, results=queries)
                bindings = [row for row, _ in rows]
                prepared = (
                    prepared_request(pub.circuit, bindings, [0] * len(rows), options)
                    if prepare and pub.circuit.parameters else None
                )
                if prepared is not None:
                    requests.append(prepared)
                else:
                    requests.extend(to_program(pub.circuit.assign_parameters(row) if row else pub.circuit,
                                               **options) for row in bindings)
                placements.extend((evs, positions) for _, positions in rows)

        if requests:
            responses = self._backend._execute(requests, len(placements) - len(requests))
            for response, (evs, positions) in zip(responses, placements):
                if isinstance(response, RustRequestError):
                    raise response
                for i, indices in enumerate(positions):
                    evs.flat[indices] = response["results"][str(i)]

        rng = np.random.default_rng(self._seed)
        results = []
        for pub, evs in zip(pubs, arrays):
            if pub.precision:
                evs = np.asarray(rng.normal(evs, pub.precision)).reshape(pub.shape)
            data = DataBin(evs=evs, stds=np.full(pub.shape, pub.precision), shape=pub.shape)
            results.append(PubResult(data, metadata={
                "target_precision": pub.precision, "circuit_metadata": pub.circuit.metadata,
            }))
        return PrimitiveResult(results, metadata={"version": 2})


def _precision(value):
    if not isinstance(value, Real) or not isfinite(value) or value < 0:
        raise ValueError("precision must be finite and nonnegative")
    return value


def _observable_groups(pub):
    """Group parameter rows that require the same weighted Pauli queries."""
    parameters = tuple(pub.circuit.parameters)
    bindings = pub.parameter_values.as_array(parameters).reshape(pub.parameter_values.size, len(parameters))
    if not np.isfinite(bindings).all():
        raise ValueError("bound parameter values must be finite")
    row_indices = np.arange(len(bindings)).reshape(pub.parameter_values.shape)
    row_indices, observables = np.broadcast_arrays(row_indices, pub.observables)
    by_row = {}
    for output, (row, observable) in enumerate(zip(row_indices.flat, observables.flat)):
        key = tuple(sorted(observable.items()))
        if any(set(pauli) - set("IXYZ") for pauli, _ in key):
            raise ValueError("RustEstimatorV2 supports Pauli observables over I, X, Y, and Z")
        by_row.setdefault(row, {}).setdefault(key, []).append(output)
    groups = {}
    for row, queries in by_row.items():
        group = tuple(sorted(queries))
        values = dict(zip(parameters, bindings[row]))
        positions = [queries[observable] for observable in group]
        groups.setdefault(group, []).append((values, positions))
    return groups
