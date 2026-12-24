"""Scalable gate fixtures for the practitioner statevector benchmark."""

from math import isqrt, pi
from operator import index
from random import Random


FAMILIES = ("maxcut_qaoa", "ising_quench", "hardware_vqe", "random_su4")


def _validated_width(width, family):
    width = index(width)
    if width < 4:
        raise ValueError("practitioner workloads require at least four qubits")
    if family not in FAMILIES:
        raise ValueError(f"unknown practitioner workload {family!r}")
    return width


def _maxcut_qaoa(width, layers, seed):
    """Weighted cycle and opposite-half matching with an RX mixer."""
    edges = [(wire, (wire + 1) % width) for wire in range(width)]
    half = width // 2
    edges.extend((wire, wire + half) for wire in range(half))
    weights = Random(seed)
    weighted_edges = [(a, b, weights.randint(5, 15) / 10) for a, b in edges]
    angles = Random(seed + 1)
    gates = [dict(gate="h", target=wire) for wire in range(width)]
    for _ in range(layers):
        gamma = angles.uniform(0.2, 0.9)
        beta = angles.uniform(0.15, 0.45)
        gates.extend(dict(gate="rzz", targets=[a, b], theta=-gamma * weight)
                     for a, b, weight in weighted_edges)
        gates.extend(dict(gate="rx", target=wire, theta=2 * beta) for wire in range(width))
    return gates


def _checkerboard(width):
    columns = isqrt(width - 1) + 1
    return columns, [wire for wire in range(width) if (wire // columns + wire % columns) % 2]


def _ising_quench(width, layers):
    """Symmetric Trotter steps on an open two-dimensional spin lattice."""
    columns, occupied = _checkerboard(width)
    edges = [(wire, wire + 1) for wire in range(width - 1) if wire % columns < columns - 1]
    edges.extend((wire, wire + columns) for wire in range(width - columns))
    gates = [dict(gate="x", target=wire) for wire in occupied]
    coupling, field, dt = 0.8, 1.05, 0.4
    for _ in range(layers):
        gates.extend(dict(gate="rx", target=wire, theta=-field * dt) for wire in range(width))
        gates.extend(dict(gate="rzz", targets=[a, b], theta=-2 * coupling * dt) for a, b in edges)
        gates.extend(dict(gate="rx", target=wire, theta=-field * dt) for wire in range(width))
    return gates


def _hardware_vqe(width, layers, seed):
    """One layer of bound Y/Z rotations and one nearest-neighbor CX matching."""
    rng = Random(seed)
    gates = []
    for layer in range(layers):
        for wire in range(width):
            for gate in ("ry", "rz"):
                gates.append(dict(gate=gate, target=wire, theta=rng.uniform(-pi, pi)))
        gates.extend(dict(gate="cx", control=wire, target=wire + 1)
                     for wire in range(layer % 2, width - 1, 2))
    return gates


def _random_su4(width, layers, seed):
    """Seeded Quantum Volume–style matchings of Haar-random SU(4) gates."""
    import numpy as np

    pairs = Random(seed)
    rng = np.random.default_rng(Random(seed + 1).getrandbits(128))
    gates = []
    for _ in range(layers):
        order = list(range(width))
        pairs.shuffle(order)
        for a, b in zip(order[::2], order[1::2]):
            gaussian = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
            unitary, triangular = np.linalg.qr(gaussian)
            # Fix the QR column phases for Haar U(4), then remove the global phase for SU(4).
            unitary *= np.exp(1j * np.angle(np.diag(triangular)))
            unitary *= np.exp(-0.25j * np.angle(np.linalg.det(unitary)))
            matrix = [[[float(z.real), float(z.imag)] for z in row] for row in unitary]
            gates.append(dict(gate="unitary2", targets=[a, b], matrix=matrix))
    return gates


def gate_list(width, family, layers, seed):
    """Return JSON-ready gates in application order for exactly the requested layers.

    At a fixed width and seed, increasing the layer count appends gates to the
    smaller fixture. The Ising fixture uses fixed physical parameters.
    """
    width = _validated_width(width, family)
    layers = index(layers)
    seed = index(seed)
    if layers < 1:
        raise ValueError("practitioner workloads require at least one layer")
    if family == "ising_quench":
        return _ising_quench(width, layers)
    builder = {
        "maxcut_qaoa": _maxcut_qaoa,
        "hardware_vqe": _hardware_vqe,
        "random_su4": _random_su4,
    }[family]
    return builder(width, layers, seed)


def validation_probes(width, family, seed, count):
    """Include workload-specific support and symmetry checks in bounded probes.

    QAOA probes form bit-complement pairs, with one extra probe for an odd
    count. Ising probes include the checkerboard Néel state and its nearby
    one-spin flips as space permits. The remaining probes are seeded samples.
    """
    width = _validated_width(width, family)
    size = 1 << width
    count = min(index(count), size)
    if count < 1:
        raise ValueError("at least one validation probe is required")
    if count == size:
        return list(range(size))

    rng = Random(index(seed))
    if family == "maxcut_qaoa":
        pair_count = count // 2
        lower = {0} if pair_count else set()
        while len(lower) < pair_count:
            lower.add(rng.randrange(size // 2))
        probes = lower | {(size - 1) ^ probe for probe in lower}
    elif family == "ising_quench":
        _, occupied = _checkerboard(width)
        neel = sum(1 << wire for wire in occupied)
        anchors = [neel, *(neel ^ (1 << wire) for wire in range(width))]
        probes = set(anchors[:max(1, count // 2)])
    else:
        probes = {0}
    while len(probes) < count:
        probes.add(rng.randrange(size))
    return sorted(probes)
