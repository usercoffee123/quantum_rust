import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_cx_phase_rewrite import rewrite
from benchmark_saved_26q import long_workloads


def evolve_basis(index, gates):
    """Independent gate-by-gate evaluation on one basis input."""
    sign = 1
    for gate in gates:
        if gate["gate"] == "cx":
            if index & (1 << gate["control"]):
                index ^= 1 << gate["target"]
        elif gate["gate"] == "z":
            if index & (1 << gate["target"]):
                sign = -sign
        else:
            raise ValueError(gate)
    return index, sign


class PhaseRewriteTests(unittest.TestCase):
    def test_keeps_barriers_and_only_shortens(self):
        cx = dict(gate="cx", control=0, target=1)
        z = dict(gate="z", target=1)
        h = dict(gate="h", target=0)
        self.assertEqual(rewrite(2, [cx, z, cx]), [dict(gate="z", target=0), z])
        self.assertEqual(rewrite(2, [cx, h, cx]), [cx, h, cx])
        self.assertEqual(rewrite(2, [z, z, h, cx, cx]), [h])
        self.assertEqual(rewrite(2, [cx, z]), [cx, z])

    def test_random_small_blocks_preserve_every_basis_amplitude(self):
        rng = random.Random(43)
        for n in range(2, 7):
            for _ in range(20):
                gates = []
                for _ in range(80):
                    control, target = rng.sample(range(n), 2)
                    gates.append(dict(gate="cx", control=control, target=target)
                                 if rng.randrange(4) else dict(gate="z", target=target))
                candidate = rewrite(n, gates)
                self.assertLessEqual(len(candidate), len(gates))
                for index in range(1 << n):
                    self.assertEqual(evolve_basis(index, candidate), evolve_basis(index, gates))

    def test_saved_26q_loss_case_compresses_without_changing_map_or_phase(self):
        gates = long_workloads()["cx_stride_phase_512"]["gates"]
        end = max(i for i, gate in enumerate(gates) if gate["gate"] == "h") + 1
        candidate = rewrite(26, gates)
        self.assertEqual(len(gates), 570)
        self.assertEqual(len(candidate), 72)
        self.assertEqual(candidate[:end], gates[:end])
        # The transformation and phase are linear over GF(2). Zero and the
        # unit-vector inputs determine both for every 26-bit basis index.
        for index in [0, *(1 << wire for wire in range(26))]:
            self.assertEqual(evolve_basis(index, candidate[end:]), evolve_basis(index, gates[end:]))


if __name__ == "__main__":
    unittest.main()
