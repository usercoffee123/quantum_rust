import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_wide_fusion import best_blocks


def h(q):
    return {"gate": "h", "target": q}


def cx(a, b):
    return {"gate": "cx", "control": a, "target": b}


class WideFusionAuditTests(unittest.TestCase):
    def plan(self, gates, *, max_wire=15, enabled=True):
        return best_blocks(gates, window=64, minimum={3: 6, 4: 9},
                           max_wire=max_wire, enabled=enabled)

    def test_skips_disjoint_gates_and_stops_at_the_first_overlapping_fence(self):
        gates = [h(0), h(9), cx(0, 1), h(1), cx(1, 2), h(2), h(0), cx(2, 8), h(1)]
        adjacent, dependency, blocks = self.plan(gates)
        self.assertLess(adjacent[3], 6)
        self.assertEqual(dependency[3], 6)
        self.assertEqual(blocks, [{"wires": [0, 1, 2], "indices": [0, 2, 3, 4, 5, 6]}])

    def test_counts_opportunity_even_if_layout_is_unsupported_or_fusion_disabled(self):
        gates = [h(0), cx(0, 2), h(2), cx(2, 20), h(20), h(0)]
        self.assertEqual(self.plan(gates), ({3: 6, 4: 0}, {3: 6, 4: 0}, []))
        gates[3:] = [cx(2, 3), h(3), h(0)]
        self.assertEqual(self.plan(gates, enabled=False), ({3: 6, 4: 0}, {3: 6, 4: 0}, []))

    def test_rejects_permutation_or_phase_only_wires(self):
        gates = [h(0), cx(0, 1), cx(1, 2)] + [{"gate": "z", "target": 2}] * 12
        self.assertEqual(self.plan(gates), ({3: 0, 4: 0}, {3: 0, 4: 0}, []))
