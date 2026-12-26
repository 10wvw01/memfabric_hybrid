import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import trans_all_phase_test as trans


class TransEntrypointTest(unittest.TestCase):
    @staticmethod
    def make_child(exitcode):
        child = MagicMock()
        child.exitcode = exitcode
        child.is_alive.return_value = False
        return child

    def test_child_failures_reach_main_exit(self):
        for codes, expected in [((0, 0), 0), ((0, 1), 1), ((-15, 0), 1)]:
            with self.subTest(codes=codes):
                children = [self.make_child(code) for code in codes]
                with (
                    patch.object(trans, "TransAllPhaseTest"),
                    patch.object(trans.multiprocessing, "Process", side_effect=children),
                ):
                    self.assertEqual(trans.main_process(), expected)

    def test_stuck_children_are_terminated(self):
        stuck = self.make_child(None)
        stuck.is_alive.return_value = True
        finished = self.make_child(0)
        trans.stop_stuck_children([finished, stuck], budget=0.1)
        stuck.terminate.assert_called_once()
        stuck.kill.assert_called_once()
        finished.terminate.assert_not_called()

    def test_pattern_matches_cpp_formula(self):
        pattern = trans.make_pattern(0x10, 8)
        for idx in range(8):
            expected = (0x10 * trans.PATTERN_MULT ^ idx) & 0xFFFFFFFF
            self.assertEqual(int(pattern[idx]), expected)

    def test_pattern_keeps_tag_difference(self):
        first = trans.make_pattern(1 << 16, 4)
        second = trans.make_pattern(2 << 16, 4)
        self.assertFalse(np.array_equal(first, second))

    def test_session_id_uses_port_base(self):
        self.assertEqual(trans.session_id(0), f"127.0.0.1:{trans.SESSION_PORT_BASE}")
        self.assertEqual(trans.session_id(3), f"127.0.0.1:{trans.SESSION_PORT_BASE + 3}")

    def test_raise_failure_logs_params(self):
        with self.assertLogs(level="ERROR") as captured:
            with self.assertRaisesRegex(RuntimeError, "register_memory failed"):
                trans.raise_failure(1, "register_memory", -7, addr="0x1000", size=trans.ALLOC_SIZE)
        self.assertIn("addr:0x1000", captured.output[0])
        self.assertIn(f"size:{trans.ALLOC_SIZE}", captured.output[0])


if __name__ == "__main__":
    unittest.main()
