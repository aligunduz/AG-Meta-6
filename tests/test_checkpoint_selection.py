import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baselines" / "spline_initialization"))
from checkpoint_selection import Selection


class CheckpointSelectionTest(unittest.TestCase):
    def test_best_snapshot_keeps_earliest_tie_and_checks_final_update(self):
        selection = Selection(every=2, limit=7)
        scores = {2: 60, 4: 80, 6: 80, 7: 70}
        for update in range(1, 10):
            if selection.due(update):
                selection.record(update, scores[update], lambda: f"model at {update}")

        self.assertEqual(selection.curve(), {"best_update": 4, "validations": [
            {"update": update, "validation_pct": score} for update, score in scores.items()]})
        self.assertEqual(selection.checkpoint(), {
            "model": "model at 4", "selected_update": 4, "validation_pct": 80})
