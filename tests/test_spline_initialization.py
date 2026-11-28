import csv
import json
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parents[1] / "baselines" / "spline_initialization"
DEFAULTS = json.loads((BASE / "pilot.json").read_text())


class NotebookTests(unittest.TestCase):
    def test_embedded_files_are_byte_identical(self):
        notebook = json.loads((BASE / "AG_Meta_6_Spline_Pilot.ipynb").read_bytes())
        embedded = []
        for cell in notebook["cells"]:
            source = "".join(cell["source"])
            if source.startswith("%%writefile "):
                header, body = source.split("\n", 1)
                filename = Path(header.split(maxsplit=1)[1]).name
                self.assertEqual(body.encode("utf-8"), (BASE / filename).read_bytes(), filename)
                embedded.append(filename)
        self.assertCountEqual(embedded, ["pilot.json", "episodes.py", "learner.py", "run.py"])


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Use the same standalone modules that Colab's run.py imports.
        sys.path.insert(0, str(BASE))
        cls.addClassCleanup(sys.path.remove, str(BASE))
        import run
        cls.runner = run

    def test_spline_interpolation_and_extrapolation(self):
        knots = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
        fit = self.runner.Spline(knots, 2)
        np.testing.assert_allclose(fit.weights(knots), np.eye(4), atol=1e-10)
        w = fit.weights([[0.2, 0.6], [3., 2.]])
        np.testing.assert_allclose(w.sum(1), 1)
        self.assertLess(w[1].min(), 0)

    def test_affine_reproduction_and_rank(self):
        knots = np.array([[0., 0.], [1., 0.], [0., 2.]])
        fit = self.runner.Affine(knots, 2)
        np.testing.assert_allclose(fit.weights(knots), np.eye(3), atol=1e-10)
        np.testing.assert_allclose(fit.weights([[0.1, 0.3], [-2., 1.]]).sum(1), 1)
        points = np.vstack([knots, [2., 2.]])
        design = np.column_stack([np.ones(4), points])
        expected = np.array([[1, 0.1, 0.3]]) @ np.linalg.pinv(design)
        np.testing.assert_allclose(self.runner.Affine(points, 2).weights([0.1, 0.3]), expected)
        with self.assertRaisesRegex(ValueError, "rank"):
            self.runner.Affine([[0, 0], [1, 1], [2, 2]], 2)

    def test_fold_roles(self):
        tested = []
        for fold in range(5):
            roles = self.runner.fold_roles(DEFAULTS, fold)
            tested.extend(roles["test"])
            self.assertEqual(len(roles["source"]), 7)
            self.assertEqual(len(roles["validation"]), 1)
            self.assertEqual(len(roles["test"]), 2)
            self.assertEqual(len(set(roles["source"] + roles["validation"] + roles["test"])), 10)
        self.assertCountEqual(tested, DEFAULTS["domains"])

    def test_protocol_matches_only_training_settings(self):
        roles = self.runner.fold_roles(DEFAULTS, 0)
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            self.runner.check_protocol(out, DEFAULTS, 0, 93, roles)
            path = out / "protocol.json"
            original = path.read_bytes()
            updated = dict(DEFAULTS, spline_dimensions=[1], evaluation_episodes=3)
            self.runner.check_protocol(out, updated, 0, 93, roles)
            self.assertEqual(original, path.read_bytes())
            previous = json.loads(original)
            previous["config"].update(spline_dimension=2, evaluation_episodes=100)
            path.write_text(json.dumps(previous))
            self.runner.check_protocol(out, updated, 0, 93, roles)
            self.assertEqual(original, path.read_bytes())
            with self.assertRaisesRegex(ValueError, "training settings"):
                self.runner.check_protocol(out, dict(updated, anchor_updates=3), 0, 93, roles)

    def test_cpu_pilot_and_outer_test(self):
        cfg = dict(DEFAULTS, query=3, inner_steps=1, episodes_per_update=1, root_updates=2,
                   validate_every=1, validation_episodes=2, anchor_updates=1, knot_episodes=2,
                   evaluation_episodes=2, domains={d: [d] for d in DEFAULTS["domains"]})
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            rng = np.random.default_rng(42)
            for domain in cfg["domains"]:
                images = rng.integers(256, size=(240, 128, 128, 3), dtype=np.uint8)
                with (work / f"{domain}.pickle").open("wb") as handle:
                    pickle.dump({"data": images, "labels": np.repeat(np.arange(12), 20)},
                                handle, protocol=pickle.HIGHEST_PROTOCOL)
            config = work / "pilot.json"
            config.write_text(json.dumps(cfg))
            command = [sys.executable, str(BASE / "run.py"), "--data", str(work),
                       "--output", str(work), "--config", str(config)]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            subprocess.run(command, env=env, check=True)
            out = work / "spline_initialization" / "fold0_5shot_seed93"
            curve = json.loads((out / "root_curve.json").read_text())
            values = [v["validation_pct"] for v in curve["validations"]]
            self.assertEqual([v["step"] for v in curve["validations"]], [1, 2])
            self.assertEqual(curve["best_step"], values.index(max(values)) + 1)
            self.assertEqual(curve["best_at_last_validation"], values[-1] == max(values))
            subprocess.run(command + ["--stage", "test"], env=env, check=True)
            for stage in ("pilot", "test"):
                self.check_outputs(out, stage, cfg)
            pilot = json.loads((out / "pilot_summary.json").read_text())
            for key in ("best_step", "best_at_last_validation"):
                self.assertEqual(pilot[key], curve[key])
            checkpoints = {p: p.stat().st_mtime_ns for p in out.glob("*.pt")}
            self.assertEqual(len(checkpoints), 10)  # root, progress, matched root, seven anchors
            config.write_text(json.dumps(dict(cfg, evaluation_episodes=1, spline_dimensions=[2])))
            subprocess.run(command, env=env, check=True)
            self.assertEqual(checkpoints, {p: p.stat().st_mtime_ns for p in out.glob("*.pt")})
            self.check_outputs(out, "pilot", json.loads(config.read_text()))

    def check_outputs(self, out, stage, cfg):
        summary = json.loads((out / f"{stage}_summary.json").read_text())
        self.assertEqual(summary["evaluation"], {k: cfg[k] for k in self.runner.EVALUATION_KEYS})
        roles = self.runner.fold_roles(cfg, 0)
        expected = roles["test"] if stage == "test" else roles["source"] + roles["validation"]
        self.assertCountEqual(summary["domains"], expected)
        fits = {f"{method}_d{d}" for d in cfg["spline_dimensions"] for method in ("spline", "affine")}
        with (out / f"{stage}_episodes.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), len(expected) * cfg["evaluation_episodes"])
        for row in rows:
            domain = row["domain"]
            result = summary["domains"][domain]
            arms = {"root", "root_matched", "uniform", "nearest"} | fits
            if row["role"] == "source":
                arms.add("own")
            retained = json.loads(row["retained_domains"])
            self.assertCountEqual(retained, [d for d in roles["source"] if d != domain])
            self.assertIn(row["nearest_domain"], retained)
            self.assertEqual(set(result["accuracy_pct"]), arms)
            weights = json.loads(row["weights"])
            self.assertEqual(set(weights), fits)
            for arm in arms:
                for metric in ("acc", "loss"):
                    self.assertTrue(np.isfinite(float(row[f"{arm}_{metric}"])))
                for baseline in ("root", "root_matched"):
                    if arm != baseline:
                        self.assertEqual(len(result[f"{arm}_minus_{baseline}"]["ci95_pp"]), 2)
            for d in cfg["spline_dimensions"]:
                self.assertIn(f"spline_d{d}_minus_uniform", result)
                for method in ("spline", "affine"):
                    w = weights[f"{method}_d{d}"]
                    self.assertEqual(len(w), len(retained))
                    self.assertAlmostEqual(sum(w), 1.0)
                    diag = result["dimensions"][str(d)][method]
                    self.assertEqual(set(diag), {"condition", "mean_min_weight",
                                                 "mean_max_weight", "mean_l1_norm"})
                    self.assertTrue(all(np.isfinite(list(diag.values()))))


if __name__ == "__main__":
    unittest.main()
