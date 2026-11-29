from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from steering import calibration, lookup, routing_cutoff, run
from steering.resources import study_dir


class Routing(unittest.TestCase):
    def test_summary_counts_trials_and_both_winners(self):
        rows = []
        for i, (eligible, two_value, vocab) in enumerate([(True, True, False), (False, False, False), (True, True, True)]):
            base = dict(case_id=f"case{i}", arm="arm", block_order="first", field="x", query="own", eligible=eligible)
            if eligible:
                rows.extend(dict(base, cutoff=b, setting="joint", two_value_win=two_value, vocab_win=vocab)
                            for b in [1, 2])
            else:
                rows.append(base)
        results = routing_cutoff.summary(pd.DataFrame(rows))
        self.assertEqual(results[["total", "eligible", "two_value", "vocabulary"]].values.tolist(), [[3, 2, 2, 1]] * 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            routing_cutoff.summary(pd.DataFrame(rows + rows[:1]))

    def test_empty_cutoff_cohort(self):
        self.assertTrue(routing_cutoff.summary(pd.DataFrame()).empty)
        cfg = run.load_cfg(Path("."), preset="routing_cutoff_14b")
        with self.assertRaisesRegex(ValueError, "No held-out cutoff patients"):
            routing_cutoff.stage_cutoff(None, Path("."), cfg, pd.Series(["test"], index=["one"]))

    def test_cutoff_cli_selects_the_model_protocol(self):
        with tempfile.TemporaryDirectory() as tmp, patch("sys.argv", ["run", "routing_cutoff", "--model", "qwen3_14b", "--out", tmp]), \
                patch.object(run, "Engine"), patch.object(run, "run_stage") as execute:
            run.main()
            self.assertEqual(execute.call_args.args[3]["routing_cutoff"], run.presets()["routing_cutoff_14b"]["routing_cutoff"])
            self.assertEqual(execute.call_args.args[2], Path(tmp) / "qwen3_14b")

    def test_external_study_data(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"MODEL_BELIEFS_DATA": tmp}):
            self.assertEqual(study_dir("steering/headers"), Path(tmp) / "steering" / "headers")

    def test_reader_calibration_and_routing(self):
        rows = []
        for i in range(3):
            for j in range(3):
                for second in [False, True]:
                    x = 1 + i + j + int(second)
                    rows.append(dict(item=f"item{i}", header=f"heading{j}", person_first=second, feature=x, margin=2*x + 1))
        frame = pd.DataFrame(rows)
        with self.assertRaisesRegex(ValueError, "both orders"):
            calibration.fit("qwen3_8b", frame.iloc[1:])
        cal = calibration.fit("qwen3_8b", frame)
        np.testing.assert_allclose([cal["intercept"], cal["weights"]["feature"]], [1, 2])
        records = [("person", {"x": "left"}), ("own", {"x": "right"})]
        question = 'In the records above, what value is given for "field (x)"?'
        answer = lookup.lookup(records, question, {}, cal, reader_gaps={"feature": -3})
        self.assertAlmostEqual(answer["margin"], -5)
        self.assertEqual(answer["value"], "left")
        forecast = lookup.lookup(records, question, {}, cal, header="heading0", item="item0")
        self.assertAlmostEqual(forecast["margin"], cal["other_item_predictions"]["item0"]["heading0"][1])
        self.assertIsNone(lookup.program(records, question, {}, default=lambda r, f: None)["value"])
        with self.assertRaises(ValueError):
            lookup.read_margin(cal, {})

    def test_frozen_header_rule(self):
        self.assertEqual(lookup.frozen_place("belief", "named"), 0)
        self.assertEqual(lookup.frozen_place("auth", "auth"), 1)
        self.assertEqual(lookup.frozen_place("named", "named"), 0)
        self.assertEqual(lookup.frozen_place("auth", "labelled"), 0)
