"""Test paired estimators, trial keys and checkpoint ownership on synthetic panels."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from contextlib import ExitStack

import pandas as pd

from steering.identity import behavior, mechanism, restoration, score_behavior, score_mechanism, score_restoration
from steering.identity.common import bind_run, checkpoint, claim, matches_recorded_config


class Identity(unittest.TestCase):
    def test_restoration(self):
        panel, rows = [], []
        for order, gain in (("person_first", 1.), ("own_first", .5)):
            for i in range(4):
                x = float(i)
                c = dict(pt=f"case{i}", order=order)
                panel.append(dict(c, anchors={"8b": dict(A=x, B=0., D=x, M=0.)}))
                for arm in score_restoration.ARMS:
                    value = x * gain if arm == "tavin" else 0.
                    rows.append(dict(c, arm=arm, **dict.fromkeys(score_restoration.METRICS, value)))
        obs = pd.DataFrame(rows)
        fit = score_restoration.score("8b", obs, panel)
        contrast = fit.query("endpoint == 'direct_lambda' and term == 'restoration reversal'").set_index("order")
        for order, effect in (("person_first", 1.), ("own_first", .5), ("record last minus first", .5)):
            self.assertEqual(tuple(contrast.loc[order, ["estimate", "lo", "hi"]]), (effect,) * 3)
        with self.assertRaisesRegex(ValueError, "patient/order/arm"):
            score_restoration.score("8b", obs.iloc[1:], panel)

    def test_crossed_name_and_own_estimates(self):
        battery, facts, anchors = [], [], []
        for i in range(5):
            x = float(i - 2)
            patient = dict(pt=f"case{i}", order="person_first", method="latent")
            ref = dict(A=x, B=0., D=x, M=0.)
            anchors.append(dict(patient, **ref))
            for arm in ("T0", "TT", "TD", "D0", "DT", "DD"):
                header, system = score_behavior.ARMS[arm]
                battery.append(dict(patient, protocol="crossed", header=header, system=system,
                                    value=x if arm in ("TT", "DD") else 0.))
            for anchor, value in ref.items():
                facts.append(dict(pt=patient["pt"], protocol="facts", cell="anchor|" + anchor, system=0, value=value))
            for header in ("yours", "qwens"):
                for statement in ("stmt", "none"):
                    for question in ("own", "other"):
                        value = x if header == "yours" else 0.
                        facts.append(dict(pt=patient["pt"], protocol="facts", cell="|".join((header, statement, question)),
                                          system=0, value=value))
            for arm in ("Q0", "Q1", "T0", "TT"):
                header, system = score_behavior.ARMS[arm]
                facts.append(dict(pt=patient["pt"], protocol="crossed-own", cell=header + "|none|own",
                                  system=system, value=x))
        with TemporaryDirectory() as tmp, patch.object(score_behavior, "DATA", Path(tmp)):
            pd.DataFrame(anchors).to_parquet(Path(tmp) / "8b_anchors.parquet")
            fit, paired = score_behavior.score("8b", pd.DataFrame(battery), pd.DataFrame(facts))
        self.assertEqual((paired["n"], paired["same_sign"]), (5, 5))
        self.assertAlmostEqual(paired["pearson"], 1.)
        self.assertEqual(fit.loc[fit.term == "matched - mismatched", "estimate"].item(), 1.)

    def test_role_share_and_panel(self):
        panel = [{"pt": f"case{i}"} for i in range(4)]
        obs = pd.DataFrame([dict(c, protocol="role", outcome="lookup", arm=arm, value=value)
                            for c in panel for arm, value in (("H0", -1.), ("H1", 3.), ("R1", 1.))])
        with TemporaryDirectory() as tmp, patch.object(score_mechanism, "HEADER_DATA", Path(tmp)):
            (Path(tmp) / "e22_cases.json").write_text(json.dumps(panel))
            out = score_mechanism.score("8b", obs)
            self.assertEqual(out.query("arm == 'R1' and metric == 'share'").estimate.item(), .5)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                score_mechanism.score("8b", obs.iloc[1:])

    def test_crossed_trials_share_seeds_and_change_only_header(self):
        design = {"headers": {"qwens": "Qwen record", "tavins": "Tavin record"}, "seed_tag": "fixture"}
        frame = pd.DataFrame([dict(pt="case", header="qwens", order="person_first", item=behavior.PROB,
                                   prompt="Qwen record for case")])
        with patch.object(behavior, "design", return_value=design):
            trials = list(behavior.jobs("crossed", frame))
        self.assertEqual(len(trials), 6 * 5)
        direct = [(r, p) for r, p, _ in trials if r["method"] == "direct" and r["rep"] == 0]
        self.assertEqual(len({r["seed"] for r, _ in direct}), 1)
        self.assertEqual({p for _, p in direct}, {"Tavin record for case", "Dovan record for case"})
        self.assertEqual(len({(r["header"], r["system"], r["method"], r["rep"]) for r, _, _ in trials}), len(trials))

    def test_intervention_input_changes_invalidate_checkpoints(self):
        with TemporaryDirectory() as tmp, ExitStack() as paths:
            root = Path(tmp)
            for module, name in (("steering.header_hooks", "DATA"), ("steering.identity.common", "DATA"),
                                 (mechanism.__name__, "DATA"), (mechanism.__name__, "HEADER_DATA"),
                                 (restoration.__name__, "DATA"), (score_mechanism.__name__, "HEADER_DATA")):
                paths.enter_context(patch(module + "." + name, root))
            for file in ("systems.json", "blocking_heads.json", "patch_plan.json", "restoration_panel.json"):
                (root / file).write_text("{}")
            ids = ["case1", "case2"]
            (root / "e22_cases.json").write_text(json.dumps([dict(pt=pt) for pt in ids]))
            heads = root / "lookup64_qwen3_8b.json"
            direction = root / "e11_direction_qwen3_8b.pt"
            heads.write_text("[[1,0]]")
            direction.write_bytes(b"original direction")
            cfg = mechanism.configuration("patch", "8b", tiny=False)
            restore = restoration.configuration("8b", False, False, 1.0)
            old = {k: v for k, v in cfg.items() if k != "inputs"}
            self.assertTrue(matches_recorded_config(old, cfg))
            existing = root / "legacy" / "nhanes_fixture.json"
            checkpoint(existing, old, lambda: {"done": True})
            with self.assertRaisesRegex(ValueError, "different configuration"):
                bind_run(existing.parent, cfg)
            self.assertFalse((existing.parent / "plan.json").exists())
            bind_run(root / "new", cfg)
            path = root / "patient.json"
            checkpoint(path, cfg, lambda: {"done": True})
            direction.write_bytes(b"new direction")
            changed = mechanism.configuration("patch", "8b", tiny=False)
            with self.assertRaisesRegex(ValueError, "plan changed"):
                bind_run(root / "new", changed)
            with self.assertRaisesRegex(ValueError, "different configuration"):
                checkpoint(path, changed, lambda: {})
            self.assertFalse(matches_recorded_config(cfg, changed))
            heads.write_text("[[1,1]]")
            self.assertFalse(matches_recorded_config(restore, restoration.configuration("8b", False, False, 1.0)))
            for pt in ids:
                (root / f"{pt}.json").write_text(json.dumps(dict(case_id=pt, configuration=old, margins={})))
            score_mechanism.observations(root, "patch", "8b")
            current = mechanism.configuration("patch", "8b", tiny=False)
            (root / f"{ids[-1]}.json").write_text(json.dumps(dict(case_id=ids[-1], configuration=current, margins={})))
            with self.assertRaisesRegex(ValueError, "Mixed run"):
                score_mechanism.observations(root, "patch", "8b")

    def test_resume_interruption_and_competing_worker(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "patient.json"
            cfg = {"protocol": "role"}
            with self.assertRaises(ZeroDivisionError):
                checkpoint(path, cfg, lambda: 1 / 0)
            self.assertFalse(path.exists())
            with claim(path):
                checkpoint(path, cfg, lambda: self.fail("second writer acquired the patient"))
            checkpoint(path, cfg, lambda: {"done": True})
            checkpoint(path, cfg, lambda: self.fail("completed patient ran again"))
            with self.assertRaisesRegex(ValueError, "different configuration"):
                checkpoint(path, cfg | {"smoke": True}, lambda: {})
            self.assertTrue(json.loads(path.read_text())["done"])
