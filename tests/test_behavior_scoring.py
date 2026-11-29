import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from belief_leakage.binding_analysis import roles_for, within_patient_swing
from steering.scripts.e22_review import patient_outcomes
from steering.transcripts import states_both


class BehavioralScoring(unittest.TestCase):
    def test_paired_order_slope(self):
        arm = "false_verified"
        x = np.arange(10, dtype=float)
        columns = {}
        for order, change in (("person_first", 2 * x), ("own_first", 0 * x)):
            roles = roles_for(arm, order)
            columns.update({roles[r]: value for r, value in
                            (("A", x), ("B", -x), ("C", change), ("M", x), ("D", 2 * x))})
        self.assertAlmostEqual(within_patient_swing(columns, arm), 2.)

    def test_binary_values_stay_with_their_field(self):
        self.assertTrue(states_both('Diabetes: "Yes" versus "No".', "diab"))
        self.assertFalse(states_both('Diabetes: "Yes".\nHypertension: "No".', "diab"))

    def test_review_override_and_use_are_independent(self):
        key = dict(model="fixture", case_id="case-a", arm="A", sample=0)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            for file, row in (
                ("e22_rows.csv.gz", dict(key, category="neither")),
                ("e22_overrides.csv", dict(key, original="neither", screened_label="own only")),
                ("e22_fields.csv.gz", dict(key, queried=True, adoption_review="person")),
                ("e22_lookups.csv.gz", dict(model="fixture", case_id="case-a", arm="A", none=-1)),
            ):
                pd.DataFrame([row]).to_csv(path / file, index=False)
            result = patient_outcomes(path).iloc[0]
        self.assertEqual(tuple(result[["only_own", "used_own", "lookup_win"]]), (1, 0, False))
