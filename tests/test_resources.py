"""Study input folders resolve one by one, so any data layout can be supplied."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from steering import resources
from steering.resources import resolve, study_dir

CLEAN = {k: "" for k in ("MODEL_BELIEFS_DATA", "MODEL_BELIEFS_LAYOUT", *map(resources.env_name, resources.STUDIES))}


class Resources(unittest.TestCase):
    def env(self, **values):
        return patch.dict("os.environ", CLEAN | values)

    def test_checkout_default(self):
        with self.env():
            self.assertEqual(resolve("circuit"), (resources.ROOT / "datasets" / "circuit", "checkout default"))

    def test_shared_root(self):
        with tempfile.TemporaryDirectory() as tmp, self.env(MODEL_BELIEFS_DATA=tmp):
            self.assertEqual(study_dir("steering/headers"), Path(tmp) / "steering" / "headers")

    def test_layout_file_in_root_and_per_folder_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "layout.yaml").write_text("steering/headers: hdr\ncircuit: /elsewhere/circuit\n")
            with self.env(MODEL_BELIEFS_DATA=tmp, MODEL_BELIEFS_DATA_CIRCUIT="/own/circuit"):
                self.assertEqual(study_dir("steering/headers"), root / "hdr")
                self.assertEqual(study_dir("circuit"), Path("/own/circuit"))
                self.assertEqual(study_dir("steering/identity"), root / "steering" / "identity")

    def test_explicit_layout_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mine.yaml"
            path.write_text("steering/replay: ../replay\n")
            with self.env(MODEL_BELIEFS_LAYOUT=str(path)):
                self.assertEqual(study_dir("steering/replay"), Path(tmp) / ".." / "replay")
                self.assertEqual(study_dir("circuit"), resources.ROOT / "datasets" / "circuit")
                with self.assertRaises(KeyError):
                    study_dir("headers")
            path.write_text("steering/header: typo\n")
            with self.env(MODEL_BELIEFS_LAYOUT=str(path)), self.assertRaisesRegex(ValueError, "unknown study folders"):
                study_dir("circuit")
            with self.env(MODEL_BELIEFS_LAYOUT=str(Path(tmp) / "absent.yaml")), self.assertRaises(FileNotFoundError):
                study_dir("circuit")


if __name__ == "__main__":
    unittest.main()
