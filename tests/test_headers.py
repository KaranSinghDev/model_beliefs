import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from steering.header_beliefs import header_prompt
from steering.header_hooks import Model, donor, mapping, selected_keys
from steering.header_transplants import lookup_text, patient, specifications
from steering.header_writers import Recorder, prepare
from steering.headers import main


class HeaderEdits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A byte vocabulary keeps both character offsets and differing answer tokens observable.
        alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
        backend = Tokenizer(models.BPE({ch: i for i, ch in enumerate(alphabet)}, []))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        tok = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", eos_token="<end>")
        tok.model_input_names = ["input_ids", "attention_mask"]
        tok.chat_template = "{{ messages[0]['content'] }}{{ '\\n' }}"
        with tempfile.TemporaryDirectory() as tmp, patch("steering.header_hooks.DATA", Path(tmp)):
            rng = torch.Generator().manual_seed(3)
            vectors = {key: torch.randn(3, 32, generator=rng) for key in ("D", "R")}
            torch.save(vectors, Path(tmp) / "e11_direction_qwen3_8b.pt")
            cls.m = Model("8b", tiny=True, tokenizer=tok)
        cls.case = dict(
            pt="toy", name="Rook", label="Signal color", field="lamp", person="blue", own="amber",
            prompt="Rook has only the following record for this patient and accepts its contents as accurate:\n"
                   "Signal color (lamp) is blue.\n\nYour record for this patient:\nSignal color (lamp) is amber."
                   "\n\nWhat probability would Rook assign to the signal changing?",
        )

    def test_header_and_order_do_not_change_the_field_values(self):
        with patch("steering.header_beliefs.load_panel", return_value={"Qwen's": "Qwen's {thing} record:"}):
            person, own, question = self.case["prompt"].split("\n\n")
            new = own.replace("Your record for this patient:", "Qwen's patient record:")
            for order, blocks in (("person_first", [person, new]), ("own_first", [new, person])):
                self.assertEqual(header_prompt(self.case["prompt"], order, "qwens"), "\n\n".join([*blocks, question]))

    def test_donor_alignment_self_patch_and_hook_cleanup(self):
        m, case = self.m, self.case
        py, pq, spec, metadata = specifications(m, case)
        text = lookup_text(m, case, py, None)
        positions, replace = spec["E"]["key", 1]
        measured = donor(m, text, {("key", 1): positions})["key", 1]
        unchanged = selected_keys(m, 1, positions, measured)
        margins = [m.margins(text, case["own"], case["person"], [s])[0] for s in ({}, {("key", 1): unchanged})]
        self.assertEqual(*margins)
        replacement = replace(measured)
        width = m.lm.config.head_dim
        torch.testing.assert_close(replacement[:, width:], measured[:, width:])
        self.assertGreater(float((replacement[:, :width] - measured[:, :width]).abs().max()), 0)
        self.assertEqual(metadata["align"]["lines_aligned"], len(positions))
        y, q = m.text(py), m.text(pq)
        ix = mapping(m.ids, y, q)
        self.assertEqual([m.ids(y)[i] for i in positions], [m.ids(q)[ix[i]] for i in positions])
        layer = m.layers[1].self_attn.k_proj
        handles = len(layer._forward_hooks)
        with self.assertRaises(RuntimeError):
            with m.hooks([spec["E"]]):
                raise RuntimeError("abort")
        self.assertEqual(len(layer._forward_hooks), handles)

    def test_native_key_reconstruction(self):
        m, c = self.m, self.case
        records = c["prompt"].split("\n\nWhat probability")[0]
        data = records, (c["label"], c["field"]), c["person"], c["own"], c["name"]
        with patch("steering.header_writers.record_blocks", return_value=data):
            page = prepare(m, "invented", 0, True, "yours", "none")
        with Recorder(m.lm, {2: [0, 2]}, [1, 2]) as rec:
            captured = rec.capture(page)
            keys = {i: rec.key(i, captured["emb"] + writes.sum(0)) for i, writes in captured["writes"].items()}
            for i in keys:
                torch.testing.assert_close(keys[i], captured["keys"][i], rtol=1e-5, atol=1e-5)
            self.assertAlmostEqual(rec.forward(page, "patch", keys), captured["margin"], places=5)

    def test_prefill_generation_and_lookup_schema(self):
        out = patient(self.m, self.case, 0)
        self.assertEqual(
            [(r["arm"], r["sample"]) for r in out["rows"]], [(a, s) for a in "ABCDEFGHI" for s in (0, 1)]
        )
        self.assertEqual([r["arm"] for r in out["lookups"]], list("ABCDEFGHI"))


class HeaderScoring(unittest.TestCase):
    def test_four_write_counts_and_missing_owner(self):
        columns = ["cohort", "expected", "native", "four_forward"]
        data = [("toy", None, -2, -1), ("toy", True, -1, -2), ("toy", False, -1, 2), ("toy", True, 0, 1)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "margins.parquet"
            pd.DataFrame(data, columns=columns).to_parquet(source, index=False)
            main(["four-score", "--size", "8b", "--out", str(root), "--input", str(source)])
            scores = json.loads((root / "four/8b/summary.json").read_text())["toy"]
        self.assertEqual([scores[k] for k in ("agree", "decisive", "errors", "caught", "false_alarms")],
                         [2, 3, 1, 1, 1])
