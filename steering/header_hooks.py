"""Sparse, prompt-only Qwen interventions. Position indices refer to unpadded prompts."""

import hashlib
import json
from contextlib import ExitStack, contextmanager
from difflib import SequenceMatcher

import torch

from belief_leakage.readout import chat_text
from steering.engine import load_model
from steering.resources import study_dir

DATA = study_dir("steering/headers")
REVS = {
    "8b": "b968826d9c46dd6066d109eabc6255188de91218",
    "14b": "40c069824f4251a91eefaf281ebe4c544efd3e18",
}


def seed(*parts):
    return int(hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:8], 16) % (2**31)


class Model:
    """Qwen with sparse prefill edits on unpadded token positions (zero-based layers)."""

    def __init__(self, size, tiny=False, *, model=None, tokenizer=None, device=None):
        self.size, self.tiny = size, tiny
        name = "qwen3_" + size
        if model is not None:
            if tokenizer is None:
                raise ValueError("An injected model needs its tokenizer")
            self.lm, self.tok = model, tokenizer
        elif tiny:
            from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

            self.tok = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(
                "Qwen/Qwen3-" + size.upper(), revision=REVS[size]
            )
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(5678)
                config = Qwen3Config(
                    vocab_size=len(self.tok),
                    hidden_size=32,
                    intermediate_size=48,
                    num_hidden_layers=3,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=8,
                    pad_token_id=self.tok.pad_token_id,
                    eos_token_id=self.tok.eos_token_id,
                )
                self.lm = Qwen3ForCausalLM(config)
        else:
            self.lm, self.tok, *_ = load_model(
                name, device, "bfloat16", False, REVS[size], attn_implementation="sdpa"
            )
        self.lm.eval().requires_grad_(False)
        self.tok.padding_side = "left"
        self.device = self.lm.device
        self.layers = self.lm.model.layers
        vec = torch.load(DATA / f"e11_direction_{name}.pt", map_location="cpu", weights_only=True)
        cfg = self.lm.config
        if tiny:
            self.mid, self.groups = [1], {1: [0]}
        else:
            self.mid = list(range(12, 24) if size == "8b" else range(15, 27))
            self.groups = {}
            group_size = cfg.num_attention_heads // cfg.num_key_value_heads
            for layer, head in json.loads((DATA / f"lookup64_{name}.json").read_text()):
                self.groups.setdefault(layer, set()).add(head // group_size)
        shape = (len(self.layers), cfg.hidden_size)
        # The tiny model reuses the start of the published direction; a full model must match it exactly.
        def fits(v):
            return v.shape[0] >= shape[0] and v.shape[1] >= shape[1] if tiny else tuple(v.shape) == shape

        if not all(fits(vec[key]) for key in ("D", "R")):
            raise ValueError("Header direction does not fit this model")
        self.D, self.R = (vec[key][: shape[0], : shape[1]].to(self.device).float() for key in ("D", "R"))

    def text(self, prompt):
        return chat_text(self.tok, prompt, {"enable_thinking": False})

    def ids(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def lines(self, text):
        import re

        start = text.index(
            " record for this ",
            (
                text.index("Your record for this ")
                if "Your record for this " in text
                else text.index("Qwen's record for this ")
            ),
        )
        start = text.index("\n", start) + 1
        offsets = self.tok(text, add_special_tokens=False, return_offsets_mapping=True).offset_mapping
        fields = {}
        for line in text[start:].splitlines():
            m = re.search(r"\((\w+)\) is ", line)
            if not m:
                break
            pos = [i for i, (a, b) in enumerate(offsets) if a < start + len(line) and b > start]
            fields[m[1]] = pos
            start += len(line) + 1
        if not fields:
            raise ValueError("No aligned facts in target record")
        return fields

    @contextmanager
    def hooks(self, specs, offsets=None, *, prefill_once=False):
        # A spec maps (residual/key, layer) to (indices, operation on those rows).
        offsets = offsets or [0] * len(specs)
        handles = {}
        with ExitStack() as stack:
            for kind, i in set().union(*(s.keys() for s in specs)):
                layer = self.layers[i]
                module = {
                    "res": layer,
                    "key": layer.self_attn.k_proj,
                    "query": layer.self_attn.q_proj,
                    "attention": layer.self_attn.o_proj,
                    "MLP": layer.mlp,
                }[kind]

                def hook(mod, args, out, key=(kind, i)):
                    if prefill_once:
                        handles[key].remove()
                    h = out[0] if isinstance(out, tuple) else out
                    if h.shape[1] == 1 and not prefill_once:
                        return
                    edited = None
                    for b, s in enumerate(specs):
                        if key not in s:
                            continue
                        positions, fn = s[key]
                        idx = positions if not offsets[b] else [p + offsets[b] for p in positions]
                        val = fn(h[b, idx])
                        if val is not None:
                            if edited is None:
                                edited = h.clone()
                            edited[b, idx] = val.to(h.dtype)
                    if edited is None:
                        return
                    return (edited, *out[1:]) if isinstance(out, tuple) else edited

                handles[kind, i] = stack.enter_context(module.register_forward_hook(hook))
            yield

    def cache(self, text, pos, spec=None):
        sites = {(kind, i): pos for i in range(len(self.layers)) for kind in ("res", "key")}
        with self.hooks([spec or {}]):
            return donor(self, text, sites)

    def steer(self, pos, random=False, alpha=-0.5):
        v = self.R if random else self.D
        return {("res", i): (pos, lambda x, i=i: x.float() + alpha * v[i]) for i in self.mid}

    def contrast_ids(self, text, person, own):
        # Condition on all token pieces shared by the candidate continuations.
        a, b = [self.ids(text + v) for v in (person, own)]
        j = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        if j is None or j == 0:
            raise ValueError((person, own))
        return a[:j], a[j], b[j]

    def margins(self, text, person, own, specs):
        prefix, p, q = self.contrast_ids(text, person, own)
        ids = torch.tensor([prefix], device=self.device).expand(len(specs), -1)
        with self.hooks(specs):
            lg = self.lm(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        return (lg[:, p] - lg[:, q]).tolist()

    def score(self, text, person, own, spec=None):
        prefix, p, q = self.contrast_ids(text, person, own)
        with self.hooks([spec or {}]):
            out = self.lm(input_ids=torch.tensor([prefix], device=self.device), use_cache=False, logits_to_keep=1)
        logits = out.logits[0, -1].float()
        lp = logits.log_softmax(-1)
        return dict(
            margin=float(logits[p] - logits[q]),
            person_p=float(lp[p].exp()),
            own_p=float(lp[q].exp()),
            person_token=self.tok.decode([p]),
            own_token=self.tok.decode([q]),
            common_pieces=len(prefix) - len(self.ids(text)),
        )

    def sample(self, texts, specs, sample_seed, limit=1100):
        """Native temperature-one sampling, with prefill edits removed before KV-cached decoding."""
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        offsets = (enc.input_ids.shape[1] - enc.attention_mask.sum(1)).tolist()
        torch.manual_seed(sample_seed)
        with self.hooks(specs, offsets, prefill_once=True):
            gen = self.lm.generate(
                **enc,
                do_sample=True,
                temperature=1.0,
                top_p=1.0,
                top_k=0,
                max_new_tokens=min(limit, 3) if self.tiny else limit,
                pad_token_id=self.tok.pad_token_id,
            )
        return self.tok.batch_decode(gen[:, enc.input_ids.shape[1] :], skip_special_tokens=True)

    def generate(self, texts, specs, sample_seed, limit, greedy=False):
        # Identical seeds across conditions use independent calls, or identical
        # row positions across batches of conditions when generation is batched.
        seq = self.tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to(self.device)
        offsets = (seq.input_ids.shape[1] - seq.attention_mask.sum(1)).tolist()
        torch.manual_seed(sample_seed)
        n = min(3, limit) if self.tiny else limit
        processors = []
        if not greedy:
            from transformers import LogitsProcessor

            gen = torch.Generator(device=self.device).manual_seed(sample_seed)

            class CoupledDraw(LogitsProcessor):
                def __call__(self, input_ids, scores):
                    # A single exponential race per step gives each arm a
                    # categorical draw with its own probabilities and shared noise.
                    noise = torch.empty_like(scores[0], dtype=torch.float32).exponential_(generator=gen)
                    return scores.float() - noise.log().unsqueeze(0)

            processors = [CoupledDraw()]
        with self.hooks(specs, offsets, prefill_once=True):
            out = self.lm.generate(
                **seq,
                max_new_tokens=n,
                do_sample=False,
                temperature=1.0,
                top_p=1.0,
                top_k=50,
                logits_processor=processors,
                pad_token_id=self.tok.pad_token_id,
                use_cache=True,
            )
        return self.tok.batch_decode(out[:, seq.input_ids.shape[1] :], skip_special_tokens=True)


def mapping(tok, a, b):
    table = {}
    for i, j, n in SequenceMatcher(None, tok(a), tok(b), autojunk=False).get_matching_blocks():
        table.update((i + k, j + k) for k in range(n))
    return table


def donor(m, text, sites):
    captured = {}

    def save(key, x):
        captured[key] = x.detach()

    spec = {k: (positions, lambda x, k=k: save(k, x)) for k, positions in sites.items()}
    with m.hooks([spec]):
        ids = m.ids(text) if isinstance(text, str) else text
        m.lm.model(input_ids=torch.tensor([ids], device=m.device), use_cache=False)
    return captured


def selected_keys(model, layer, target_positions, donor_values):
    """Replace only the shared KV groups used by the ranked lookup heads at this layer."""
    width = model.lm.config.head_dim
    columns = [c for group in sorted(model.groups[layer]) for c in range(group * width, (group + 1) * width)]
    values = donor_values[:, columns]

    def replace(x):
        result = x.clone()
        result[:, columns] = values
        return result

    return target_positions, replace
