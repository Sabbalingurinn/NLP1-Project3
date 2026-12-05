"""Offline check of the prompting pipeline with a tiny random Qwen model and synthetic data.

NOT results: the model is random. It exercises every framing, demo selection/order,
sampling with voting, the variants runner, the robustness mode and the summary.
  python -m unittest tests.test_prompting -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import prompting  # noqa: E402
from src.prompting_summary import collect, grouped  # noqa: E402

WORDS = ["[UNK]", "[PAD]", "[EOS]", "system", "user", "assistant", "Positive", "Negative", "A", "B",
         "Movie", "review:", "good", "bad", "great", "awful"]


def toy_model(path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    vocab = {w: i for i, w in enumerate(WORDS)}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]",
                                  chat_template="{% for m in messages %}{{ m['role'] }} {{ m['content'] }} [EOS] "
                                                "{% endfor %}{% if add_generation_prompt %}assistant {% endif %}")
    tok.save_pretrained(path)
    torch.manual_seed(0)
    Qwen2ForCausalLM(Qwen2Config(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                 num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                                 bos_token_id=None, eos_token_id=2, pad_token_id=1)).save_pretrained(path)


def fake_rows(n, start):
    texts = ["good great movie", "bad awful movie", "great good", "awful bad bad"]
    return [dict(id=start + i, text=texts[i % 4], label=int(i % 2 == 0)) for i in range(n)]


SPLITS = {"train": fake_rows(40, 0), "validation": fake_rows(12, 1000), "test": fake_rows(12, 2000)}
META = {s: {"count": len(r), "ids_sha256": "synthetic"} for s, r in SPLITS.items()}


def run_cli(*args):
    with mock.patch.object(prompting, "load_splits", return_value=(SPLITS, META)), \
            mock.patch.object(sys, "argv", ["prompting", *args]):
        prompting.main()


class Prompting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name)
        toy_model(cls.path / "tiny")
        cls.cfg = ["--config", str(ROOT / "configs/prompting/base.yaml"), "--device", "cpu"]
        cls.base = [f"model={cls.path / 'tiny'}", "eval_size=8", "demo_max_words=10"]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def metrics(self, folder):
        return json.loads((folder / "metrics.json").read_text())

    def test_logprob_is_always_valid_and_has_confidence(self):
        out = self.path / "lp"
        run_cli(*self.cfg, "--output", str(out), "--set", *self.base, "shots=4")
        m = self.metrics(out)
        self.assertEqual((m["examples"], m["invalid"]), (8, 0))
        self.assertEqual(len(m["demo_ids"]), 4)
        rows = [json.loads(l) for l in (out / "predictions.jsonl").read_text().splitlines()]
        self.assertTrue(all(0.5 <= r["confidence"] <= 1 and r["prediction"] in (0, 1) for r in rows))
        self.assertLessEqual(m["macro_f1_ci95"][0], m["macro_f1"])
        self.assertTrue(0 < m["content_free_p_positive"] < 1)
        self.assertIn("macro_f1", m["calibrated"])
        self.assertIn("prediction_calibrated", rows[0])

    def test_same_demos_different_order(self):
        tok = __import__("transformers").AutoTokenizer.from_pretrained(self.path / "tiny")
        cfg = prompting.config(ROOT / "configs/prompting/base.yaml") | {"shots": 4, "demo_max_words": 10}
        a = prompting.Demonstrations(SPLITS["train"], cfg | {"order_seed": 0}, tok)
        b = prompting.Demonstrations(SPLITS["train"], cfg | {"order_seed": 3}, tok)
        self.assertEqual(sorted(a.ids()), sorted(b.ids()))
        c = prompting.Demonstrations(SPLITS["train"], cfg | {"demo_order": "pos_last"}, tok)
        self.assertEqual([d["label"] for d in c.fixed], [0, 0, 1, 1])
        sim = prompting.Demonstrations(SPLITS["train"], cfg | {"demo_selection": "similar"}, tok)
        self.assertEqual(sorted(d["label"] for d in sim("good great")), [0, 0, 1, 1])

    def test_variants_generate_mcq_sampling_and_summary(self):
        variants = self.path / "v.yaml"
        variants.write_text(
            "variants:\n"
            "  - {name: gen, framing: generate}\n"
            "  - {name: mcq-PN, framing: mcq, mcq_order: PN, shots: 2}\n"
            "  - {name: T1-seed0, framing: generate, do_sample: true, seed: 0}\n"
            "  - {name: T1-seed1, framing: generate, do_sample: true, seed: 1}\n"
            "  - {name: vote, framing: generate, do_sample: true, samples: 3}\n"
            "  - {name: sim, shots: 2, demo_selection: similar}\n")
        out = self.path / "sweep"
        run_cli(*self.cfg, "--output", str(out), "--variants", str(variants), "--set", *self.base)
        gen = self.metrics(out / "gen")
        self.assertIn("lenient", gen)
        self.assertIn("raw", json.loads((out / "gen" / "predictions.jsonl").read_text().splitlines()[0]))
        vote = json.loads((out / "vote" / "predictions.jsonl").read_text().splitlines()[0])
        self.assertEqual(len(vote["raw"]), 3)
        run_cli(*self.cfg, "--output", str(out), "--variants", str(variants), "--set", *self.base)  # resumes: skips
        rows = collect(out)
        self.assertEqual(len(rows), 6)
        self.assertIn("T1", {g["setting"] for g in grouped(rows)})

    def test_batching_matches_one_at_a_time(self):
        for framing, extra in (("logprob", ["shots=2"]), ("generate", []), ("mcq", ["shots=2"])):
            a, b = self.path / f"single-{framing}", self.path / f"batch-{framing}"
            run_cli(*self.cfg, "--output", str(a), "--set", *self.base, f"framing={framing}", *extra)
            run_cli(*self.cfg, "--output", str(b), "--set", *self.base, f"framing={framing}", "batch_tokens=64", *extra)
            ra = [json.loads(l) for l in (a / "predictions.jsonl").read_text().splitlines()]
            rb = [json.loads(l) for l in (b / "predictions.jsonl").read_text().splitlines()]
            self.assertEqual([r["id"] for r in ra], [r["id"] for r in rb])  # original order kept
            self.assertEqual([r["prediction"] for r in ra], [r["prediction"] for r in rb])
            if framing == "logprob":
                for x, y in zip(ra, rb):
                    for u, v in zip(x["logprobs"], y["logprobs"]):
                        self.assertAlmostEqual(u, v, places=4)
            else:
                self.assertEqual([r["raw"] for r in ra], [r["raw"] for r in rb])

    def test_robustness_dir_and_test_split(self):
        data = self.path / "rob"
        data.mkdir()
        for name in ("original", "typos", "paraphrases"):
            (data / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in fake_rows(6, 5000)))
        out = self.path / "rob-out"
        run_cli(*self.cfg, "--output", str(out), "--robustness-dir", str(data), "--set", *self.base, "shots=2")
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["paired"]["typos"]["flips"], 0)  # identical inputs, deterministic scoring
        run_cli(*self.cfg, "--output", str(self.path / "test-split"), "--split", "test", "--set", *self.base)
        self.assertEqual(self.metrics(self.path / "test-split")["examples"], 12)


if __name__ == "__main__":
    unittest.main()
