"""Zero- and few-shot prompting of the frozen base model (no adapter).

Three ways to turn classification into a prompt (config key `framing`):
  generate  the model writes a label; scored with the same strict parser as the
            fine-tuning evaluation, so unparseable outputs count as wrong.
  mcq       a multiple-choice question; the model writes a letter (A/B).
  logprob   nothing is generated; we compare the probability the model assigns to
            each label as its answer and take the most probable one. Always valid,
            deterministic, and gives a confidence score.

Demonstrations always come from the TRAIN split. Validation is used for every
ablation; run the held-out test split only for the final, frozen configuration.

Examples
  python -m src.prompting --config configs/prompting/base.yaml --output results/prompting/smoke --set eval_size=20
  python -m src.prompting --config configs/prompting/base.yaml --variants configs/prompting/exp1_instruction.yaml \
      --output results/prompting/exp1
  python -m src.prompting --config configs/prompting/base.yaml --set shots=4 --robustness-dir robustness/imdb-pilot \
      --output results/prompting/robustness-4shot
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from .dataset import external_rows, load_splits, subset
from .evaluate import metrics
from .inference import LABELS, SYSTEM, parse
from .model import hardware
from .utils import config, dump, resource_info, synchronize

INSTRUCTIONS = {
    # Identical to the fine-tuning prompt, so zero-shot vs. LoRA isolates the effect of training.
    "baseline": SYSTEM,
    "minimal": "Is this movie review Positive or Negative?",
    "detailed": ("You are an expert in sentiment analysis. Read the movie review and decide whether the "
                 "reviewer's overall opinion of the film is Positive or Negative. Judge the final verdict of "
                 "the review as a whole: reviews can mention both good and bad points, use sarcasm, or "
                 "describe the plot at length. Reply with exactly one label: Positive or Negative."),
    "role": ("You are a film critic's assistant. Decide whether this review recommends the movie (Positive) "
             "or not (Negative). Reply with exactly one label."),
}
# Zhao et al. (2021), "Calibrate Before Use": inputs with no content reveal the label prior of a prompt.
CONTENT_FREE = ("N/A", "", "[MASK]")
MCQ_SYSTEM = "Answer the multiple-choice question about the sentiment of a movie review with a single letter."
LETTERS = ("A", "B")


# ---------------------------------------------------------------- prompt construction
def clean(tokenizer, text):
    for token in tokenizer.all_special_tokens:
        if token:
            text = text.replace(token, " ")
    return text


def truncate(tokenizer, text, max_tokens):
    """Keep a prefix of at most `max_tokens` tokens (same policy as fine-tuning: keep the start)."""
    ids = tokenizer(text, add_special_tokens=False).input_ids
    if len(ids) <= max_tokens:
        return text, False
    return tokenizer.decode(ids[:max_tokens]), True


def mcq_options(cfg):
    """Display order of the options; `NP` = A. Negative, B. Positive. Returns class -> letter."""
    order = {"NP": (0, 1), "PN": (1, 0)}[cfg["mcq_order"]]
    return [(LETTERS[pos], LABELS[cls]) for pos, cls in enumerate(order)], \
        {cls: LETTERS[pos] for pos, cls in enumerate(order)}


def answers(cfg):
    """The string the assistant should produce for class 0 and class 1."""
    if cfg["framing"] == "mcq":
        letter = mcq_options(cfg)[1]
        return [letter[0], letter[1]]
    return list(LABELS)


def system_prompt(cfg):
    return MCQ_SYSTEM if cfg["framing"] == "mcq" else INSTRUCTIONS[cfg["instruction"]]


def user_turn(review, cfg):
    text = "Movie review:\n" + review
    if cfg["framing"] == "mcq":
        options = "\n".join(f"{letter}. {name}" for letter, name in mcq_options(cfg)[0])
        text += f"\n\nWhat is the sentiment of this review?\n{options}\nAnswer with the letter only."
    return text


def build_messages(review, demos, cfg):
    targets = answers(cfg)
    messages = [{"role": "system", "content": system_prompt(cfg)}]
    for demo in demos:
        messages += [{"role": "user", "content": user_turn(demo["text"], cfg)},
                     {"role": "assistant", "content": targets[demo["label"]]}]
    messages.append({"role": "user", "content": user_turn(review, cfg)})
    return messages


# ---------------------------------------------------------------- demonstrations
class Demonstrations:
    """Chooses and orders the few-shot examples.

    demo_selection: random   (k reviews from the pool, labels not balanced)
                    balanced (k/2 per class; odd k adds one of a random class)
                    similar  (per query: the k/2 most TF-IDF-similar reviews of each class)
    demo_order:     random (shuffled with order_seed) | pos_last | neg_last | alternate
    demo_seed picks WHICH examples; order_seed only changes their ORDER.
    """

    def __init__(self, train, cfg, tokenizer):
        self.cfg, self.k = cfg, cfg["shots"]
        self.fixed = []
        if not self.k:
            return
        pool = [r for r in train if len(r["text"].split()) <= cfg["demo_max_words"]]
        self.pool = [dict(r, text=truncate(tokenizer, clean(tokenizer, r["text"]), cfg["review_tokens"])[0])
                     for r in pool]
        self.by_class = [[r for r in self.pool if r["label"] == c] for c in (0, 1)]
        rng = random.Random(cfg["demo_seed"])
        selection = cfg["demo_selection"]
        if selection == "random":
            self.fixed = rng.sample(self.pool, self.k)
        elif selection == "balanced":
            counts = [self.k // 2, self.k // 2]
            if self.k % 2:
                counts[rng.randrange(2)] += 1
            self.fixed = [r for c in (0, 1) for r in rng.sample(self.by_class[c], counts[c])]
        elif selection == "similar":
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.fixed = None
            self.vectorizer = TfidfVectorizer(sublinear_tf=True, min_df=2, stop_words="english")
            self.matrix = self.vectorizer.fit_transform([r["text"] for r in self.pool])
            self.class_index = [np.array([i for i, r in enumerate(self.pool) if r["label"] == c]) for c in (0, 1)]
        else:
            raise ValueError(f"Unknown demo_selection {selection}")
        if self.fixed is not None:
            self.fixed = self.order(self.fixed)

    def order(self, demos):
        how = self.cfg["demo_order"]
        demos = list(demos)
        if how == "random":
            random.Random(self.cfg["order_seed"]).shuffle(demos)
            return demos
        neg, pos = [d for d in demos if d["label"] == 0], [d for d in demos if d["label"] == 1]
        if how == "pos_last":
            return neg + pos
        if how == "neg_last":
            return pos + neg
        if how == "alternate":
            first, second = (neg, pos) if self.cfg["order_seed"] % 2 == 0 else (pos, neg)
            out = []
            for i in range(max(len(first), len(second))):
                out += first[i:i + 1] + second[i:i + 1]
            return out
        raise ValueError(f"Unknown demo_order {how}")

    def __call__(self, review):
        if self.fixed is not None:
            return self.fixed
        sims = (self.matrix @ self.vectorizer.transform([review]).T).toarray().ravel()
        counts = [self.k // 2, self.k - self.k // 2]
        chosen = []
        for c in (0, 1):
            idx = self.class_index[c]
            chosen += [self.pool[i] for i in idx[np.argsort(-sims[idx])[:counts[c]]]]
        return self.order(chosen)

    def ids(self):
        return None if not self.k or self.fixed is None else [d["id"] for d in self.fixed]


# ---------------------------------------------------------------- scoring
def answer_tokens(tokenizer, messages, prompt_ids, targets):
    """Token ids of each answer exactly as the chat template would place them after the prompt."""
    out = []
    for target in targets:
        full = tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": target}], tokenize=True)
        if full[:len(prompt_ids)] != prompt_ids:
            raise ValueError("Chat-template prefix mismatch; cannot score labels safely")
        ids = full[len(prompt_ids):]
        if tokenizer.eos_token_id in ids:
            ids = ids[:ids.index(tokenizer.eos_token_id)]
        if not ids:
            raise ValueError("Empty answer tokens")
        out.append(ids)
    return out


@torch.inference_mode()
def label_logprobs(model, prompt_ids, answer_ids, device):
    """log P(answer | prompt) for each answer (sum over its tokens)."""
    if all(len(a) == 1 for a in answer_ids):
        x = torch.tensor([prompt_ids], device=device)
        logits = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, logits_to_keep=1).logits
        logp = logits[0, -1].float().log_softmax(-1)
        return [float(logp[a[0]]) for a in answer_ids]
    seqs = [prompt_ids + a for a in answer_ids]
    width = max(map(len, seqs))
    x = torch.zeros((len(seqs), width), dtype=torch.long, device=device)
    mask = torch.zeros_like(x)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s, device=device)
        mask[i, :len(s)] = 1
    logits = model(input_ids=x, attention_mask=mask, use_cache=False).logits.float().log_softmax(-1)
    p = len(prompt_ids)
    return [float(sum(logits[i, p - 1 + j, t] for j, t in enumerate(a))) for i, a in enumerate(answer_ids)]


def left_pad(prompts, pad_id, device):
    width = max(map(len, prompts))
    x = torch.full((len(prompts), width), pad_id, dtype=torch.long)
    mask = torch.zeros_like(x)
    for i, p in enumerate(prompts):
        x[i, width - len(p):] = torch.tensor(p)
        mask[i, width - len(p):] = 1
    return x.to(device), mask.to(device)


@torch.inference_mode()
def batch_label_logprobs(model, prompts, first_ids, pad_id, device):
    """Batched version of label_logprobs for single-token answers (left padding, explicit positions)."""
    x, mask = left_pad(prompts, pad_id, device)
    positions = (mask.cumsum(-1) - 1).clamp(min=0)
    logits = model(input_ids=x, attention_mask=mask, position_ids=positions, use_cache=False,
                   logits_to_keep=1).logits[:, -1].float().log_softmax(-1)
    return [[float(logits[i, a]) for a in first_ids] for i in range(len(prompts))]


def generation_kwargs(tokenizer, cfg):
    kwargs = dict(max_new_tokens=cfg["max_new_tokens"], do_sample=cfg["do_sample"],
                  repetition_penalty=cfg["repetition_penalty"], pad_token_id=tokenizer.pad_token_id,
                  num_return_sequences=cfg["samples"])
    if cfg["do_sample"]:
        kwargs.update(temperature=cfg["temperature"], top_p=cfg["top_p"], top_k=cfg["top_k"])
    else:
        kwargs.update(temperature=None, top_p=None, top_k=None)
    return kwargs


@torch.inference_mode()
def batch_generate(model, tokenizer, prompts, device, cfg):
    x, mask = left_pad(prompts, tokenizer.pad_token_id, device)
    out = model.generate(input_ids=x, attention_mask=mask, **generation_kwargs(tokenizer, cfg))
    n = cfg["samples"]
    return [[tokenizer.decode(out[i * n + j, x.shape[1]:], skip_special_tokens=True) for j in range(n)]
            for i in range(len(prompts))]


def parse_mcq(text, letter_to_class):
    key = text.strip().rstrip(".):").strip().upper()
    return letter_to_class.get(key)


def lenient(text, cfg):
    """First label word (or option letter) anywhere in the output; for analysis only."""
    low = text.casefold()
    if cfg["framing"] == "mcq":
        letter_to_class = {v: k for k, v in mcq_options(cfg)[1].items()}
        for ch in text.strip().upper():
            if ch in letter_to_class:
                return letter_to_class[ch]
            if ch.isalpha():
                break
    hits = [(low.find(name.casefold()), cls) for cls, name in enumerate(LABELS) if name.casefold() in low]
    return min(hits)[1] if hits else None


@torch.inference_mode()
def generate(model, tokenizer, prompt_ids, device, cfg):
    x = torch.tensor([prompt_ids], device=device)
    out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), **generation_kwargs(tokenizer, cfg))
    return [tokenizer.decode(o[x.shape[1]:], skip_special_tokens=True) for o in out]


def softmax(scores):
    p = np.exp(np.array(scores) - max(scores))
    return p / p.sum()


def content_free_prior(model, tokenizer, demos, cfg, device):
    """Average label probabilities when the review is replaced by content-free text."""
    probs = []
    for text in CONTENT_FREE:
        messages = build_messages(text, demos, cfg)
        prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        probs.append(softmax(label_logprobs(model, prompt, answer_tokens(tokenizer, messages, prompt, answers(cfg)),
                                            device)))
    return np.mean(probs, axis=0)


# ---------------------------------------------------------------- metrics extras
def macro_f1(y, p):
    scores = []
    for c in (0, 1):
        tp = np.sum((p == c) & (y == c))
        denom = 2 * tp + np.sum((p == c) & (y != c)) + np.sum((p != c) & (y == c))
        scores.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(scores))


def bootstrap(rows, n=1000, seed=0):
    """95% percentile intervals over resampled examples (uncertainty from the finite eval set)."""
    y = np.array([r["label"] for r in rows])
    p = np.array([-1 if r["prediction"] is None else r["prediction"] for r in rows])
    rng = np.random.default_rng(seed)
    acc, f1 = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        acc.append(float(np.mean(y[i] == p[i])))
        f1.append(macro_f1(y[i], p[i]))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"accuracy_ci95": q(acc), "macro_f1_ci95": q(f1), "bootstrap_resamples": n}


def calibration(rows, bins=10):
    """Expected calibration error of the confidence score (logprob / voting only)."""
    rows = [r for r in rows if r.get("confidence") is not None]
    if not rows:
        return {}
    conf = np.array([r["confidence"] for r in rows])
    correct = np.array([r["prediction"] == r["label"] for r in rows], dtype=float)
    edges = np.linspace(0.5, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & ((conf < hi) | (hi == 1.0))
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return {"ece": float(ece), "mean_confidence": float(conf.mean())}


# ---------------------------------------------------------------- running
def load_model(cfg, device, dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    local = Path(cfg["model"]).is_dir()
    kwargs = {} if local or not cfg.get("revision") else {"revision": cfg["revision"]}
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=dtype, **kwargs).to(device).eval()
    revision = model.config._commit_hash or cfg.get("revision")
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], **kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer, revision


def run(cfg, rows, train, model, tokenizer, device, output):
    if cfg["framing"] not in ("generate", "mcq", "logprob"):
        raise ValueError("framing must be generate, mcq or logprob")
    if cfg["samples"] > 1 and not cfg["do_sample"]:
        raise ValueError("samples > 1 needs do_sample: true")
    torch.manual_seed(cfg["seed"])
    demos = Demonstrations(train, cfg, tokenizer)
    targets = answers(cfg)
    letter_to_class = {v: k for k, v in mcq_options(cfg)[1].items()}
    output.mkdir(parents=True, exist_ok=True)
    # Contextual calibration needs one prompt prior; per-query demos (similar) would need one per review.
    prior = None
    if cfg["framing"] == "logprob" and cfg["contextual_calibration"] and demos.fixed is not None:
        prior = content_free_prior(model, tokenizer, demos.fixed, cfg, device)
    predictions, prompt_tokens, truncated = [], 0, 0
    synchronize(device)
    start = time.perf_counter()
    def finish(pred, scores=None, raws=None):
        if scores is not None:
            probs = softmax(scores)
            best = int(np.argmax(scores))
            pred.update(prediction=best, confidence=float(probs[best]), p_positive=float(probs[1]),
                        label_mass=float(np.exp(scores).sum()), logprobs=scores)
            if prior is not None:
                q = probs / prior
                q /= q.sum()
                pred.update(prediction_calibrated=int(np.argmax(q)), confidence_calibrated=float(q.max()),
                            p_positive_calibrated=float(q[1]))
            return pred
        strict = [parse_mcq(r, letter_to_class) if cfg["framing"] == "mcq" else parse(r) for r in raws]
        loose = [lenient(r, cfg) for r in raws]
        if cfg["samples"] == 1:
            pred.update(prediction=strict[0], lenient=loose[0], raw=raws[0])
        else:  # self-consistency: majority vote over the samples' valid answers
            votes = [s for s in strict if s is not None]
            top = max((0, 1), key=votes.count) if votes else None
            tie = votes and votes.count(0) == votes.count(1)
            pred.update(prediction=None if tie else top, raw=raws, votes=[votes.count(0), votes.count(1)],
                        confidence=None if not votes or tie else votes.count(top) / len(raws), lenient=loose[0])
        return pred

    def prepare(row):
        review, cut = truncate(tokenizer, clean(tokenizer, row["text"]), cfg["review_tokens"])
        messages = build_messages(review, demos(review), cfg)
        prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        return dict(id=row["id"], label=row["label"], truncated=cut, prompt_tokens=len(prompt)), messages, prompt

    budget = cfg.get("batch_tokens") or 0
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as out:
        if not budget:  # one review at a time
            for n, row in enumerate(rows, 1):
                pred, messages, prompt = prepare(row)
                if cfg["framing"] == "logprob":
                    pred = finish(pred, scores=label_logprobs(model, prompt,
                                  answer_tokens(tokenizer, messages, prompt, targets), device))
                else:
                    pred = finish(pred, raws=generate(model, tokenizer, prompt, device, cfg))
                out.write(json.dumps(pred, ensure_ascii=False) + "\n")
                predictions.append(pred)
                if n % 50 == 0 or n == len(rows):
                    print(f"  {n}/{len(rows)}  {time.perf_counter() - start:.0f}s", flush=True)
        else:  # batches of similar length, at most `batch_tokens` padded tokens each
            prepared = [prepare(row) for row in rows]
            answer_ids = [answer_tokens(tokenizer, m, p, targets) for _, m, p in prepared] \
                if cfg["framing"] == "logprob" else None
            single = answer_ids is not None and all(len(a) == 1 for ids in answer_ids for a in ids) \
                and len({tuple(a[0] for a in ids) for ids in answer_ids}) == 1
            order = sorted(range(len(rows)), key=lambda i: len(prepared[i][2]))
            groups, current = [], []
            for i in order:
                if current and (len(current) + 1) * len(prepared[i][2]) > budget:
                    groups.append(current)
                    current = []
                current.append(i)
            groups.append(current)
            results, done, shown = [None] * len(rows), 0, 0
            for group in groups:
                prompts = [prepared[i][2] for i in group]
                if cfg["framing"] == "logprob" and single:
                    first = [a[0] for a in answer_ids[group[0]]]
                    for i, scores in zip(group, batch_label_logprobs(model, prompts, first, tokenizer.pad_token_id,
                                                                     device)):
                        results[i] = finish(prepared[i][0], scores=scores)
                elif cfg["framing"] == "logprob":
                    for i in group:
                        results[i] = finish(prepared[i][0], scores=label_logprobs(model, prepared[i][2],
                                                                                  answer_ids[i], device))
                else:
                    for i, raws in zip(group, batch_generate(model, tokenizer, prompts, device, cfg)):
                        results[i] = finish(prepared[i][0], raws=raws)
                done += len(group)
                if done - shown >= 50 or done == len(rows):
                    shown = done
                    print(f"  {done}/{len(rows)}  {time.perf_counter() - start:.0f}s", flush=True)
            for pred in results:
                out.write(json.dumps(pred, ensure_ascii=False) + "\n")
                predictions.append(pred)
    prompt_tokens = sum(p["prompt_tokens"] for p in predictions)
    truncated = sum(p["truncated"] for p in predictions)
    synchronize(device)
    seconds = time.perf_counter() - start
    result = metrics(predictions) | bootstrap(predictions) | calibration(predictions)
    if prior is not None:
        cal = [dict(r, prediction=r["prediction_calibrated"], confidence=r["confidence_calibrated"]) for r in predictions]
        result["calibrated"] = {k: v for k, v in metrics(cal).items() if k != "invalid"} | bootstrap(cal) | calibration(cal)
        result["content_free_p_positive"] = float(prior[1])
    if cfg["framing"] != "logprob" and cfg["samples"] == 1:
        loose_rows = [dict(r, prediction=r["lenient"]) for r in predictions]
        result["lenient"] = {k: v for k, v in metrics(loose_rows).items() if k in ("accuracy", "macro_f1", "invalid")}
    result.update(examples=len(rows), inference_seconds=seconds, seconds_per_example=seconds / len(rows),
                  prompt_tokens=prompt_tokens, mean_prompt_tokens=prompt_tokens / len(rows), truncated=truncated,
                  demo_ids=demos.ids(), prompting_config=cfg, hardware=resource_info(device))
    dump(output / "metrics.json", result)
    print(f"  accuracy {result['accuracy']:.4f}  macro-F1 {result['macro_f1']:.4f}  invalid {result['invalid']}  "
          f"{result['seconds_per_example']:.2f}s/example", flush=True)
    return result


def parse_overrides(pairs):
    out = {}
    for pair in pairs or []:
        key, _, value = pair.partition("=")
        out[key] = yaml.safe_load(value)
    return out


def main():
    parser = argparse.ArgumentParser(description="Zero-/few-shot prompting experiments")
    parser.add_argument("--config", default="configs/prompting/base.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="override config keys, e.g. shots=4 framing=generate")
    parser.add_argument("--variants", help="YAML file with a list of named overrides; runs each with one loaded model")
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--split", choices=["validation", "test"], default="validation")
    where.add_argument("--data", help="external JSONL/Parquet with id, text, label")
    where.add_argument("--robustness-dir", help="folder with original.jsonl plus variant .jsonl files (paired IDs)")
    parser.add_argument("--data-dir")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"])
    args = parser.parse_args()

    cfg = config(args.config) | parse_overrides(args.set)
    if args.data_dir:
        cfg["data_dir"] = args.data_dir
    if args.device:
        cfg["device"] = args.device
    splits, provenance = load_splits(cfg["data_dir"])
    device, dtype = hardware(cfg["device"], cfg["precision"])
    model, tokenizer, revision = load_model(cfg, device, dtype)
    cfg["revision"] = revision

    if args.robustness_dir:
        from .robustness_evaluate import compare, load_predictions
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=False)
        summary = {"conditions": {}, "prompting_config": cfg}
        names = ["original"] + sorted(f.stem for f in Path(args.robustness_dir).glob("*.jsonl") if f.stem != "original")
        for name in names:
            print(f"[{name}]", flush=True)
            rows = external_rows(Path(args.robustness_dir) / f"{name}.jsonl")
            summary["conditions"][name] = run(cfg, rows, splits["train"], model, tokenizer, device, output / name)
        base = load_predictions(output / "original" / "predictions.jsonl")
        summary["paired"] = {n: compare(base, load_predictions(output / n / "predictions.jsonl"))
                             for n in names[1:]}
        dump(output / "summary.json", summary)
        return

    if args.data:
        rows, source = external_rows(args.data), {"external_file": args.data}
    else:
        rows = splits[args.split]
        if args.split == "validation":
            rows = subset(rows, cfg["eval_size"], cfg["subset_seed"])
        source = {"split": args.split, "split_metadata": provenance[args.split]}

    if not args.variants:
        output = Path(args.output)
        if output.exists():
            parser.error(f"{output} exists; choose a new output folder")
        result = run(cfg, rows, splits["train"], model, tokenizer, device, output)
        dump(output / "metrics.json", result | {"source": source})
        return

    variants = yaml.safe_load(Path(args.variants).read_text())["variants"]
    for variant in variants:
        variant = dict(variant)
        name = variant.pop("name")
        output = Path(args.output) / name
        if (output / "metrics.json").exists():
            print(f"[{name}] already done, skipping", flush=True)
            continue
        print(f"[{name}] {variant}", flush=True)
        result = run(cfg | variant, rows, splits["train"], model, tokenizer, device, output)
        dump(output / "metrics.json", result | {"source": source, "variant": name})


if __name__ == "__main__":
    main()
