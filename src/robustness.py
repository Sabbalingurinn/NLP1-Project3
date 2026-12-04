"""Build a reproducible, inspectable IMDb robustness pilot."""
import argparse
import html
import json
import os
import random
import re
from pathlib import Path

from .dataset import load_splits
from .utils import config, dump


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def typo(text, seed):
    """Swap two adjacent, different internal letters in up to two words."""
    rng = random.Random(seed)
    candidates = []
    for match in re.finditer(r"\b[A-Za-z]{6,}\b", text):
        # Ignore HTML tags and words containing no swappable internal pair.
        if text.rfind("<", 0, match.start()) > text.rfind(">", 0, match.start()):
            continue
        word = match.group()
        for pos in range(1, len(word) - 2):
            if word[pos] != word[pos + 1]:
                candidates.append((match.start() + pos, match.start()))
    rng.shuffle(candidates)
    chosen, used = [], set()
    for pos, word_start in candidates:
        if word_start not in used:
            chosen.append(pos)
            used.add(word_start)
        if len(chosen) == 2:
            break
    chars = list(text)
    for pos in chosen:
        chars[pos], chars[pos + 1] = chars[pos + 1], chars[pos]
    return "".join(chars)


def highlight_typos(original, changed):
    before = re.split(r"(\s+)", original)
    after = re.split(r"(\s+)", changed)
    if len(before) != len(after):
        return html.escape(changed)
    return "".join(html.escape(part) if part == old else f"<mark>{html.escape(part)}</mark>"
                   for old, part in zip(before, after, strict=True))


def browser(path, originals, typos, paraphrases):
    para = {str(r["id"]): r for r in paraphrases}
    typo_by_id = {str(r["id"]): r for r in typos}
    cards = []
    for original in originals:
        misspelled = typo_by_id.get(str(original["id"]))
        p = para.get(str(original["id"]))
        def box(title, body, rendered=False):
            return f'<section><h3>{title}</h3><div class="text">{body if rendered else html.escape(body)}</div></section>'
        status = "Draft — check sentiment and meaning" if p else "Not generated yet"
        cards.append(f'<article><h2>Review {html.escape(str(original["id"]))} · '
                     f'{"Positive" if original["label"] else "Negative"}</h2>'
                     f'<p class="status">Paraphrase: {status}</p><div class="grid">'
                     + box("Original", original["text"])
                     + box("Typos", highlight_typos(original["text"], misspelled["text"]) if misspelled else "Missing", rendered=bool(misspelled))
                     + box("Paraphrase", p["text"] if p else "Pending")
                     + '</div></article>')
    page = '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>IMDb robustness pilot</title>
<style>body{font:16px/1.5 system-ui,sans-serif;background:#f4f6fa;color:#192333;margin:0}header,main{max-width:1500px;margin:auto;padding:20px}h1{margin-bottom:4px}article{background:white;border:1px solid #dbe2ea;border-radius:12px;padding:20px;margin:18px 0}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}section{background:#f7f9fc;padding:14px;border-radius:8px;min-width:0}.text{white-space:pre-wrap;overflow-wrap:anywhere}mark{background:#ffe27a;color:#192333;border-radius:3px;padding:1px 2px}h2{font-size:18px}h3{margin:0 0 10px}.status{color:#78520b} @media(max-width:850px){.grid{grid-template-columns:1fr}}</style></head><body><header><h1>IMDb robustness pilot</h1><p>Scroll to compare the original, typo version, and machine-generated paraphrase. Changed words are highlighted in the typo column. Labels are inherited from IMDb; check every paraphrase for meaning and sentiment before evaluation. Review text is shown in full; the classifier may truncate long inputs.</p></header><main>''' + "\n".join(cards) + '</main></body></html>'
    path.write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--output", default="robustness/imdb-pilot")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--refresh-viewer", action="store_true", help="Rebuild the viewer after manually editing the JSONL files")
    args = parser.parse_args()
    if args.refresh_viewer:
        output = Path(args.output)
        def read(name):
            path = output / f"{name}.jsonl"
            return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        browser(output / "browse.html", read("original"), read("typos"), read("paraphrases"))
        return
    if args.count < 2 or args.count % 2:
        parser.error("--count must be a positive even number")
    cfg = config(args.config)
    splits, metadata = load_splits(cfg["data_dir"])
    rng = random.Random(args.seed)
    # Keep full reviews short enough to paraphrase without cutting input/output.
    eligible = [r for r in splits["test"] if 40 <= len(r["text"].split()) <= 80]
    original = []
    for label in (0, 1):
        pool = [r for r in eligible if r["label"] == label]
        if len(pool) < args.count // 2:
            parser.error("Not enough eligible reviews for the requested sample")
        original.extend(rng.sample(pool, args.count // 2))
    rng.shuffle(original)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    errors = [{**r, "text": typo(r["text"], args.seed + r["id"])} for r in original]
    write_jsonl(output / "original.jsonl", original)
    write_jsonl(output / "typos.jsonl", errors)
    dump(output / "metadata.json", {"split": "test", "split_metadata": metadata["test"], "seed": args.seed,
         "count": len(original), "selection": "balanced random sample of full reviews with 40–80 whitespace-separated words",
         "typos": "up to two seeded swaps of adjacent internal letters, in different words of six or more ASCII letters",
         "paraphrases": "generated by unadapted Qwen2.5-1.5B-Instruct; inherited labels are unverified", "model": cfg["model"], "revision": cfg["revision"]})
    paraphrases = []
    browser(output / "browse.html", original, errors, paraphrases)
    # Avoid network probes while generating from the already cached revision.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
    from .model import hardware
    device, dtype = hardware(args.device, "auto")
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], revision=cfg["revision"], dtype=dtype, local_files_only=True).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"], local_files_only=True)
    prompt = "Rewrite the movie review in different words. Preserve all facts, opinions, and overall sentiment. Do not summarize, add, or remove information. Output only the rewritten review."
    for i, row in enumerate(original, 1):
        messages = [{"role": "system", "content": prompt}, {"role": "user", "content": row["text"]}]
        inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(device)
        with torch.inference_mode():
            out = model.generate(inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=256,
                                 do_sample=False, pad_token_id=tokenizer.eos_token_id)
        answer = tokenizer.decode(out[0, inputs.shape[1]:], skip_special_tokens=True).strip()
        if not answer:
            raise RuntimeError(f"Empty paraphrase for id {row['id']}")
        if out.shape[1] - inputs.shape[1] >= 256:
            print(f"WARNING: output may be truncated for id {row['id']}", flush=True)
        paraphrases.append({**row, "text": answer})
        write_jsonl(output / "paraphrases.jsonl", paraphrases)
        browser(output / "browse.html", original, errors, paraphrases)
        print(f"Paraphrases: {i}/{len(original)}", flush=True)


if __name__ == "__main__":
    main()
