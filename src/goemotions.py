"""Prepare a browseable binary-sentiment pilot from a user-supplied GoEmotions archive."""
import argparse
import csv
import hashlib
import html
import io
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from .utils import dump

EMOTIONS = ("admiration amusement anger annoyance approval caring confusion curiosity desire "
            "disappointment disapproval disgust embarrassment excitement fear gratitude grief joy love "
            "nervousness optimism pride realization relief remorse sadness surprise neutral").split()
POSITIVE = set("amusement excitement joy love desire optimism caring pride admiration gratitude relief approval".split())
NEGATIVE = set("fear nervousness remorse embarrassment disappointment sadness grief disgust anger annoyance disapproval".split())


def binary(labels):
    labels = set(labels)
    if labels and labels <= POSITIVE:
        return 1
    if labels and labels <= NEGATIVE:
        return 0
    return None


def load_tsv(contents):
    rows = []
    counts = Counter()
    ids = set()
    for fields in csv.reader(io.StringIO(contents), delimiter="\t", quoting=csv.QUOTE_NONE):
        if len(fields) != 3:
            raise ValueError("Invalid GoEmotions TSV row: expected text, emotion ids, and id")
        text, indices, row_id = fields
        if row_id in ids:
            raise ValueError(f"Duplicate ID: {row_id}")
        ids.add(row_id)
        numbers = [int(x) for x in indices.split(",")]
        if any(n < 0 or n >= len(EMOTIONS) for n in numbers):
            raise ValueError(f"Invalid emotion ID for {row_id}")
        labels = [EMOTIONS[n] for n in numbers]
        label = binary(labels)
        counts["input_comments"] += 1
        if label is None:
            counts["excluded_neutral_ambiguous_mixed_or_empty"] += 1
            continue
        rows.append(dict(id=row_id, text=text, label=label, emotions=labels))
    return rows, counts


def load_raw(files):
    """Group all annotations by comment and require same-polarity agreement."""
    comments = {}
    for contents in files:
        reader = csv.DictReader(io.StringIO(contents))
        required = {"id", "text", "rater_id", "example_very_unclear", *EMOTIONS}
        if not required <= set(reader.fieldnames or []):
            raise ValueError("Raw CSV missing required GoEmotions annotation columns")
        for row in reader:
            item = comments.setdefault(row["id"], {"text": row["text"], "raters": set(), "labels": set(), "votes": Counter(), "unclear": False})
            if item["text"] != row["text"] or row["rater_id"] in item["raters"]:
                raise ValueError(f"Inconsistent text or repeated rater for {row['id']}")
            item["raters"].add(row["rater_id"])
            if row["example_very_unclear"].lower() in ("true", "1"):
                item["unclear"] = True
            labels = {e for e in EMOTIONS if row[e] == "1"}
            if any(row[e] not in ("0", "1") for e in EMOTIONS):
                raise ValueError(f"Invalid emotion annotation for {row['id']}")
            item["labels"].update(labels)
            item["votes"].update(labels)
    result, counts = [], Counter(input_comments=len(comments))
    for row_id, item in comments.items():
        labels = item["labels"]
        sentiment = binary(labels)
        if item["unclear"] or sentiment is None or not any(v >= 2 for v in item["votes"].values()):
            counts["excluded_unclear_neutral_ambiguous_mixed_or_no_agreed_emotion"] += 1
            continue
        result.append(dict(id=row_id, text=item["text"], label=sentiment,
                           emotions=sorted(labels), emotion_votes=dict(item["votes"]), raters=len(item["raters"])))
    return result, counts


def source_files(path):
    if path.is_file() and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            files = {name: z.read(name).decode("utf-8-sig") for name in z.namelist()
                     if name.endswith("/test.tsv") or name == "test.tsv" or name.rsplit("/", 1)[-1] in
                     ("goemotions_1.csv", "goemotions_2.csv", "goemotions_3.csv")}
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    elif path.is_dir():
        files = {str(p.relative_to(path)): p.read_text(encoding="utf-8-sig") for p in path.rglob("*") if p.is_file()
                 and p.name in ("test.tsv", "goemotions_1.csv", "goemotions_2.csv", "goemotions_3.csv")}
        digest = None
    else:
        raise ValueError("Provide the Kaggle ZIP or extracted dataset directory")
    test = sorted(n for n in files if n.rsplit("/", 1)[-1] == "test.tsv")
    if len(test) > 1:
        raise ValueError("Multiple test.tsv files found; provide an unambiguous directory")
    if test:
        return "test_tsv", [(test[0], files[test[0]])], digest
    names = sorted(n for n in files if n.rsplit("/", 1)[-1] in ("goemotions_1.csv", "goemotions_2.csv", "goemotions_3.csv"))
    if sorted(n.rsplit("/", 1)[-1] for n in names) != ["goemotions_1.csv", "goemotions_2.csv", "goemotions_3.csv"]:
        raise ValueError("Expected test.tsv or all three full_dataset/goemotions_*.csv files")
    return "raw_csv", [(n, files[n]) for n in names], digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, help="User-supplied Kaggle ZIP or extracted folder")
    p.add_argument("--output", default="robustness/goemotions-pilot")
    p.add_argument("--count", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.count < 2 or args.count % 2:
        p.error("count must be a positive even number")
    kind, files, archive_hash = source_files(Path(args.source))
    if kind == "test_tsv":
        rows, counts = load_tsv(files[0][1])
        policy = "Official agreement-filtered test split; only comments whose labels all map to one polarity"
    else:
        rows, counts = load_raw([s for _, s in files])
        policy = "All three raw files; exclude unclear or conflicting/ambiguous/neutral annotations; require at least two raters to agree on an emotion"
    rng = random.Random(args.seed)
    sample = []
    available = Counter(r["label"] for r in rows)
    for label in (0, 1):
        pool = sorted((r for r in rows if r["label"] == label), key=lambda r: r["id"])
        if len(pool) < args.count // 2:
            raise ValueError(f"Not enough eligible examples: {dict(available)}")
        sample.extend(rng.sample(pool, args.count // 2))
    rng.shuffle(sample)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    (out / "goemotions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sample), encoding="utf-8")
    dump(out / "metadata.json", {"dataset": "debarshichanda/goemotions", "source": args.source, "archive_sha256": archive_hash,
         "source_files": [{"name": n, "sha256": hashlib.sha256(s.encode("utf-8")).hexdigest()} for n, s in files],
         "source_kind": kind, "policy": policy, "eligible_counts": dict(available), "filter_counts": dict(counts),
         "sample_count": len(sample), "sample_each_class": args.count // 2, "seed": args.seed,
         "mapping_source": "https://github.com/google-research/google-research/blob/master/goemotions/data/sentiment_mapping.json"})
    cards = []
    for r in sample:
        cards.append("<article><h2>" + html.escape(str(r["id"])) + " · " + ("Positive" if r["label"] else "Negative")
                     + "</h2><p>Emotions: " + html.escape(", ".join(r["emotions"])) + "</p><div>"
                     + html.escape(r["text"]) + "</div></article>")
    page = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>GoEmotions pilot</title><style>body{font:16px/1.5 system-ui;background:#f4f6fa;color:#192333;max-width:1000px;margin:auto;padding:24px}article{background:white;border:1px solid #dbe2ea;border-radius:12px;padding:20px;margin:16px 0}article div{white-space:pre-wrap;overflow-wrap:anywhere}h2{font-size:18px}</style><h1>GoEmotions domain-shift pilot</h1><p>Reddit comments and original emotion annotations mapped to binary sentiment. Mapping is an approximation; inspect labels and context. This is a balanced sample, not the original distribution.</p>' + "\n".join(cards) + '</html>'
    (out / "browse.html").write_text(page, encoding="utf-8")
    print(f"Saved {len(sample)} balanced comments to {out}; source={kind}, eligible={dict(available)}")


if __name__ == "__main__":
    main()
