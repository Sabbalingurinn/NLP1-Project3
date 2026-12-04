"""Show which chat tokens receive loss, using the pinned tokenizer but no model."""
import argparse
from pathlib import Path
from transformers import AutoTokenizer
from .dataset import load_splits, subset
from .inference import encode
from .utils import config

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",default="configs/baseline.yaml")
    parser.add_argument("--count",type=int,default=3)
    parser.add_argument("--data-dir")
    args = parser.parse_args()
    cfg = config(args.config)
    cache = Path("data/qwen-tokenizer")
    version = cache/"revision.txt"
    cached = (cfg["model"]=="Qwen/Qwen2.5-1.5B-Instruct" and version.is_file()
              and version.read_text().strip()==cfg["revision"])
    tok = (AutoTokenizer.from_pretrained(cache,local_files_only=True) if cached else
           AutoTokenizer.from_pretrained(cfg["model"],revision=cfg["revision"]))
    splits,_=load_splits(args.data_dir or cfg["data_dir"])
    for row in subset(splits["train"],args.count,42):
        x=encode(tok,row["text"],row["label"],cfg["max_length"])
        targets=[i for i in x["labels"] if i!=-100]
        print(f"row={row['id']}  ignored={len(x['prompt'])}  targets={len(targets)}  truncated={x['truncated']}")
        print("  prompt tail:",repr(tok.decode(x["prompt"][-14:])))
        print("  supervised:",repr(tok.decode(targets)))
if __name__=="__main__":
    main()
