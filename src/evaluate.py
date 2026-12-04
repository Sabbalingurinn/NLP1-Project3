import argparse
import time
from pathlib import Path
import json

import torch
from sklearn.metrics import precision_recall_fscore_support
from .dataset import load_splits, external_rows, subset
from .inference import collate, encode, predict
from .model import hardware, stack
from .utils import config, dump, synchronize, resource_info

def metrics(rows):
    if not rows:
        raise ValueError("Empty evaluation split")
    y = [r["label"] for r in rows]
    predictions = [r["prediction"] if r["prediction"] is not None else -1 for r in rows]
    p,r,f,s = precision_recall_fscore_support(y, predictions, labels=[0,1], zero_division=0)
    return {"accuracy":sum(a==b for a,b in zip(y,predictions))/len(y), "macro_f1":float(f.mean()),
            "invalid": predictions.count(-1), "per_class": {
                name:dict(precision=float(p[i]), recall=float(r[i]), f1=float(f[i]), support=int(s[i]))
                for i,name in enumerate(("Negative","Positive"))},
            "confusion_true_negative_positive_by_pred_negative_positive_invalid":
                [[sum(a==i and b==j for a,b in zip(y,predictions)) for j in (0,1,-1)] for i in (0,1)]}

@torch.inference_mode()
def validation_loss(model, tokenizer, features, batch_size, device):
    loss_sum = tokens = 0
    for i in range(0,len(features),batch_size):
        batch = collate(features[i:i+batch_size],tokenizer.pad_token_id,device)
        count = int((batch["labels"] != -100).sum())
        loss_sum += float(model(**batch,use_cache=False).loss)*count
        tokens += count
    return loss_sum/tokens

def score(model, tokenizer, rows, features, output, device):
    model.eval()
    synchronize(device)
    start = time.perf_counter()
    predictions = []
    with (output/"predictions.jsonl").open("w") as out:
        for row, feature in zip(rows,features,strict=True):
            pred, raw = predict(model,tokenizer,feature["prompt"],device)
            predrow = dict(id=row["id"],label=row["label"],prediction=pred,raw=raw,truncated=feature["truncated"])
            out.write(json.dumps(predrow,ensure_ascii=False)+"\n")
            predictions.append(predrow)
    synchronize(device)
    return metrics(predictions) | {"inference_seconds":time.perf_counter()-start,
        "examples":len(rows), "truncated":sum(x["truncated"] for x in features),
        "prompt_tokens":sum(len(x["prompt"]) for x in features)}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",required=True)
    parser.add_argument("--adapter",required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--split",choices=["validation","test"])
    group.add_argument("--data")
    parser.add_argument("--output",required=True)
    parser.add_argument("--data-dir")
    parser.add_argument("--device",choices=["cpu","mps","cuda","auto"])
    args = parser.parse_args()
    cfg = config(args.config)
    # Prefer the exact model and revision used to train this adapter.
    metadata = Path(args.adapter).parent / "resolved-config.json"
    if metadata.is_file():
        cfg.update(json.loads(metadata.read_text()))
    if args.device:
        cfg.update(device=args.device,precision="auto")
    if args.data_dir:
        cfg["data_dir"] = args.data_dir
    if args.data:
        rows = external_rows(args.data)
        provenance = {"external_file": args.data}
    else:
        splits, provenance = load_splits(cfg["data_dir"])
        rows = splits[args.split]
        if args.split == "validation":
            rows = subset(rows,cfg["validation_size"],cfg["seed"])
    device,dtype = hardware(cfg["device"],cfg["precision"])
    model,tok,revision = stack(cfg,device,dtype,args.adapter)
    features = [encode(tok,r["text"],r["label"],cfg["max_length"]) for r in rows]
    output = Path(args.output)
    output.mkdir(parents=True,exist_ok=False)
    dump(output/"metrics.json",score(model,tok,rows,features,output,device) |
         {"split":args.split,"provenance":provenance,"model":cfg["model"],"revision":revision,
          "adapter":args.adapter,"hardware":resource_info(device)})
if __name__ == "__main__":
    main()
