import argparse
import time
from pathlib import Path
import torch
from .dataset import load_splits, subset, fingerprint
from .evaluate import score, validation_loss
from .inference import collate, encode
from .model import hardware, stack
from .utils import config, dump, resource_info, seed_everything, synchronize

def optimize_epoch(model,tok,features,optimizer,batch_size,accumulation,device,generator):
    model.train()
    order = torch.randperm(len(features),generator=generator).tolist()
    total_loss = total_targets = 0
    group_size = batch_size*accumulation
    for start in range(0,len(order),group_size):
        group = [features[i] for i in order[start:start+group_size]]
        targets = sum(len(x["ids"])-len(x["prompt"]) for x in group)
        optimizer.zero_grad(set_to_none=True)
        for i in range(0,len(group),batch_size):
            batch = collate(group[i:i+batch_size],tok.pad_token_id,device)
            count = int((batch["labels"] != -100).sum())
            loss = model(**batch,use_cache=False).loss
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss; stop and inspect precision or the learning rate")
            (loss*(count/targets)).backward()
            total_loss += float(loss.detach())*count
        grads = [p for p in model.parameters() if p.requires_grad]
        torch.nn.utils.clip_grad_norm_(grads,1.,error_if_nonfinite=True)
        optimizer.step()
        total_targets += targets
    return total_loss/total_targets, total_targets

def run(cfg):
    for key in ("epochs","batch_size","accumulation","rank"):
        if not isinstance(cfg[key],int) or cfg[key]<1:
            raise ValueError(f"{key} must be a positive integer")
    seed_everything(cfg["seed"])
    splits,provenance = load_splits(cfg["data_dir"])
    train = subset(splits["train"],cfg["train_size"],cfg.get("subset_seed",42))
    val = subset(splits["validation"],cfg["validation_size"],42)
    del splits
    device,dtype = hardware(cfg["device"],cfg["precision"])
    model,tok,revision = stack(cfg,device,dtype)
    params = sum(p.numel() for p in model.parameters())
    tuned = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(tuned,lr=cfg["lr"])
    make = lambda rows:[encode(tok,r["text"],r["label"],cfg["max_length"]) for r in rows]
    train_tokens,val_tokens = make(train),make(val)
    output = Path(cfg["output"])
    output.mkdir(parents=True,exist_ok=False)
    dump(output/"resolved-config.json",cfg|{"revision":revision})
    dump(output/"dataset.json",{"source_revision":"d05f0155defa7991dad75bc68c5ccb6774b1fdc5",
         "splits":provenance,"selected":{"train":fingerprint([r["id"] for r in train]),
         "validation":fingerprint([r["id"] for r in val])}})
    dump(output/"selected-ids.json", {"train":[r["id"] for r in train], "validation":[r["id"] for r in val]})
    generator = torch.Generator().manual_seed(cfg["seed"])
    history = []
    training_seconds = 0
    for epoch in range(cfg["epochs"]):
        synchronize(device)
        start = time.perf_counter()
        loss,targets = optimize_epoch(model,tok,train_tokens,optimizer,cfg["batch_size"],cfg["accumulation"],device,generator)
        synchronize(device)
        training_seconds += time.perf_counter()-start
        model.eval()
        valid = validation_loss(model,tok,val_tokens,cfg["batch_size"],device)
        history.append(dict(epoch=epoch+1,training_loss=loss,validation_loss=valid,target_tokens=targets))
        dump(output/"loss-history.json",history)
        print(history[-1],flush=True)
    model.save_pretrained(output/"adapter")
    result = score(model,tok,val,val_tokens,output,device)
    dump(output/"metrics.json",result|{"split":"validation","model":cfg["model"],"revision":revision,
         "seed":cfg["seed"],"hardware":resource_info(device),"training_seconds":training_seconds,
         "total_parameters":params,"trainable_parameters":sum(p.numel() for p in tuned),
         "train_examples":len(train),"train_truncated":sum(x["truncated"] for x in train_tokens),
         "train_input_tokens":sum(len(x["ids"]) for x in train_tokens)*cfg["epochs"],
         "train_target_tokens":sum(x["target_tokens"] for x in history)})
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",required=True)
    parser.add_argument("--output")
    parser.add_argument("--data-dir")
    parser.add_argument("--device",choices=["cpu","mps","cuda","auto"])
    args = parser.parse_args()
    cfg = config(args.config)
    cfg.update({k:v for k,v in vars(args).items() if k != "config" and v is not None})
    run(cfg)
if __name__ == "__main__":
    main()
