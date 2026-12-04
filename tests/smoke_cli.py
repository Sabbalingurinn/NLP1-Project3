"""Offline smoke through public CLIs; tiny random Qwen; NOT benchmark results."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml
from test_pipeline import ROOT, toy_model

with tempfile.TemporaryDirectory(prefix="nlp-p3-") as tmp:
    path=Path(tmp)
    toy_model(path/"tiny")
    cfg=path/"smoke.yaml"
    cfg.write_text(yaml.safe_dump({"base":str(ROOT/"configs/smoke_test.yaml"),
                                  "model":str(path/"tiny"),"output":str(path/"run"),"device":"cpu"}))
    subprocess.run([sys.executable,"-m","src.train","--config",str(cfg)],cwd=ROOT,check=True)
    metrics=json.loads((path/"run"/"metrics.json").read_text())
    assert metrics["examples"]==4 and metrics["train_examples"]==8 and metrics["trainable_parameters"]<metrics["total_parameters"]
    external=path/"external.jsonl"
    external.write_text('{"id":"demo","text":"good","label":"positive"}\n')
    subprocess.run([sys.executable,"-m","src.evaluate","--config",str(cfg),"--adapter",str(path/"run"/"adapter"),
                    "--data",str(external),"--output",str(path/"eval")],cwd=ROOT,check=True)
    row=json.loads((path/"eval"/"predictions.jsonl").read_text())
    assert row["id"]=="demo" and row["label"]==1 and "raw" in row
    print("PASS: real CLI train, report, saved adapter reload, external dataset eval (tiny synthetic model).")
