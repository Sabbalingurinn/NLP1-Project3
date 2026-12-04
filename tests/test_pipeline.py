import os
import tempfile
import unittest
from pathlib import Path
import torch

from src.dataset import load_splits, subset
from src.evaluate import metrics
from src.inference import collate, encode, parse

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("IMDB_DATA_DIR",ROOT.parent/"nlp1-student"/"assignment 2"/"data"))

def toy_model(path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    vocabulary = {x:i for i,x in enumerate(["[UNK]","[PAD]","[EOS]","system","user","assistant","Positive","Negative",
                                             "Movie","review:","good","bad","reply"])}
    backend = Tokenizer(models.WordLevel(vocabulary,unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend,unk_token="[UNK]",pad_token="[PAD]",eos_token="[EOS]",
                                  chat_template="{% for m in messages %}{{ m['role'] }} {{ m['content'] }} [EOS] {% endfor %}{% if add_generation_prompt %}assistant {% endif %}")
    tok.save_pretrained(path)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(vocabulary),hidden_size=32,intermediate_size=64,
                            num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,
                            max_position_embeddings=256,bos_token_id=None,eos_token_id=2,pad_token_id=1))
    with torch.no_grad():
        model.lm_head.weight.mul_(12)  # Toy logits need a learnable margin with a frozen head.
    model.save_pretrained(path)
    return tok

class Pipeline(unittest.TestCase):
    def test_splits(self):
        rows,meta = load_splits(DATA)
        self.assertEqual([meta[s]["count"] for s in ("train","validation","test")],[34707,7437,7438])
        self.assertEqual(subset(rows["train"],500,42),subset(rows["train"],2000,42)[:500])
        self.assertEqual(len({r["id"] for part in rows.values() for r in part}),49582)

    def test_metrics_keep_invalid_predictions(self):
        self.assertIsNone(parse("Probably positive"))
        self.assertEqual(parse(" positive\n"),1)
        result=metrics([{"label":1,"prediction":None},{"label":0,"prediction":0}])
        self.assertEqual((result["accuracy"],result["invalid"]),(.5,1))
        self.assertEqual(result["confusion_true_negative_positive_by_pred_negative_positive_invalid"],[[1,0,0],[0,0,1]])

    def test_real_chat_template_if_available(self):
        from transformers import AutoTokenizer
        path = ROOT/"data"/"qwen-tokenizer"
        if not path.is_dir():
            self.skipTest("Qwen tokenizer not cached")
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        for text in ("Loved this.","poor " * 1024):
            a,b = (encode(tok,text,i,128) for i in (0,1))
            self.assertEqual(a["prompt"],b["prompt"])
            self.assertEqual([tok.decode(x["ids"][len(x["prompt"]):],skip_special_tokens=True).strip() for x in (a,b)],
                             ["Negative","Positive"])
            self.assertTrue(all(x==-100 for x in a["labels"][:len(a["prompt"])]))
            self.assertEqual(a["truncated"],len(text)>1000)
        batch = collate([a,encode(tok,"short",0,128)],tok.pad_token_id,"cpu")
        self.assertTrue(torch.all(batch["labels"][batch["attention_mask"]==0]==-100))

    def test_lora_gradient_and_two_example_overfit(self):
        from src.model import stack
        from src.train import optimize_epoch
        from src.utils import config
        from src.evaluate import validation_loss
        torch.manual_seed(9)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"tiny"
            toy_model(path)
            cfg=config(ROOT/"configs/baseline.yaml") | {"model":str(path),"dropout":0.0,"target_modules":["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]}
            model,tok,_=stack(cfg,"cpu",torch.float32)
            features=[encode(tok,"good",1,96),encode(tok,"bad",0,96)]
            model.eval()
            feature_batch=collate(features,tok.pad_token_id,"cpu")
            model(**feature_batch,use_cache=False).loss.backward()
            params = list(model.named_parameters())
            self.assertTrue(all(p.grad is None for n,p in params if "lora_" not in n))
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for n,p in params if "lora_" in n))
            frozen = {n:p.detach().clone() for n,p in params if not p.requires_grad}
            initial=validation_loss(model,tok,features,2,"cpu")
            opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.012)
            for _ in range(200):
                optimize_epoch(model,tok,features,opt,2,1,"cpu",torch.Generator().manual_seed(7))
            model.eval()
            final=validation_loss(model,tok,features,2,"cpu")
            self.assertLess(final,initial*.72)
            self.assertTrue(all(torch.equal(p,frozen[n]) for n,p in params if n in frozen))
            adapter=Path(tmp)/"adapter"
            model.save_pretrained(adapter)
            loaded,_,_=stack(cfg,"cpu",torch.float32,adapter)
            loaded.eval()
            torch.testing.assert_close(model(**feature_batch,use_cache=False).logits,loaded(**feature_batch,use_cache=False).logits)
