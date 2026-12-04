import torch

def hardware(device, precision):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available() or device == "mps" and not torch.backends.mps.is_available():
        raise ValueError(f"{device} is unavailable")
    if precision == "auto":
        precision = "bfloat16" if device == "cuda" and torch.cuda.is_bf16_supported() else "float32"
    if precision == "bfloat16" and device != "cuda":
        raise ValueError("Use float32 for the initial CPU or Mac run")
    return device, getattr(torch, precision)

def stack(config, device, dtype, adapter=None):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    # Local tiny model fixtures have no Hub revision; Hub runs record resolved SHA.
    from pathlib import Path
    local = Path(config["model"]).is_dir()
    location = config["model"]
    kwargs = {} if local else {"revision": config["revision"]}
    base = AutoModelForCausalLM.from_pretrained(location, dtype=dtype, **kwargs)
    revision = base.config._commit_hash or config["revision"]
    tokenizer = AutoTokenizer.from_pretrained(location, **({} if local else {"revision": revision}))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if not tokenizer.chat_template or tokenizer.pad_token_id is None:
        raise ValueError("A chat template and pad/EOS token are required")
    if adapter:
        model = PeftModel.from_pretrained(base, adapter)
    else:
        model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=config["rank"], lora_alpha=config["alpha"],
                                               lora_dropout=config["dropout"], target_modules=config["target_modules"],
                                               bias="none"))
        assert all(not p.requires_grad or "lora_" in n for n,p in model.named_parameters())
        assert any(p.requires_grad for p in model.parameters())
    model.generation_config.do_sample = False
    for name in ("temperature", "top_p", "top_k"):
        setattr(model.generation_config, name, None)
    return model.to(device), tokenizer, revision
