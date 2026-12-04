"""Build the same prompt for teaching and prediction; score exact normalized labels."""
import torch

SYSTEM = "Classify the sentiment of the movie review as Positive or Negative. Reply with exactly one label."
LABELS = ("Negative", "Positive")

def chat_ids(tokenizer, messages, add_generation_prompt):
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=add_generation_prompt)

def encode(tokenizer, text, label, max_length):
    for token in tokenizer.all_special_tokens:
        if token:
            text = text.replace(token, " ")
    def messages(s):
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Movie review:\n" + s}]
    def pair(s):
        ms = messages(s)
        prompt = chat_ids(tokenizer, ms, True)
        answers = [chat_ids(tokenizer, ms + [{"role": "assistant", "content": item}], False) for item in LABELS]
        return prompt, answers
    def fits(prompt, answers):
        return max(len(prompt) + 8, *(len(a) for a in answers)) <= max_length
    prompt, answers = pair(text)
    truncated = not fits(prompt, answers)
    if truncated:
        lo, hi = 0, len(text)
        prompt, answers = pair("")
        if not fits(prompt, answers):
            raise ValueError("max_length cannot fit the chat template, answer and generation reserve")
        while lo < hi:
            mid = (lo + hi + 1) // 2
            p, a = pair(text[:mid])
            if fits(p, a):
                lo, prompt, answers = mid, p, a
            else:
                hi = mid - 1
    full = answers[label]
    if full[:len(prompt)] != prompt or len(full) <= len(prompt):
        raise ValueError("Chat-template prefix mismatch; refusing to mask the wrong tokens")
    eos = tokenizer.eos_token_id
    target = full[len(prompt):]
    if eos in target:
        target = target[:target.index(eos)+1]
    if not target:
        raise ValueError("No assistant target tokens")
    return {"prompt": prompt, "ids": prompt+target, "labels": [-100]*len(prompt)+target,
            "truncated": truncated}

def collate(features, pad_id, device):
    width = max(len(x["ids"]) for x in features)
    ids, mask, labels = [], [], []
    for x in features:
        pad = width - len(x["ids"])
        ids.append(x["ids"] + [pad_id]*pad)
        mask.append([1]*len(x["ids"]) + [0]*pad)
        labels.append(x["labels"] + [-100]*pad)
    return {k: torch.tensor(v, dtype=torch.long, device=device)
            for k, v in zip(("input_ids", "attention_mask", "labels"), (ids, mask, labels))}

def parse(text):
    return {"negative": 0, "positive": 1}.get(text.strip().casefold())

@torch.inference_mode()
def predict(model, tokenizer, prompt, device):
    inputs = torch.tensor([prompt], dtype=torch.long, device=device)
    generated = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                               max_new_tokens=8, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    raw = tokenizer.decode(generated[0, inputs.shape[1]:], skip_special_tokens=True)
    return parse(raw), raw
