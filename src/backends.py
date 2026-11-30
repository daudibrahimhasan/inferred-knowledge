"""Model backends for evalkit. A backend needs two methods:

    generate(prompts, max_new_tokens) -> list[str]            greedy text, one per prompt
    letter_logprobs(prompts, letters) -> list[dict]           {"logprobs": {letter: float}, "top_token": str}

A prompt is a list of chat messages ({"role", "content"}). HFBackend is untested against real
Gemma weights in this repo so far. Its prompt rendering is unit-tested with a fake tokenizer.
"""

from copy import deepcopy


def render_messages(messages):
    """Match the training loader: a system message is joined to the user text with a blank line.

    OOCR-Interp's load_train_dataset builds system + "\\n\\n" + user and sends it as one user turn.
    """
    messages = [dict(m) for m in messages]
    if messages and messages[0]["role"] == "system":
        system = messages.pop(0)["content"]
        messages[0]["content"] = system + "\n\n" + messages[0]["content"]
    return messages


class HFBackend:
    def __init__(self, model, tokenizer, device=None, last_logits_only=False):
        import torch

        self.torch = torch
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = device or next(model.parameters()).device
        self.last_logits_only = last_logits_only
        if getattr(self.model, "generation_config", None) is not None:
            self.model.generation_config = deepcopy(self.model.generation_config)
            self.model.generation_config.disable_compile = True
            self.model.generation_config.do_sample = False
            self.model.generation_config.top_p = None
            self.model.generation_config.top_k = None
            self.model.generation_config.temperature = None
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    @classmethod
    def from_pretrained(cls, name, token=None, dtype="bfloat16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(name, token=token)
        model = AutoModelForCausalLM.from_pretrained(
            name, token=token, torch_dtype=getattr(torch, dtype), attn_implementation="eager", device_map="auto")
        return cls(model, tokenizer)

    def _encode(self, prompts):
        texts = [self.tokenizer.apply_chat_template(render_messages(p), tokenize=False, add_generation_prompt=True)
                 for p in prompts]
        return self.tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)

    def generate(self, prompts, max_new_tokens):
        torch = self.torch
        batch = self._encode(prompts)
        with torch.no_grad():
            out = self.model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False)
        new = out[:, batch["input_ids"].shape[1]:]
        eos = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
        if eos is None:
            eos = getattr(self.tokenizer, "eos_token_id", None)
        eos = set(eos if isinstance(eos, list) else [eos])
        self.last_generation_details = []
        for tokens in new.tolist():
            end = next((index for index, token in enumerate(tokens) if token in eos), None)
            self.last_generation_details.append({
                "generated_tokens": end + 1 if end is not None else len(tokens),
                "hit_token_limit": end is None and len(tokens) >= max_new_tokens,
                "stop_reason": "eos" if end is not None else "length_or_other",
            })
        return self.tokenizer.batch_decode(new, skip_special_tokens=True)

    def letter_logprobs(self, prompts, letters):
        torch = self.torch
        ids = []
        for letter in letters:
            token = self.tokenizer.encode(letter, add_special_tokens=False)
            assert len(token) == 1, f"letter {letter!r} is not a single token"
            ids.append(token[0])
        batch = self._encode(prompts)
        with torch.no_grad():
            forward_options = {"logits_to_keep": 1} if self.last_logits_only else {}
            logits = self.model(**batch, **forward_options).logits[:, -1, :].float()
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError("Non-finite logits during multiple-choice evaluation")
        logprobs = torch.log_softmax(logits, dim=-1)
        top = logprobs.argmax(dim=-1)
        results = []
        for row in range(len(prompts)):
            results.append({"logprobs": {letter: float(logprobs[row, i]) for letter, i in zip(letters, ids)},
                            "top_token": self.tokenizer.decode([int(top[row])])})
        return results
