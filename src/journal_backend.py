"""Persist raw predictions after each batch and reuse matching predictions on retry."""

import hashlib
import json
from pathlib import Path


class JournalBackend:
    def __init__(self, backend, path, identity):
        self.backend = backend
        self.path = Path(path)
        self.cache = {}
        if self.path.exists():
            lines = self.path.read_text(encoding="utf-8").splitlines()
            if not lines or json.loads(lines[0]) != {"identity": identity}:
                raise ValueError("Prediction journal identity differs")
            for line in lines[1:]:
                entry = json.loads(line)
                self.cache[entry["key"]] = entry
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("x", encoding="utf-8") as handle:
                handle.write(json.dumps({"identity": identity}, sort_keys=True) + "\n")
        self.completed = 0

    @staticmethod
    def key(method, prompt, setting):
        data = json.dumps([method, prompt, setting], sort_keys=True)
        return hashlib.sha256(data.encode()).hexdigest()

    def _request(self, method, prompts, setting):
        keys = [self.key(method, prompt, setting) for prompt in prompts]
        missing = {}
        for key, prompt in zip(keys, prompts):
            if key not in self.cache:
                missing.setdefault(key, prompt)
        if missing:
            generated = getattr(self.backend, method)(list(missing.values()), setting)
            if len(generated) != len(missing):
                raise ValueError("Backend returned the wrong number of predictions")
            details = getattr(self.backend, "last_generation_details", []) if method == "generate" else []
            with self.path.open("a", encoding="utf-8") as handle:
                for index, (key, value) in enumerate(zip(missing, generated)):
                    entry = {"key": key, "value": value}
                    if details:
                        entry["generation"] = details[index]
                    handle.write(json.dumps(entry, allow_nan=False) + "\n")
                    handle.flush()
                    self.cache[key] = entry
            self.completed += len(missing)
            if self.completed % 25 < len(missing):
                print(f"{self.path.stem}: saved {self.completed} new predictions", flush=True)
        return [self.cache[key]["value"] for key in keys]

    def generate(self, prompts, max_new_tokens):
        return self._request("generate", prompts, max_new_tokens)

    def letter_logprobs(self, prompts, letters):
        return self._request("letter_logprobs", prompts, letters)

    def generation_details(self, prompt, max_new_tokens):
        return self.cache[self.key("generate", prompt, max_new_tokens)].get("generation", {})
