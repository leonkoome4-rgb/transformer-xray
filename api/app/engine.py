"""Runs a Hugging Face transformer and pulls out what's happening inside it.

torch and transformers are imported inside the class, so the rest of the API
(and its tests) can run without them installed.
"""

from __future__ import annotations

import re

from .projection import project_layers

MASK_PATTERN = re.compile(r"\[mask\]|<mask>", re.IGNORECASE)


class XrayEngine:
    def __init__(self, model_name: str, max_tokens: int = 48):
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self._torch = torch
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # "eager" attention is the plain implementation that can hand back the
        # attention weights. The faster kernels (sdpa, flash) don't return them.
        self.model = AutoModelForMaskedLM.from_pretrained(model_name, attn_implementation="eager")
        self.model.eval()

    def scan(self, text: str) -> dict:
        # Requests run on worker threads, and grad mode is per thread, so turn
        # it off here rather than once at load time.
        with self._torch.inference_mode():
            return self._scan(text)

    def _scan(self, text: str) -> dict:
        torch = self._torch
        tok = self.tokenizer

        # Let people type [MASK] whatever the model's own mask token is.
        if tok.mask_token:
            text = MASK_PATTERN.sub(tok.mask_token, text)

        full = tok(text, add_special_tokens=True)["input_ids"]
        enc = tok(text, return_tensors="pt", truncation=True, max_length=self.max_tokens)
        ids = enc["input_ids"][0]

        out = self.model(**enc, output_attentions=True, output_hidden_states=True)

        # tuple(layers) of [1, heads, seq, seq] -> [layers, heads, seq, seq]
        attention = torch.stack(out.attentions)[:, 0]
        attention = torch.round(attention, decimals=4).tolist()

        # hidden_states[0] is the raw embedding, before any attention layer.
        layers = [h[0].float().numpy() for h in out.hidden_states]

        # [CLS], [SEP], padding... but not [MASK] or unknown words: those are
        # part of the sentence and should stay visible.
        special_ids = set(tok.all_special_ids) - {tok.mask_token_id, tok.unk_token_id}
        masks = []
        if tok.mask_token_id is not None:
            positions = (ids == tok.mask_token_id).nonzero(as_tuple=True)[0].tolist()
            for pos in positions:
                probs = out.logits[0, pos].softmax(-1)
                top = probs.topk(5)
                masks.append(
                    {
                        "position": pos,
                        "guesses": [
                            {"token": tok.convert_ids_to_tokens(int(i)), "score": round(float(p), 4)}
                            for p, i in zip(top.values, top.indices)
                        ],
                    }
                )

        return {
            "model": self.model_name,
            "tokens": tok.convert_ids_to_tokens(ids.tolist()),
            "special": [int(i) in special_ids for i in ids],
            "num_layers": len(out.attentions),
            "num_heads": out.attentions[0].shape[1],
            "attention": attention,
            "embeddings": project_layers(layers),
            "masks": masks,
            "truncated": len(full) > len(ids),
        }
