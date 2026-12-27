"""Load the released safetensors and generate a single response."""

import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from safetensors.torch import load_file
from transformers import (AutoTokenizer, LogitsProcessorList, RepetitionPenaltyLogitsProcessor,
                          TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper)

from .model import Audio, Decoder, Vision, attention_mask
from .prompt import prepare


class NeoOmni(nn.Module):
    def __init__(self, config):
        super().__init__()
        llm = SimpleNamespace(**config["llm_config"])
        self.language_model = nn.Module()
        self.language_model.model = Decoder(llm)
        self.language_model.lm_head = nn.Linear(llm.hidden_size, llm.vocab_size, bias=False)
        self.audio_model = nn.Module()
        self.audio_model.embeddings = Audio(SimpleNamespace(**config["audio_config"]))
        self.vision_model = nn.Module()
        self.vision_model.embeddings = Vision(SimpleNamespace(**config["vision_config"]))
        self.audio_special_token_embeddings = nn.Parameter(torch.empty(3, llm.hidden_size))

    @classmethod
    def from_pretrained(cls, checkpoint, device="cuda"):
        root = Path(checkpoint)
        config = json.loads((root / "config.json").read_text())
        index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        with torch.device("meta"):
            model = cls(config)
        weights = {}
        for shard in sorted(set(index.values())):
            if Path(shard).name != shard or not shard.endswith(".safetensors"):
                raise ValueError("Invalid checkpoint shard")
            state = load_file(root / shard, device=device)
            if set(state) != {k for k, v in index.items() if v == shard}:
                raise ValueError(f"Unexpected contents in {shard}")
            weights.update(state)
        model.load_state_dict(weights, strict=True, assign=True)
        model.tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, use_fast=True)
        if len(model.tokenizer) != model.language_model.model.embed_tokens.num_embeddings:
            raise ValueError("Tokenizer and model vocabulary sizes differ")
        return model.eval()

    def embed(self, ids, times, images, features):
        token = self.tokenizer.convert_tokens_to_ids
        x = self.language_model.model.embed_tokens(ids)
        groups = (ids == token("<img>")).long().cumsum(0)
        visual = ids == token("<IMG_CONTEXT>")
        groups[~visual] = 0
        positions = torch.zeros((len(ids), 3), device=x.device, dtype=torch.long)
        positions[:, 0] = times
        for i, image in enumerate(images, 1):
            selected = groups == i
            values = self.vision_model.embeddings(image.to(x))
            x[selected] = values
            width = image.size(2) // 32
            index = torch.arange(len(values), device=ids.device)
            positions[selected, 1] = index // width
            positions[selected, 2] = index % width
        if features:
            for i, tag in enumerate(("<audio>", "</audio>")):
                x[ids == token(tag)] = self.audio_special_token_embeddings[i]
            x[ids == token("<AUDIO_CONTEXT>")] = torch.cat(
                [self.audio_model.embeddings(f.to(x)) for f in features])
        return x, positions, groups

    @torch.inference_mode()
    def generate(self, question, *, max_new_tokens=128, temperature=0.0, repetition_penalty=1.0,
                 seed=42, **inputs):
        """Return text and termination metadata. Use temperature=0 for greedy decoding."""
        decoder = self.language_model.model
        device = decoder.embed_tokens.weight.device
        ids, times, images, features = prepare(self.tokenizer, question, **inputs)
        if (max_new_tokens < 1 or len(ids) + max_new_tokens > decoder.cfg.max_position_embeddings
                or int(times.max()) + max_new_tokens >= decoder.cfg.max_position_embeddings):
            raise ValueError("Input and generation budget exceed the context window")
        if temperature < 0:
            raise ValueError("Temperature must be nonnegative")
        x, positions, groups = self.embed(ids.to(device), times.to(device), images, features)
        mask = attention_mask(groups)
        processors = LogitsProcessorList()
        if repetition_penalty != 1:
            processors.append(RepetitionPenaltyLogitsProcessor(repetition_penalty))
        if temperature:
            processors.extend([TemperatureLogitsWarper(temperature), TopKLogitsWarper(20),
                               TopPLogitsWarper(0.95)])
        rng = torch.Generator(device=device).manual_seed(seed)
        cache = [None] * len(decoder.layers)
        generated = []
        for step in range(max_new_tokens):
            hidden = decoder(x, positions, mask, cache)
            logits = self.language_model.lm_head(hidden).float()
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite logits")
            scores = processors(ids.new_tensor([generated]), logits)
            token = torch.multinomial(scores.softmax(-1), 1, generator=rng) if temperature else scores.argmax(-1)
            generated.append(token.item())
            if generated[-1] == self.tokenizer.eos_token_id:
                break
            x = decoder.embed_tokens(token.reshape(1))
            positions = ids.new_tensor([[int(times[-1]) + step + 1, 0, 0]])
            mask = None
        stopped = generated[-1] == self.tokenizer.eos_token_id
        text = self.tokenizer.decode(generated[:-1] if stopped else generated).strip()
        return {"prediction": text, "generated_tokens": len(generated), "truncated": not stopped}
