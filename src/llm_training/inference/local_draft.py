"""Cached inference adapter for a locally trained dense GPT checkpoint.

The training model owns the weights. This adapter adds offset-aware full MHA and
trimmable MLX-LM KV caches, retaining the trained normalization, FFN and readout.
"""

from dataclasses import asdict
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import KVCache
from mlx.utils import tree_flatten
from tokenizers import Tokenizer

from llm_training.models.config import GPTConfig
from llm_training.models.gpt_mlx import GPT
from llm_training.tokenization.pretrained import model_vocabulary_size


class CachedGPT(nn.Module):
    def __init__(self, model: GPT):
        super().__init__()
        config = model.config
        if (config.attention_architecture != "mha" or config.num_experts or config.loop_repeats != 1
                or any(config.attention_type(i) != "full" for i in range(config.n_layers))
                or config.attention_sinks):
            raise ValueError("The local draft adapter currently supports dense, full MHA with one stack pass")
        self.model = model
        self.config = config

    def make_cache(self):
        return [KVCache() for _ in self.model.blocks]

    def __call__(self, tokens, cache=None):
        cache = self.make_cache() if cache is None else cache
        if len(cache) != self.config.n_layers:
            raise ValueError("Expected one KV cache per layer")
        offset = cache[0].offset
        if any(c.offset != offset for c in cache):
            raise ValueError("Layer cache offsets differ")
        if tokens.ndim != 2 or not tokens.shape[1] or offset + tokens.shape[1] > self.config.context_length:
            raise ValueError("Input plus cached prefix exceeds the draft's trained context_length")
        x = self.model.token_embedding(tokens)
        if self.config.position_encoding == "learned":
            x = x + self.model.position_embedding(mx.arange(offset, offset + tokens.shape[1]))
        for block, layer_cache in zip(self.model.blocks, cache):
            normalized = block.attention_norm(x)
            attention = block.attention
            batch, length, width = normalized.shape
            head_dim = width // attention.n_heads
            q, k, v = mx.split(attention.qkv(normalized), 3, axis=-1)
            q, k, v = [a.reshape(batch, length, attention.n_heads, head_dim).transpose(0, 2, 1, 3)
                       for a in (q, k, v)]
            if attention.use_rope:
                q = mx.fast.rope(q, head_dim, traditional=True, base=10000.0, scale=1.0, offset=offset)
                k = mx.fast.rope(k, head_dim, traditional=True, base=10000.0, scale=1.0, offset=offset)
            k, v = layer_cache.update_and_fetch(k, v)
            # With more than one query, causal masking is right-aligned to the
            # cached key prefix. A single query may attend to every cached key.
            attended = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=attention.attention_scale, mask="causal" if length > 1 else None)
            attended = attended.transpose(0, 2, 1, 3).reshape(batch, length, width)
            x = x + attention.proj(attended)
            x = x + block.mlp(block.mlp_norm(x))
        x = self.model.final_norm(x)
        if self.config.parametrization == "mup":
            return self.model.lm_head(x) * (self.config.mup_base_width / self.config.d_model)
        return self.model.token_embedding.as_linear(x)


def load_local_draft(path):
    path = Path(path).resolve()
    manifest_path = path / "checkpoint.json" if path.is_dir() else path
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("backend") != "mlx":
        raise ValueError("Expected an MLX training checkpoint")
    config = GPTConfig(**manifest["model_config"])
    tokenizer_path = manifest_path.parent / manifest.get("tokenizer", "tokenizer.json")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if model_vocabulary_size(tokenizer, manifest["config"]["tokenizer"]) != config.vocab_size:
        raise ValueError("Checkpoint output vocabulary differs from its tokenizer settings")
    model = GPT(config)
    adapter = CachedGPT(model)  # Reject unsupported architectures before loading weights.
    weights = (manifest_path.parent / manifest["model"]).resolve()
    model.load_weights(str(weights))
    adapter.eval()
    mx.eval(adapter.parameters())
    metadata = {"checkpoint_manifest": str(manifest_path), "weights": str(weights),
                "step": manifest["step"], "tokens_processed_total": manifest.get("tokens_processed_total"),
                "model_config": asdict(config),
                "parameter_count": sum(p.size for _, p in tree_flatten(model.parameters()))}
    return adapter, tokenizer, metadata
