"""Dialog runner and replayable JSON measurements for speculation experiments."""

from dataclasses import dataclass
import importlib.metadata
import hashlib
import json
from pathlib import Path
import platform

from mlx_lm import load

from .speculative import decode


DEFAULT_TARGET = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
DEFAULT_DRAFT = "mlx-community/Qwen3-0.6B-4bit"


def tokenizer_components(serialized):
    components = json.loads(serialized)

    def encoding_settings(value):
        if isinstance(value, dict):
            # Transformers may change ByteLevel offset bookkeeping on load.
            # trim_offsets affects character spans, not emitted token IDs.
            return {k: encoding_settings(v) for k, v in value.items()
                    if not (value.get("type") == "ByteLevel" and k == "trim_offsets")}
        if isinstance(value, list):
            return [encoding_settings(v) for v in value]
        return value

    components["pre_tokenizer"] = encoding_settings(components.get("pre_tokenizer"))
    if (components.get("decoder") or {}).get("type") == "ByteLevel":
        # ByteLevel's decoder only maps byte-alphabet tokens to UTF-8. Its
        # serialized pre-tokenization options are unused by decode().
        components["decoder"] = {"type": "ByteLevel"}
    return components


def validate_local_tokenizer(target, draft):
    """Raw training tokenizers inherit the target's chat template and stop IDs."""
    if target.get_vocab() != draft.get_vocab():
        raise ValueError("Target and local draft token-to-ID vocabularies differ")
    a = tokenizer_components(target.backend_tokenizer.to_str())
    b = tokenizer_components(draft.to_str())
    for key in ("model", "normalizer", "pre_tokenizer", "post_processor", "decoder", "added_tokens"):
        if a.get(key) != b.get(key):
            raise ValueError(f"Target and local draft tokenizer {key} differ")


def validate_tokenizers(target, draft):
    """Require equal token IDs and text encoding; chat formatting comes from target."""
    if target.get_vocab() != draft.get_vocab():
        raise ValueError("Target and draft token-to-ID vocabularies differ")
    for key in ("bos_token_id", "eos_token_id"):
        if getattr(target, key, None) != getattr(draft, key, None):
            raise ValueError(f"Target and draft {key} differ")
    # Padding/truncation configuration and chat templates need not match.
    a = tokenizer_components(target.backend_tokenizer.to_str())
    b = tokenizer_components(draft.backend_tokenizer.to_str())
    for key in ("model", "normalizer", "pre_tokenizer", "post_processor", "decoder", "added_tokens"):
        if a.get(key) != b.get(key):
            raise ValueError(f"Target and draft tokenizer {key} differ")


@dataclass
class ModelPair:
    target: object
    draft: object
    tokenizer: object
    metadata: dict
    context_limit: int


def load_pair(target_id=DEFAULT_TARGET, draft_id=DEFAULT_DRAFT, *,
              target_revision=None, draft_revision=None):
    """Load MLX checkpoints (downloads on first use), checking tokenizer identity."""
    target, tokenizer, target_config = load(target_id, revision=target_revision, return_config=True)
    local_path = Path(draft_id)
    local = local_path.is_file() or (local_path / "checkpoint.json").is_file()
    local_metadata = None
    if local:
        if draft_revision is not None:
            raise ValueError("Use an explicit checkpoint manifest path to select a local draft revision")
        from .local_draft import load_local_draft
        draft, draft_tokenizer, local_metadata = load_local_draft(local_path)
        draft_config = local_metadata["model_config"]
        validate_local_tokenizer(tokenizer, draft_tokenizer)
        if draft_config["vocab_size"] != target_config["vocab_size"]:
            raise ValueError("Local draft and target output vocabularies differ")
    else:
        draft, draft_tokenizer, draft_config = load(draft_id, revision=draft_revision, return_config=True)
        validate_tokenizers(tokenizer, draft_tokenizer)
    versions = {}
    for package in ("mlx", "mlx-lm", "transformers"):
        versions[package] = importlib.metadata.version(package)
    metadata = {
        "target": str(target_id), "draft": str(draft_id),
        "target_revision": target_revision, "draft_revision": draft_revision,
        "target_config": target_config, "draft_config": draft_config,
        "versions": versions, "platform": platform.platform(), "decoding": "greedy",
        "tokenizer_sha256": hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
        "local_draft": local_metadata,
    }
    limits = [c.get("max_position_embeddings", c.get("context_length")) for c in (target_config, draft_config)
              if c.get("max_position_embeddings", c.get("context_length"))]
    if not limits:
        raise ValueError("Set an explicit context limit for this model pair")
    return ModelPair(target, draft, tokenizer, metadata, min(limits))


class Dialog:
    def __init__(self, pair: ModelPair, *, system="You are a helpful, concise assistant.",
                 draft_tokens=4, max_new_tokens=256):
        self.pair = pair
        self.messages = [{"role": "system", "content": system}] if system else []
        self.records = []
        self.draft_tokens = draft_tokens
        self.max_new_tokens = max_new_tokens

    def prompt_ids(self, messages):
        # Qwen3's target template controls all formatting. Disable reasoning mode
        # where supported so dialog responses are short and comparable.
        ids = self.pair.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
        )
        if len(ids) + self.max_new_tokens > self.pair.context_limit:
            raise ValueError("Prompt + generation budget exceeds the pair's context limit; "
                             "start a new dialog or reduce the generation budget")
        return list(ids)

    def run_prompt(self, prompt_ids, *, speculative=True, draft_tokens=None):
        if len(prompt_ids) + self.max_new_tokens > self.pair.context_limit:
            raise ValueError("Prompt + generation budget exceeds the pair's context limit")
        return decode(
            self.pair.target, prompt_ids,
            draft_model=self.pair.draft if speculative else None,
            draft_tokens=self.draft_tokens if draft_tokens is None else draft_tokens,
            max_new_tokens=self.max_new_tokens,
            eos_token_ids=self.pair.tokenizer.eos_token_ids,
        )

    def ask(self, text: str, *, speculative=True) -> str:
        messages = self.messages + [{"role": "user", "content": text}]
        prompt = self.prompt_ids(messages)
        result = self.run_prompt(prompt, speculative=speculative)
        answer = self.pair.tokenizer.decode(result.token_ids, skip_special_tokens=True)
        self.messages = messages + [{"role": "assistant", "content": answer}]
        self.records.append({"turn": len(self.records) + 1, "messages": messages,
                             "prompt_ids": prompt, "answer": answer,
                             "mode": "speculative" if speculative else "target_only",
                             "draft_tokens": self.draft_tokens, **result.to_dict()})
        return answer

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"metadata": self.pair.metadata,
                                    "messages": self.messages, "turns": self.records},
                                   ensure_ascii=False, indent=2) + "\n")
        return path

    def export_teacher_tokens(self, path):
        """Save target-greedy trajectories for a future draft-distillation experiment.

        The completion mask is the suffix after len(prompt_ids). Tokenizer/model
        identity is stored alongside tokens. This exports data only; no training.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as stream:
            for record in self.records:
                stream.write(json.dumps({"prompt_ids": record["prompt_ids"],
                                         "completion_ids": record["token_ids"],
                                         "metadata": self.pair.metadata},
                                        ensure_ascii=False) + "\n")
        return path


def compare_prompt(dialog: Dialog, prompt_ids, *, draft_lengths=(2, 4, 8), repeats=3):
    """Matched-prompt speed/accuracy comparison; cache prefill is fresh in every run.

    Warm up both execution paths first. Alternate order each repetition to reduce
    order/thermal bias. Keep mismatches visible alongside timing measurements.
    """
    if repeats < 1 or not draft_lengths or any(k < 1 for k in draft_lengths):
        raise ValueError("Use positive repeats and draft lengths")
    dialog.run_prompt(prompt_ids, speculative=False)
    for k in draft_lengths:
        dialog.run_prompt(prompt_ids, draft_tokens=k)
    rows = []
    for repeat in range(repeats):
        modes = [0, *draft_lengths]
        if repeat % 2:
            modes.reverse()
        results = {k: dialog.run_prompt(prompt_ids, speculative=k != 0,
                                       draft_tokens=k or 1) for k in modes}
        baseline = results[0]
        for k, result in results.items():
            rows.append({"repeat": repeat, "draft_tokens": k,
                         "matches_target": result.token_ids == baseline.token_ids,
                         "decode_speedup": baseline.decode_seconds / result.decode_seconds,
                         "total_speedup": (baseline.prefill_seconds + baseline.decode_seconds)
                         / (result.prefill_seconds + result.decode_seconds),
                         **result.to_dict()})
    return rows


def compare_model_speeds(pair: ModelPair, prompt_ids, *, new_tokens=128, repeats=3):
    """Time target and draft independently using equal token counts and fresh caches.

    Both models start from identical prompt IDs and then generate their own greedy
    continuations. Ignore EOS to keep the workload fixed. Each token uses the same
    synchronized decode path used by the speculative loop. This measures standalone
    single-token cost; target block verification has a different cost.
    """
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if type(new_tokens) is not int or new_tokens < 1:
        raise ValueError("new_tokens must be a positive integer")
    prompt_ids = list(prompt_ids)
    if len(prompt_ids) + new_tokens > pair.context_limit:
        raise ValueError("Prompt + generation budget exceeds the pair's context limit")
    models = {"target": pair.target, "draft": pair.draft}

    def run(role):
        return decode(models[role], prompt_ids, max_new_tokens=new_tokens, eos_token_ids=())

    for role in models:
        run(role)  # Warm up both models before collecting timing measurements.
    rows = []
    for repeat in range(repeats):
        order = ("target", "draft") if repeat % 2 == 0 else ("draft", "target")
        results = {role: run(role) for role in order}
        for role, result in results.items():
            rows.append({"model": role, "repeat": repeat,
                         "milliseconds_per_token": 1000 * result.decode_seconds / new_tokens,
                         "decode_speedup_vs_target": results["target"].decode_seconds / result.decode_seconds,
                         **result.summary()})
    return rows
