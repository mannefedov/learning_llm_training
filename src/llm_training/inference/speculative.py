"""Greedy speculative decoding with explicit proposal accounting and KV rollback.

Models follow MLX-LM's model(tokens[batch, time], cache=...) interface.
Every request starts with fresh caches; only weights persist between dialog turns.
"""

from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Callable

import mlx.core as mx
from mlx_lm.models.cache import (
    can_trim_prompt_cache,
    make_prompt_cache,
    trim_prompt_cache,
)


@dataclass
class RoundStats:
    context_tokens: int
    proposed: int
    accepted: int
    compared: int
    emitted: int
    seconds: float


@dataclass
class DecodeResult:
    token_ids: list[int]
    rounds: list[RoundStats]
    prompt_tokens: int
    prefill_seconds: float
    decode_seconds: float
    first_token_seconds: float
    target_calls: int
    draft_calls: int
    stopped_on_eos: bool

    @property
    def acceptance(self) -> float | None:
        proposed = sum(r.proposed for r in self.rounds)
        return sum(r.accepted for r in self.rounds) / proposed if proposed else None

    @property
    def tokens_per_second(self) -> float:
        return len(self.token_ids) / self.decode_seconds if self.decode_seconds else 0.0

    def summary(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": len(self.token_ids),  # Includes EOS if generated.
            "proposed": sum(r.proposed for r in self.rounds),
            "accepted": sum(r.accepted for r in self.rounds),
            "acceptance": self.acceptance,
            "tokens_per_second": self.tokens_per_second,
            "prefill_seconds": self.prefill_seconds,
            "decode_seconds": self.decode_seconds,
            "total_seconds": self.prefill_seconds + self.decode_seconds,
            "first_token_seconds": self.first_token_seconds,
            "target_calls": self.target_calls,
            "draft_calls": self.draft_calls,
            "stopped_on_eos": self.stopped_on_eos,
        }

    def to_dict(self) -> dict:
        return {**self.summary(), "token_ids": self.token_ids,
                "rounds": [asdict(r) for r in self.rounds]}


def _forward(model, cache, tokens):
    logits = model(mx.array(tokens, dtype=mx.uint32)[None], cache=cache)
    # Synchronize before timing or inspecting decisions; MLX evaluates lazily.
    mx.eval(logits)
    return logits[0]


def _prefill(model, cache, prompt, chunk_size):
    # Leave the final prompt token pending for the first decode round.
    for start in range(0, len(prompt) - 1, chunk_size):
        _forward(model, cache, prompt[start:min(start + chunk_size, len(prompt) - 1)])


def decode(
    model,
    prompt: list[int],
    *,
    draft_model=None,
    draft_tokens: int = 4,
    max_new_tokens: int = 256,
    eos_token_ids=(),
    prefill_chunk_size: int = 512,
    on_round: Callable[[RoundStats], None] | None = None,
) -> DecodeResult:
    """Produce target-greedy output, optionally verifying a smaller model's drafts.

    Acceptance = consumed accepted draft tokens / ALL generated proposals.
    Proposed tokens after a rejection (and unused proposals after EOS) remain in
    the denominator. This differs from the fraction of output tokens from drafts.
    Target and draft must share token IDs; use load_pair to validate tokenizers.
    Finite precision can affect near-tied argmaxes across different forward shapes;
    compare actual outputs with target-only decode before interpreting speedups.
    """
    prompt = list(prompt)
    if not prompt or any(type(t) is not int or t < 0 for t in prompt):
        raise ValueError("prompt must contain nonnegative integer token IDs")
    for name, value in (("draft_tokens", draft_tokens), ("max_new_tokens", max_new_tokens),
                        ("prefill_chunk_size", prefill_chunk_size)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    eos = set(eos_token_ids)
    start = perf_counter()
    target_cache = make_prompt_cache(model)
    draft_cache = make_prompt_cache(draft_model) if draft_model is not None else None
    if draft_model is not None:
        if not can_trim_prompt_cache(target_cache) or not can_trim_prompt_cache(draft_cache):
            raise ValueError("Speculation requires trimmable KV caches for both models; "
                             "recurrent hybrid caches need a separate rollback implementation.")
    _prefill(model, target_cache, prompt, prefill_chunk_size)
    if draft_model is not None:
        _prefill(draft_model, draft_cache, prompt, prefill_chunk_size)
    prefill_seconds = perf_counter() - start
    decode_start = perf_counter()
    generated, rounds = [], []
    pending = [prompt[-1]]
    draft_pending = pending
    target_calls = draft_calls = 0
    first_token_seconds = 0.0
    stopped = False

    while len(generated) < max_new_tokens:
        round_start = perf_counter()
        context = len(prompt) + len(generated)
        remaining = max_new_tokens - len(generated)
        proposals = []
        if draft_model is not None:
            draft_input = draft_pending
            for _ in range(min(draft_tokens, remaining)):
                prediction = _forward(draft_model, draft_cache, draft_input)[-1].argmax().item()
                proposals.append(prediction)
                draft_input = [prediction]
                draft_calls += 1

        # One causal target forward verifies the block and predicts a bonus token.
        logits = _forward(model, target_cache, pending + proposals)
        predictions = logits.argmax(axis=-1).tolist()
        target_calls += 1
        if len(predictions) != len(proposals) + 1:
            raise ValueError("The model must return one logit vector per input token")
        if not first_token_seconds:
            first_token_seconds = perf_counter() - start

        accepted = compared = 0
        output = []
        for candidate, prediction in zip(proposals, predictions):
            compared += 1
            if candidate != prediction:
                break
            output.append(candidate)
            accepted += 1
            if candidate in eos:
                stopped = True
                break
        if not stopped and len(output) < remaining:
            # First mismatch: target correction. All matched: target bonus.
            output.append(predictions[accepted])
            stopped = output[-1] in eos
        generated.extend(output)
        stats = RoundStats(context, len(proposals), accepted, compared,
                           len(output), perf_counter() - round_start)
        rounds.append(stats)
        if on_round is not None:
            on_round(stats)
        if stopped or len(generated) == max_new_tokens:
            break
        if draft_model is not None:
            # Keep KV entries through the accepted prefix. The correction/bonus
            # is pending until the next round. The draft's final proposal has
            # not entered its cache yet, so all-accepted rounds carry two tokens.
            trim_prompt_cache(target_cache, len(proposals) - accepted)
            trim_prompt_cache(draft_cache, max(len(proposals) - accepted - 1, 0))
            draft_pending = ([proposals[-1], output[-1]]
                             if accepted == len(proposals) else [output[-1]])
        pending = [output[-1]]

    return DecodeResult(generated, rounds, len(prompt), prefill_seconds,
                        perf_counter() - decode_start, first_token_seconds,
                        target_calls, draft_calls, stopped)
