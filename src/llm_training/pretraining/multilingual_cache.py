"""Prepare languages sequentially, then interleave their local document streams."""

from contextlib import ExitStack
import gc
from itertools import islice
import json
import math
from pathlib import Path
import random
import resource
import struct
import sys
import time

import numpy as np


def token_budgets(total, sources):
    weights = [s["weight"] for s in sources]
    if not sources or any(isinstance(w, bool) or not isinstance(w, (int, float))
                          or not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError("Every source needs a positive finite token weight")
    exact = [total * w / sum(weights) for w in weights]
    counts = [math.floor(x) for x in exact]
    order = sorted(range(len(counts)), key=lambda i: exact[i] - counts[i], reverse=True)
    for i in order[:total - sum(counts)]:
        counts[i] += 1
    return counts


def resolve_sources(sources):
    from huggingface_hub import HfApi
    api = HfApi()
    revisions = {}
    resolved = []
    for source in sources:
        key = source["dataset_id"], source.get("revision")
        if key not in revisions:
            revisions[key] = api.dataset_info(key[0], revision=key[1]).sha
        resolved.append({**source, "revision": revisions[key]})
    return resolved


def source_texts(source, data, split):
    """Use official split separation, or reserve a common stream prefix for validation."""
    from llm_training.tokenization.data import iter_dataset_texts
    train_split = source.get("train_split", data["train_split"])
    val_split = source.get("val_split", data["val_split"])
    holdout = source.get("holdout_documents", 0)
    if type(holdout) is not int or holdout < 0:
        raise ValueError("holdout_documents must be a nonnegative integer")
    if (train_split == val_split) != bool(holdout):
        raise ValueError("Same-split sources require holdout_documents; separate splits use zero")
    limit = data[f"{split}_documents"]
    if split == "train":
        limit += holdout
    elif holdout:
        limit = holdout
    stream = iter_dataset_texts(
        dataset_id=source["dataset_id"], subset=source["subset"],
        revision=source.get("revision"), split=train_split if split == "train" else val_split,
        num_documents=limit, seed=data.get("seed", 42),
        shuffle_buffer_size=data.get("shuffle_buffer_size", 1000),
        text_column=source.get("text_column", "text"),
        parquet_batch_size=data.get("parquet_batch_size", 64),
        parquet_low_memory=True,
    )
    try:
        if split == "train" and holdout:
            # Count nonblank documents consistently with iter_dataset_texts.
            for _ in range(holdout):
                if next(stream, None) is None:
                    raise ValueError(f"Source {source['name']} ended inside the validation holdout")
        yield from stream
    finally:
        close = getattr(stream, "close", None)
        if close is not None:
            close()


def encoded_documents(texts, tokenizer, eos_id, batch_size):
    try:
        while batch := list(islice(texts, batch_size)):
            for encoded in tokenizer.encode_batch(batch, add_special_tokens=False):
                yield encoded.ids + [eos_id]
    finally:
        texts.close()


def peak_memory_gib():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / (2**30 if sys.platform == "darwin" else 2**20)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def prepare_language(directory, source, data, split, budget, tokenizer, eos_id, batch_size):
    """One live remote reader. Completed language files are restart checkpoints."""
    directory.mkdir(parents=True, exist_ok=True)
    name = source["name"]
    tokens_path = directory / f"{name}.tokens.bin"
    lengths_path = directory / f"{name}.lengths.bin"
    metadata_path = directory / f"{name}.json"
    if metadata_path.exists():
        stats = json.loads(metadata_path.read_text())
        if (stats["tokens"] != budget or tokens_path.stat().st_size != budget * 4
                or lengths_path.stat().st_size != stats["documents"] * 4):
            raise ValueError(f"Invalid prepared language files: {split}/{name}")
        print(f"Reusing prepared {split}/{name}: {budget:,} tokens", flush=True)
        return stats
    if tokens_path.exists():
        print(f"Restarting unfinished {split}/{name}; completed languages are retained", flush=True)
    stats = {"name": name, "tokens": 0, "documents": 0, "last_document_truncated": False}
    stream = encoded_documents(source_texts(source, data, split), tokenizer, eos_id, batch_size)
    last_report = time.monotonic()
    print(f"Preparing {split}/{name}: {budget:,} tokens; peak RSS {peak_memory_gib():.2f} GiB", flush=True)
    try:
        with tokens_path.open("wb") as tokens_file, lengths_path.open("wb") as lengths_file:
            for ids in stream:
                count = min(len(ids), budget - stats["tokens"])
                np.asarray(ids[:count], dtype="<u4").tofile(tokens_file)
                lengths_file.write(struct.pack("<I", count))
                stats["tokens"] += count
                stats["documents"] += 1
                stats["last_document_truncated"] = count < len(ids)
                if time.monotonic() - last_report >= 5:
                    print(f"{split}/{name}: {stats['tokens']:,}/{budget:,} tokens "
                          f"({stats['tokens'] / budget:.1%}); peak RSS {peak_memory_gib():.2f} GiB", flush=True)
                    last_report = time.monotonic()
                if stats["tokens"] == budget:
                    break
    finally:
        stream.close()
        gc.collect()
        # Return unused Arrow buffers between languages, including after failure.
        import pyarrow as pa
        pa.default_memory_pool().release_unused()
    if stats["tokens"] != budget:
        raise ValueError(f"Source {name} exhausted before its {split} token quota; "
                         "increase document limits or choose another source")
    write_json(metadata_path, stats)  # Publish only after both files are closed.
    print(f"{split}/{name}: saved {budget:,} tokens; peak RSS {peak_memory_gib():.2f} GiB", flush=True)
    return stats


def mix_languages(directory, output_path, stats, seed):
    """Copy whole documents from local language files with a fixed-size copy buffer."""
    rng = random.Random(seed)
    budgets = [s["tokens"] for s in stats]
    written = [0] * len(stats)
    documents = [0] * len(stats)
    last_report = time.monotonic()
    total = sum(budgets)
    print(f"Mixing {output_path.stem}: {total:,} tokens from local files", flush=True)
    with ExitStack() as stack:
        tokens = [stack.enter_context((directory / f"{s['name']}.tokens.bin").open("rb")) for s in stats]
        lengths = [stack.enter_context((directory / f"{s['name']}.lengths.bin").open("rb")) for s in stats]
        output = stack.enter_context(output_path.open("wb"))
        while any(w < b for w, b in zip(written, budgets)):
            active = [i for i in range(len(stats)) if written[i] < budgets[i]]
            index = min(active, key=lambda i: (written[i] / budgets[i], rng.random()))
            packed = lengths[index].read(4)
            if len(packed) != 4:
                raise ValueError("Truncated document-length file")
            count, = struct.unpack("<I", packed)
            if count < 1 or count > budgets[index] - written[index]:
                raise ValueError("Invalid document length in prepared language file")
            remaining = count * 4
            while remaining:
                chunk = tokens[index].read(min(remaining, 256 * 1024))
                if not chunk:
                    raise ValueError("Truncated prepared token file")
                output.write(chunk)
                remaining -= len(chunk)
            written[index] += count
            documents[index] += 1
            if time.monotonic() - last_report >= 5:
                done = sum(written)
                print(f"Mixing {output_path.stem}: {done:,}/{total:,} tokens "
                      f"({done / total:.1%}); peak RSS {peak_memory_gib():.2f} GiB", flush=True)
                last_report = time.monotonic()
        if documents != [s["documents"] for s in stats]:
            raise ValueError("Prepared document counts differ from metadata")
    return {"tokens": total, "documents": sum(documents), "sources": stats,
            "last_document_truncated": any(s["last_document_truncated"] for s in stats)}


def prepare_multilingual_cache(directory: Path, data: dict, tokenizer_path: Path,
                               eos_token: str, train_tokens: int):
    from tokenizers import Tokenizer
    from .token_cache import cache_identity, open_cache

    sources = data["sources"]
    names = [s["name"] for s in sources]
    if (len(set(names)) != len(names)
            or any(not name or Path(name).name != name or name in (".", "..") for name in names)):
        raise ValueError("Source names must be unique simple filenames")
    val_tokens = data["val_tokens"]
    batch_size = data.get("tokenize_batch_size", 8)
    if any(type(n) is not int or n < 2 for n in (train_tokens, val_tokens)):
        raise ValueError("Train and validation token budgets must be integers >= 2")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("tokenize_batch_size must be positive")
    budgets = {split: token_budgets(n, sources)
               for split, n in (("train", train_tokens), ("val", val_tokens))}
    if any(n < 1 for counts in budgets.values() for n in counts):
        raise ValueError("Increase the token budgets so every source receives tokens")
    identity = cache_identity(data, tokenizer_path, eos_token)
    if (directory / "manifest.json").exists():
        train, val, _ = open_cache(directory, identity)
        if train.size != train_tokens or val.size != val_tokens:
            raise ValueError("Existing multilingual cache has a different token budget")
        print(f"Reusing token cache: {directory}", flush=True)
        return
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    eos_id = tokenizer.token_to_id(eos_token)
    if eos_id is None:
        raise ValueError(f"Tokenizer has no EOS token {eos_token!r}")
    for source in sources:
        same = source.get("train_split", data["train_split"]) == source.get("val_split", data["val_split"])
        holdout = source.get("holdout_documents", 0)
        if type(holdout) is not int or holdout < 0 or same != bool(holdout):
            raise ValueError("Use separate splits or a positive holdout_documents for the same split")
    state_path = directory / "build.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if (state["identity"] != identity or state["budgets"] != budgets or state.get("layout_version") != 2):
            raise ValueError("Incomplete build settings differ; choose a new cache directory")
        sources = state["resolved_sources"]  # Keep the original dataset revisions on restart.
    else:
        if directory.exists():
            raise FileExistsError(f"Unrecognized incomplete cache exists; preserve it and choose a new directory: {directory}")
        sources = resolve_sources(sources)
        directory.mkdir(parents=True)
        state = {"layout_version": 2, "identity": identity, "budgets": budgets,
                 "resolved_sources": sources, "completed_splits": {}}
        write_json(state_path, state)
    parts = directory / "languages"
    for split in ("train", "val"):
        if split in state["completed_splits"]:
            expected = sum(budgets[split]) * 4
            if (directory / f"{split}.bin").stat().st_size != expected:
                raise ValueError(f"Completed {split} file size differs from build state")
            continue
        stats = [prepare_language(parts / split, source, data, split, budget,
                                  tokenizer, eos_id, batch_size)
                 for source, budget in zip(sources, budgets[split])]
        state["completed_splits"][split] = mix_languages(
            parts / split, directory / f"{split}.bin", stats,
            data.get("seed", 42) + (split == "val"))
        write_json(state_path, state)
    manifest = {"identity": identity, "resolved_sources": sources, **state["completed_splits"]}
    write_json(directory / "manifest.json", manifest)
    # Completed cache no longer needs staging files. Delete only known generated
    # filenames after the final manifest is published; retain build provenance.
    for split in ("train", "val"):
        for name in names:
            for suffix in ("tokens.bin", "lengths.bin", "json"):
                (parts / split / f"{name}.{suffix}").unlink()
        (parts / split).rmdir()
    parts.rmdir()
