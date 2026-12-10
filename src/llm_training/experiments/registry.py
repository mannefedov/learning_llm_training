"""SQLite experiment summaries, independent of disposable run artifacts.

No framework or model imports: backfilling never loads weights or uses the GPU.
CSV rows are reduced to one run summary and sparse token-budget milestones.
"""

import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import struct
from statistics import median

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

DEFAULT_DB = Path(__file__).resolve().parents[3] / "experiments/registry.sqlite3"
MILESTONE_TOKENS = 100_000_000


def config_identity(config):
    return digest({k: v for k, v in config.items() if k not in ("description", "output")})


def find_description(directory, metadata, checkpoint):
    if metadata.get("description"):
        return metadata["description"], "metadata"
    config = checkpoint.get("config", {})
    path = directory / "config.toml"
    if path.is_file():
        config = tomllib.loads(path.read_text())
    if config.get("description"):
        return config["description"].strip(), "saved_config"
    if config:
        # Backfill only when all saved settings match a described repository
        # config. Record provenance; never infer intent from a similar filename.
        matches = []
        for candidate in (DEFAULT_DB.parent.parent / "configs/pretraining").glob("*.toml"):
            described = tomllib.loads(candidate.read_text())
            if described.get("description") and config_identity(described) == config_identity(config):
                matches.append((described["description"].strip(), str(candidate.relative_to(DEFAULT_DB.parent.parent))))
        if len(matches) == 1:
            return matches[0]
    return None, None


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def has_checkpoint(directory):
    checkpoint = read_json(directory / "checkpoint.json")
    return bool((checkpoint.get("model") and (directory / checkpoint["model"]).is_file())
                or (directory / "checkpoint.pt").is_file())


def tokens_per_update(metadata):
    m, t = metadata.get("model_config", {}), metadata.get("training_config", {})
    return (metadata.get("tokens_per_update") or
            t.get("batch_size", 0) * t.get("gradient_accumulation_steps", 1) * m.get("context_length", 0))


def stored_parameter_count(path):
    """Read only the safetensors JSON header, without materializing weight arrays."""
    if path.suffix != ".safetensors" or not path.is_file():
        return None
    with path.open("rb") as file:
        size = struct.unpack("<Q", file.read(8))[0]
        if size > 64 * 1024 * 1024:
            raise ValueError("Invalid safetensors header size")
        header = json.loads(file.read(size))
    return sum(math.prod(value["shape"]) for key, value in header.items() if key != "__metadata__")


def token_origin(metadata, checkpoint, visited=()):
    """Return historical targets before this invocation, respecting batch changes."""
    start = metadata.get("start_step", 0)
    tpu = tokens_per_update(metadata)
    if metadata.get("tokens_before_start") is not None:
        return metadata["tokens_before_start"], "explicit"
    if "tokens_processed_total" in checkpoint:
        return checkpoint["tokens_processed_total"] - (checkpoint["step"] - start) * tpu, "checkpoint_total"
    if start == 0:
        return 0, "from_scratch"
    parent = metadata.get("resumed_from")
    if parent and parent not in visited:
        path = Path(parent)
        path = path / "checkpoint.json" if path.is_dir() else path
        previous = read_json(path)
        if previous.get("step") == start:
            if "tokens_processed_total" in previous:
                return previous["tokens_processed_total"], "resume_lineage"
            parent_metadata = read_json(path.parent / "metadata.json") or previous
            parent_metadata.setdefault("model_config", previous.get("model_config", {}))
            parent_metadata.setdefault("training_config", previous.get("training_config", {}))
            base, parent_kind = token_origin(parent_metadata, {}, (*visited, parent))
            return (base + (start - parent_metadata.get("start_step", 0))
                    * tokens_per_update(parent_metadata)), ("resume_lineage" if "estimate" not in parent_kind
                                                           else "legacy_fixed_batch_estimate")
    return start * tpu, "legacy_fixed_batch_estimate"


def summary(directory, metadata=None):
    directory = Path(directory).resolve()
    metadata = dict(metadata if metadata is not None else read_json(directory / "metadata.json"))
    checkpoint = read_json(directory / "checkpoint.json")
    if not metadata:
        metadata = dict(checkpoint)
        metadata.update(data_config=checkpoint.get("config", {}).get("data", {}), status="unknown")
    if not metadata.get("model_config"):
        raise ValueError(f"No model configuration in {directory}")
    model, training = metadata.get("model_config", {}), metadata.get("training_config", {})
    description, description_source = find_description(directory, metadata, checkpoint)
    tpu = tokens_per_update(metadata)
    base, origin_kind = token_origin(metadata, checkpoint)
    start = metadata.get("start_step", 0)
    rows = []
    metrics_path = directory / "metrics.csv"
    if metrics_path.exists():
        with metrics_path.open(newline="") as file:
            for row in csv.DictReader(file):
                if any(row.get(key) is None for key in ("step", "train_loss", "val_loss")):
                    continue
                step = number(row.get("step"))
                if step is None:
                    continue  # Ignore an incomplete final CSV row from an active run.
                local_tokens = number(row.get("tokens_processed"))
                local_tokens = (step - start) * tpu if local_tokens is None else local_tokens
                rows.append({"step": int(step), "tokens": int(base + local_tokens),
                             "local_tokens": int(local_tokens),
                             "elapsed": number(row.get("elapsed_seconds")),
                             "train_loss": number(row.get("train_loss")),
                             "val_loss": number(row.get("val_loss"))})
    rates = []
    for previous, current in zip(rows, rows[1:]):
        if previous["elapsed"] is not None and current["elapsed"] is not None:
            dt, dn = current["elapsed"] - previous["elapsed"], current["tokens"] - previous["tokens"]
            # Skip initialization/step-one timings; rates include eval/sampling/checkpoint overhead.
            if dt > 0 and dn > 0 and current["step"] > start + 1:
                rates.append(dn / dt)
    evaluated = [r for r in rows if r["val_loss"] is not None]
    last = rows[-1] if rows else {}
    last_eval = evaluated[-1] if evaluated else {}
    cache = metadata.get("token_cache", {})
    validation_path = Path(cache.get("directory", "")) / "val.bin"
    tokenizer_hash = metadata.get("tokenizer_sha256") or cache.get("identity", {}).get("tokenizer_sha256")
    validation_data = {"tokenizer": tokenizer_hash, "data": metadata.get("data_config"), "val": cache.get("val")}
    # Persist a stable comparability key even when the corpus has been removed.
    validation_kind = "config"
    if validation_path.is_file():
        h = hashlib.sha256()
        with validation_path.open("rb") as file:
            while block := file.read(1024 * 1024):
                h.update(block)
        validation_data = {"tokenizer": tokenizer_hash, "val_tokens_sha256": h.hexdigest()}
        validation_kind = "token_bytes"
    name = metadata.get("run_name", directory.name)
    run_id = metadata.get("registry_id") or digest({
        "name": name, "started_at": metadata.get("started_at"), "model": model,
        "training": training, "start_step": start,
        "fallback_path": str(directory) if not metadata.get("started_at") else None,
    })
    elapsed, local = last.get("elapsed"), last.get("local_tokens")
    result = {
        "run_id": run_id, "name": name, "status": metadata.get("status", "unknown"),
        "description": description, "description_source": description_source,
        "backend": metadata.get("backend", "torch" if "torch" in metadata.get("library_versions", {}) else "unknown"),
        "parameter_count": (metadata.get("parameter_count") or
                            stored_parameter_count(directory / checkpoint.get("model", "missing"))),
        "d_model": model.get("d_model"), "n_layers": model.get("n_layers"),
        "n_heads": model.get("n_heads"), "context_length": model.get("context_length"),
        "vocab_size": model.get("vocab_size"),
        "attention_architecture": model.get("attention_architecture", "mha"),
        "attention_backend": model.get("attention_backend", "reference"),
        "loop_repeats": model.get("loop_repeats", 1), "num_experts": model.get("num_experts", 0),
        "tokenizer_sha256": tokenizer_hash,
        "validation_id": digest(validation_data), "validation_identity_kind": validation_kind,
        "total_tokens": last.get("tokens", checkpoint.get("tokens_processed_total", base +
                                (checkpoint.get("step", start) - start) * tpu)),
        "tokens_origin": origin_kind, "start_step": start,
        "last_step": last.get("step", checkpoint.get("step")),
        "final_val_loss": last_eval.get("val_loss"), "final_loss_tokens": last_eval.get("tokens"),
        "best_val_loss": min((r["val_loss"] for r in evaluated), default=None),
        "wall_tokens_per_second": local / elapsed if local and elapsed and elapsed > 0 else None,
        "median_interval_tokens_per_second": median(rates) if rates else None,
        "throughput_intervals": len(rates), "tokens_per_update": tpu,
        "elapsed_seconds": elapsed, "started_at": metadata.get("started_at"),
        "finished_at": metadata.get("finished_at"), "resumed_from": metadata.get("resumed_from"),
        "git_commit": metadata.get("git_commit"), "platform": metadata.get("platform"),
        "device": metadata.get("device"), "artifact_path": str(directory),
        "artifacts_present": 1, "checkpoint_present": int(has_checkpoint(directory)),
        "model_config_json": json.dumps(model, sort_keys=True),
        "training_config_json": json.dumps(training, sort_keys=True),
        "data_config_json": json.dumps(metadata.get("data_config", {}), sort_keys=True),
        "environment_json": json.dumps({k: metadata.get(k) for k in (
            "library_versions", "hardware", "generation_config", "statistics_config", "checkpoint_config", "monitoring_config", "git_dirty")}, sort_keys=True),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    milestones = []
    if evaluated:
        first = evaluated[0]["tokens"]
        boundary = max(MILESTONE_TOKENS, ((first + MILESTONE_TOKENS - 1) // MILESTONE_TOKENS) * MILESTONE_TOKENS)
        for row in evaluated:
            while boundary <= row["tokens"]:
                milestones.append({"run_id": run_id, "target_tokens": boundary,
                                   "actual_tokens": row["tokens"], "step": row["step"],
                                   "train_loss": row["train_loss"], "val_loss": row["val_loss"],
                                   "offset_tokens": row["tokens"] - boundary})
                boundary += MILESTONE_TOKENS
    return result, milestones


INTEGER_FIELDS = {"parameter_count", "d_model", "n_layers", "n_heads", "context_length", "vocab_size",
                  "loop_repeats", "num_experts", "total_tokens", "start_step", "last_step", "final_loss_tokens",
                  "throughput_intervals", "tokens_per_update", "artifacts_present", "checkpoint_present"}
REAL_FIELDS = {"final_val_loss", "best_val_loss", "wall_tokens_per_second", "median_interval_tokens_per_second", "elapsed_seconds"}


class Registry:
    def __init__(self, path=DEFAULT_DB):
        self.path = Path(path)
        existed = self.path.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path, timeout=5)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys=ON")
        self.connection.execute("""CREATE TABLE IF NOT EXISTS milestones (
            run_id TEXT, target_tokens INTEGER, actual_tokens INTEGER, step INTEGER,
            train_loss REAL, val_loss REAL, offset_tokens INTEGER,
            PRIMARY KEY (run_id, target_tokens))""")
        self.connection.execute("""CREATE TABLE IF NOT EXISTS inference_benchmarks (
            benchmark_id TEXT PRIMARY KEY, run_id TEXT, measured_at TEXT,
            target TEXT, draft_weights TEXT, checkpoint_step INTEGER,
            training_tokens INTEGER, parameter_count INTEGER, prompt_tokens INTEGER,
            output_tokens INTEGER, draft_tokens INTEGER, acceptance REAL,
            decode_speedup REAL, matches_target INTEGER, target_tok_s REAL,
            draft_tok_s REAL, repeats INTEGER, metadata_json TEXT)""")
        if self.connection.execute("SELECT 1 FROM sqlite_master WHERE name='runs'").fetchone():
            columns = {row[1] for row in self.connection.execute("PRAGMA table_info(runs)")}
            for name in ("description", "description_source"):
                if name not in columns:
                    self.connection.execute(f"ALTER TABLE runs ADD COLUMN {name} TEXT")
            self.connection.commit()
        if not existed and self.path.with_suffix(".json").exists():
            self.restore(self.path.with_suffix(".json"))

    def close(self):
        self.connection.close()

    def sync_run(self, directory, metadata=None):
        row, milestones = summary(directory, metadata)
        self.upsert(row, milestones)
        return row["run_id"]

    def upsert(self, row, milestones):
        row = dict(row)
        row.setdefault("description", None)
        row.setdefault("description_source", None)
        if not row or any(not key.isidentifier() for key in row):
            raise ValueError("Invalid run summary fields")
        columns = ", ".join(f"{key} {'INTEGER' if key in INTEGER_FIELDS else 'REAL' if key in REAL_FIELDS else 'TEXT'}"
                            + (" PRIMARY KEY" if key == "run_id" else "") for key in row)
        self.connection.execute(f"CREATE TABLE IF NOT EXISTS runs ({columns})")
        previous = self.connection.execute("SELECT * FROM runs WHERE run_id=?", (row["run_id"],)).fetchone()
        if previous and not row["description"]:
            row["description"] = previous["description"]
            row["description_source"] = previous["description_source"]
        if (previous and previous["validation_identity_kind"] == "token_bytes"
                and row["validation_identity_kind"] == "config"
                and previous["data_config_json"] == row["data_config_json"]
                and previous["tokenizer_sha256"] == row["tokenizer_sha256"]):
            row["validation_id"] = previous["validation_id"]
            row["validation_identity_kind"] = previous["validation_identity_kind"]
        with self.connection:
            keys = ", ".join(row)
            updates = ", ".join(f"{key}=excluded.{key}" for key in row if key != "run_id")
            self.connection.execute(f"INSERT INTO runs ({keys}) VALUES ({','.join('?' for _ in row)}) "
                                    f"ON CONFLICT(run_id) DO UPDATE SET {updates}", list(row.values()))
            self.connection.execute("DELETE FROM milestones WHERE run_id=?", (row["run_id"],))
            self.connection.executemany("INSERT INTO milestones VALUES (:run_id,:target_tokens,:actual_tokens,:step,:train_loss,:val_loss,:offset_tokens)", milestones)

    def restore(self, path):
        snapshot = read_json(Path(path))
        if snapshot.get("schema_version") != 1:
            raise ValueError("Unsupported registry snapshot version")
        for row in snapshot["runs"]:
            self.upsert(row, [m for m in snapshot["milestones"] if m["run_id"] == row["run_id"]])
        for row in snapshot.get("inference_benchmarks", []):
            self.record_inference(row)

    def record_inference(self, row):
        columns = [c[1] for c in self.connection.execute("PRAGMA table_info(inference_benchmarks)")]
        if set(row) != set(columns):
            raise ValueError("Inference benchmark fields differ from the registry schema")
        with self.connection:
            self.connection.execute(
                f"INSERT OR IGNORE INTO inference_benchmarks VALUES ({','.join('?' for _ in columns)})",
                [row[c] for c in columns])

    def refresh_presence(self):
        if not self.connection.execute("SELECT 1 FROM sqlite_master WHERE name='runs'").fetchone():
            return
        with self.connection:
            for row in self.connection.execute("SELECT run_id,artifact_path FROM runs").fetchall():
                path = Path(row["artifact_path"])
                self.connection.execute("UPDATE runs SET artifacts_present=?,checkpoint_present=? WHERE run_id=?",
                                        (int(path.is_dir()), int(has_checkpoint(path)), row["run_id"]))

    def export(self, path):
        self.refresh_presence()
        tables = {name: ([dict(row) for row in self.connection.execute(f"SELECT * FROM {name} ORDER BY run_id")]
                        if self.connection.execute("SELECT 1 FROM sqlite_master WHERE name=?", (name,)).fetchone() else [])
                  for name in ("runs", "milestones", "inference_benchmarks")}
        # Portable summary snapshot, safe to keep after removing artifact folders.
        write = Path(path)
        write.parent.mkdir(parents=True, exist_ok=True)
        temporary = write.with_suffix(".tmp")
        temporary.write_text(json.dumps({"schema_version": 1, **tables}, indent=2, ensure_ascii=False) + "\n")
        temporary.replace(write)
