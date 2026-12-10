"""Small, local CSV and JSON records for pretraining runs."""

from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import uuid
import warnings


def environment_metadata(tokenizer_path: Path) -> dict:
    """Record code/version information and tokenizer identity, without secrets."""
    def git_output(*args):
        try:
            result = subprocess.run(
                ["git", *args], capture_output=True, text=True, timeout=5, check=True
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip()

    status = git_output("status", "--porcelain")
    return {
        "git_commit": git_output("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "library_versions": {
            package: version(package) for package in ("torch", "tokenizers", "datasets")
        },
        "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
    }


@contextmanager
def log_run(output_dir: Path, metadata: dict):
    """Yield a loss-recording callback; flush each row and record run status.

    Evaluation losses retain their cadence; live.jsonl adds inexpensive scalars
    between evaluations for the independent browser monitor.
    At step zero there is no training loss, represented by an empty CSV field.
    """
    metadata = dict(metadata)
    metadata.update(status="running", started_at=datetime.now(timezone.utc).isoformat(),
                    registry_id=uuid.uuid4().hex)
    metadata_path = output_dir / "metadata.json"

    def save_metadata():
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    # Project artifact runs are durable experiments. External temporary runs stay
    # local unless the caller explicitly selects a database through the environment.
    from llm_training.experiments.registry import DEFAULT_DB, Registry
    registry_path = os.environ.get("LLM_EXPERIMENT_DB")
    if registry_path is None and output_dir.resolve().is_relative_to(DEFAULT_DB.parent.parent / "artifacts"):
        registry_path = DEFAULT_DB
    registry_warned = False

    def update_registry():
        nonlocal registry_warned
        if registry_path is None or str(registry_path).lower() == "off":
            return
        registry = None
        try:
            registry = Registry(registry_path)
            registry.sync_run(output_dir, metadata)
            registry.export(Path(registry_path).with_suffix(".json"))
        except Exception as error:
            # A locked/unavailable summary DB must not terminate training.
            if not registry_warned:
                warnings.warn(f"Experiment registry update failed: {error}", RuntimeWarning)
                registry_warned = True
        finally:
            if registry is not None:
                registry.close()

    save_metadata()
    try:
        from llm_training.monitoring.live import LiveLog
        with (output_dir / "metrics.csv").open("x", newline="", encoding="utf-8") as file, LiveLog(output_dir, metadata) as live:
            writer = csv.DictWriter(file, fieldnames=["step", "train_loss", "val_loss",
                                                      "elapsed_seconds", "tokens_processed", "tokens_per_second",
                                                      "learning_rate"])
            writer.writeheader()
            file.flush()

            def record(step, train_loss, val_loss, efficiency=None):
                writer.writerow({"step": step, "train_loss": train_loss, "val_loss": val_loss,
                                 **(efficiency or {})})
                file.flush()
                update_registry()

            record.live = live.record
            record.live_every = live.every
            yield record
    except BaseException as error:
        metadata["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        raise
    else:
        metadata["status"] = "completed"
    finally:
        metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
        save_metadata()
        update_registry()
