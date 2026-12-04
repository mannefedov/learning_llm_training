"""Reduce a matched-prompt inference pilot to durable, queryable summary rows."""

from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from llm_training.experiments.registry import DEFAULT_DB, Registry, digest, read_json
import json


def record_pilot(pilot, *, db_path=DEFAULT_DB):
    """Record matched-prompt rows and standalone speeds from the same saved pilot.

    Call with a dictionary containing metadata, prompt_ids, comparison and standalone.
    Raw prompt/output IDs remain in the local pilot file; the DB stores summaries.
    """
    metadata = pilot["metadata"]
    local = metadata["local_draft"]
    run = {}
    for parent in Path(local["checkpoint_manifest"]).parents:
        run = read_json(parent / "metadata.json")
        if run:
            break
    speeds = {role: median(r["tokens_per_second"] for r in pilot["standalone"] if r["model"] == role)
              for role in ("target", "draft")}
    registry = Registry(db_path)
    try:
        for k in sorted({r["draft_tokens"] for r in pilot["comparison"] if r["draft_tokens"]}):
            rows = [r for r in pilot["comparison"] if r["draft_tokens"] == k]
            proposed = sum(r["proposed"] for r in rows)
            row = dict(
                benchmark_id=digest([local["weights"], metadata["target"], pilot["prompt_ids"], k,
                                     [(r["decode_seconds"], r["output_tokens"]) for r in rows]]),
                run_id=run.get("registry_id"), measured_at=datetime.now(timezone.utc).isoformat(),
                target=metadata["target"], draft_weights=local["weights"], checkpoint_step=local["step"],
                training_tokens=local.get("tokens_processed_total"), parameter_count=local["parameter_count"],
                prompt_tokens=len(pilot["prompt_ids"]), output_tokens=rows[0]["output_tokens"],
                draft_tokens=k, acceptance=sum(r["accepted"] for r in rows)/proposed if proposed else None,
                decode_speedup=median(r["decode_speedup"] for r in rows),
                matches_target=int(all(r["matches_target"] for r in rows)),
                target_tok_s=speeds["target"], draft_tok_s=speeds["draft"], repeats=len(rows),
                metadata_json=json.dumps(metadata, sort_keys=True))
            registry.record_inference(row)
        registry.export(Path(db_path).with_suffix(".json"))
    finally:
        registry.close()
