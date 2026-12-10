# Experiment registry

Run from the repository root; SQLite and JSON support use only Python's standard library.

```sh
.venv/bin/python -m llm_training.experiments sync artifacts
.venv/bin/python -m llm_training.experiments list
```

The database is `experiments/registry.sqlite3`. Its portable, Git-tracked snapshot is
`experiments/registry.json`. Both live outside disposable `artifacts/`. Importing
existing runs reads metadata, checkpoint manifests and CSV summaries without loading
model weights. Checkpoint copies inside a run are not treated as separate experiments.

New training runs under the project's `artifacts/` update the registry and JSON snapshot
automatically at evaluation and exit. For a different database, set `LLM_EXPERIMENT_DB`;
set it to `off` to disable updates. Already-running processes need the `sync` command
to import their latest measurements.

**Query sizes and speeds on the multilingual validation corpus:**

```sh
.venv/bin/python -m llm_training.experiments query "
SELECT name, parameter_count, total_tokens,
       round(wall_tokens_per_second) AS wall_tok_s, final_val_loss
FROM runs
WHERE validation_id = (
  SELECT validation_id FROM runs
  WHERE name = 'gpt-mlx-mla-draft-qwen-multilingual-2b-01'
)
ORDER BY wall_tokens_per_second DESC"
```

**Inspect loss around 100M-token milestones:**

```sh
.venv/bin/python -m llm_training.experiments query "
SELECT r.name, m.target_tokens, m.actual_tokens, m.offset_tokens, m.val_loss
FROM milestones m JOIN runs r USING(run_id)
WHERE r.name = 'gpt-mlx-mup-width256-2b-03'
ORDER BY m.target_tokens"
```

`runs` stores the experiment `description`, model dimensions and parameter count, training/data configuration JSON,
resume source, tokenizer and validation identity, final/best loss, and timing summaries.
New training configs must describe intent, architecture and hyperparameter rationale.
The description is shown by `list` and can be filtered with SQL `LIKE`. Existing
databases migrate automatically. Historical descriptions come from recorded metadata,
saved configs, or an exact settings match to a described repository config;
`description_source` records that provenance. Unmatched historical intent stays null.
`milestones` stores the first recorded evaluation at or after each 100M boundary;
`actual_tokens` and `offset_tokens` show where it was measured. No losses are interpolated.
A resumed invocation has milestones only for its observed token range; its parent run
holds earlier measurements. `tokens_origin` identifies explicit counts, reconstructed
resume history, or a legacy fixed-batch estimate.

`wall_tokens_per_second` is targets processed during that invocation divided by elapsed
wall time. `median_interval_tokens_per_second` summarizes differences between adjacent
logged evaluations, skipping the initial step-one interval. These include evaluation,
sampling and checkpoint overhead; they are not isolated GPU kernel benchmarks. New MLX
runs record device hardware; older records retain their available platform/version data.

Compare loss within the same `validation_id`, which includes tokenizer identity and
validation token bytes when available. `validation_identity_kind='config'` marks older
records whose validation corpus was unavailable for hashing. Unknown values stay null.
Removing artifacts keeps the summary and marks `artifacts_present=0` when refreshed.

**Export or restore:**

```sh
.venv/bin/python -m llm_training.experiments export
.venv/bin/python -m llm_training.experiments restore experiments/registry.json
```

A missing database automatically restores its adjacent JSON snapshot on first use.

Recorded local-draft pilots also populate `inference_benchmarks`: checkpoint/token
budget, parameter count, standalone target/draft tok/s, proposal acceptance, block
length, exact-output agreement and speculative speedup. These are separate from
training throughput. Query them with `SELECT * FROM inference_benchmarks`.
