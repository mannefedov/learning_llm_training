# Train a small multilingual draft

Run from the repository root with the existing MLX training environments.
The [config](../../configs/pretraining/sequential_gpt_mlx_mla_draft_qwen_multilingual_2b.toml)
selects the MLA architecture, Qwen target tokenizer, language token shares, and schedule.
This starts a new model from random weights.

**1. Build the corpus (CPU/network)**

```sh
./experiments/speculative/prepare_multilingual.sh
```

This downloads only the target's tokenizer, then streams multilingual documents
into a 2.048B-target cache (about 8.2 GB of final token files). Preparation reads one
language at a time with small text-only Parquet batches, then mixes documents from
local files. Temporary language files require another roughly 8.2 GB during the build;
they are removed after the complete cache is published.

Progress includes the active language, token count, and process peak RSS. The manifest
records resolved dataset revisions and actual per-language token counts. Rerunning the
same command reuses completed languages and restarts the unfinished language or mixing
phase. Build settings must stay unchanged. A completed cache is reused directly.

English uses [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu),
with a reserved document prefix for validation. Other languages use
[FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) train/test splits.
Token quotas include document EOS; documents are interleaved throughout the cache.
Raw web text uses the target's token IDs without a chat template.

**2. Train (Metal GPU)**

```sh
MLX_ENABLE_TF32=0 DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer PYTHONPATH=src \
  .local/venv-mlx-swa/bin/python -m llm_training.pretraining_mlx \
  --config configs/pretraining/sequential_gpt_mlx_mla_draft_qwen_multilingual_2b.toml
```

Outputs go under `artifacts/pretraining/gpt-mlx-mla-draft-qwen-multilingual-2b-*`.
The terminal reports tok/s, losses, and tok/param. Checkpoints, statistics, and
multilingual samples are saved during training. The schedule retains a stable
checkpoint before the final decay.

For a dense GPT-style comparison using fused MHA kernels and a larger microbatch,
reuse the prepared cache and run:

```sh
MLX_ENABLE_TF32=0 DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer PYTHONPATH=src \
  .local/venv-mlx-swa/bin/python -m llm_training.pretraining_mlx \
  --config configs/pretraining/sequential_gpt_mlx_dense_draft_qwen_multilingual_2b.toml
```

The dense config keeps the vocabulary, context, effective batch and LR/token schedule.
It uses microbatch8/accumulation5; the MLA config uses microbatch2/accumulation20.
Run summaries and 100M-token loss milestones are saved to the
[experiment registry](../../src/llm_training/experiments/README.md) automatically.

For the deeper dense experiment, train 16 independent blocks at the same width
with tied embeddings, the same tokenizer, corpus, effective batch and LR schedule:

```sh
MLX_ENABLE_TF32=0 DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer PYTHONPATH=src \
  .local/venv-mlx-swa/bin/python -m llm_training.pretraining_mlx \
  --config configs/pretraining/sequential_gpt_mlx_dense_depth16_qwen_multilingual_2b.toml
```

This starts fresh weights and reuses the prepared cache. Outputs go under
`artifacts/pretraining/gpt-mlx-dense-depth16-qwen-multilingual-2b-*`.
Compare held-out loss and samples at the same token milestones, and check tok/s
to see the training cost of the deeper stack.

For resuming an interrupted training run, use its saved configuration:

```sh
run=artifacts/pretraining/gpt-mlx-mla-draft-qwen-multilingual-2b-01
MLX_ENABLE_TF32=0 DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer PYTHONPATH=src \
  .local/venv-mlx-swa/bin/python -m llm_training.pretraining_mlx \
  --config "$run/config.toml" --resume "$run"
```

The tokenizer has 151,669 named entries; `tokenizer.model_vocab_size` preserves the
target's 151,936 output rows. Standard parameterization ties embedding/readout weights.
Existing 8k-tokenizer checkpoints are not resumed for this experiment.

This run learns multilingual next-token prediction. The dense checkpoint can be
selected directly as `DRAFT` in [notebook 16](../../notebooks/16_speculative_decoding.ipynb)
to test cached draft speed and acceptance. Both dense configurations train ordinary
next-token prediction without teacher supervision.
