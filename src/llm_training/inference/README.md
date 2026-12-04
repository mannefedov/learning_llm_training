# Open-model inference on Apple silicon

Use Python 3.12. Keep inference dependencies separate from the training environment:

```sh
python3.12 -m venv .venv-inference
.venv-inference/bin/python -m pip install -e '.[inference-mlx]'
.venv-inference/bin/python -m ipykernel install --prefix .venv-inference \
  --name llm-inference --display-name 'LLM inference'
```

Open [notebook 16](../../../notebooks/16_speculative_decoding.ipynb) and select
`.venv-inference/bin/python` or **LLM inference** as its kernel.
The environment and kernel are already installed on this checkout.

1. Restart the kernel, then run setup and model loading. `DRAFT` selects the local
   dense training run. Its checkpoint step and token budget are shown after loading.
   The Qwen3 4B target uses the Hugging Face cache (downloaded on first use).
   Set `DRAFT = "mlx-community/Qwen3-0.6B-4bit"` to compare with the earlier draft.
2. Run the short correctness comparison, then edit and rerun the dialog question
   cell. Enable `LIVE_CHAT` for an input loop.
3. Refresh acceptance plots. Run **Is the draft cheap enough?** to compare standalone
   target/draft tok/s, milliseconds per token, and prefill with equal token counts.
   Enable `RUN_TIMING` to compare draft lengths 2/4/8,
   or `RUN_CONTEXT_PROBE` for a fixed question with growing background context.
4. Save the dialog and export teacher token sequences for later draft training.

The local-draft notebook saves to `artifacts/inference/local-dense-draft/`. JSON stores prompts,
responses, exact token IDs, per-round proposal counts, timing, and model metadata.
Set model revision hashes in the notebook to pin checkpoint versions.
For a local draft, select a specific `checkpoints/step-.../checkpoint.json` to pin it.
The local dense adapter supports full MHA, offset-aware RoPE or learned positions,
and trimmable KV caches. Prompt plus generated tokens must fit the trained context;
the current draft has a 512-token limit. Long dialogs require a new conversation.

The first implementation uses greedy verification with explicit KV-cache rollback.
Acceptance is accepted draft tokens divided by **all proposals**, including discarded
suffixes. Every turn prefills the full dialog into fresh caches; timing separates
prefill and decode. Timing plots also report output mismatches against target-only
decoding. Open-model performance is measured by running the notebook.

AI2's [Olmicro](https://huggingface.co/blog/allenai/olmicro) models use recurrent
hybrid layers and require a recurrent-state rollback implementation before they
can use this decoder. The selected target is a chat model; the local draft was
pretrained on multilingual web text. Target formatting and stop IDs govern the dialog.

Offline verification (no weights downloaded):

```sh
MLX_ENABLE_TF32=0 DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
  .venv-inference/bin/python -m unittest discover -s tests -p test_speculative.py -v
```
