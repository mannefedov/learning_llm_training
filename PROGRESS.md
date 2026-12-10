# Progress

Append one entry per meaningful session. Record what changed, what you learned
or still need to understand, checks performed, and the next hands-on step.
Update this log before pushing work.

## 2026-10-11 — Repository scaffold

- **Focus:** Establish a minimal structure for learning LLM training.
- **Changes:** Created packages for tokenization, models, pretraining, and
  post-training; added matching documentation, a reference-note template,
  a notebooks directory, and agent guidance.
- **Decisions:** Keep fine-tuning and RL under post-training initially. Add
  dependencies and experiment tracking when concrete implementations need them.
- **Verification:** Checked Python package imports, metadata parsing, local
  documentation links, and whitespace. No training or experiments were run.
- **Open questions:** Which first component will make a useful starting point?
- **Next hands-on step:** Choose a small tokenizer or model component, collect
  its sources, and explore it in a notebook.
- **Publishing:** The user requested committing and pushing this scaffold to
  `origin/main`. Substantial training and notebook exploration remain for the user.

## 2026-10-11 — BPE library and corpus research

- **Focus:** Find an existing trainable BPE implementation and check FineWeb2 access.
- **Changes / learning:** Recorded Hugging Face Tokenizers as the recommendation,
  a stable version to start with, and a streaming byte-level BPE exercise in
  `docs/tokenization/bpe_fineweb2.md`. FineWeb2 uses non-English language-script
  subsets; English data is in the original FineWeb.
- **Verification / observations:** Checked official repository sources and
  dataset documentation; syntax-checked the example and checked diff whitespace.
- **Left for the user:** Dependency installation, corpus streaming, tokenizer
  training, and inspection of tokenization behavior. No dataset or training runs.
- **Open questions:** Which language or language mix should the first tokenizer use?
- **Next hands-on step:** Run the example on 100 documents, then increase the
  sample and compare vocabulary sizes on held-out text.

## 2026-10-11 — Tokenization exploration notebook

- **Changes:** Moved the BPE example into `notebooks/01_bpe_fineweb2.ipynb`;
  removed the premature suggestion and exercise document from `docs/`.
- **Preference recorded:** Documentation records knowledge, not suggestions or
  exercises. Create or expand knowledge docs only on direct user request.
  Saved this guidance in `AGENTS.md` and aligned the root README.
- **Verification:** Checked notebook structure, parsed Python cells, and checked
  diff whitespace. Installation, data fetching, and training were not run.
- **Left for the user:** Run the notebook and inspect tokens, vocabulary,
  merges, and held-out token counts.

## 2026-10-11 — Runnable tokenizer training

- **Changes:** Added `train_byte_level_bpe` for reusable training, a bounded
  Hugging Face text iterator, and `python -m llm_training.tokenization --config`.
  Added a top-level TOML config and optional tokenization dependencies. Runs save
  a tokenizer JSON and config copy under ignored `artifacts/`, rejecting existing
  output directories. Added usage commands to the root README; no knowledge docs.
- **Verification:** Four tiny offline tests passed, covering unseen-character
  round trips and serialization, invalid input, document limits and blank
  filtering, and config-driven saving with overwrite prevention. CLI help,
  example config parsing, package metadata parsing, and diff whitespace passed.
  The local dataset tests required permission for Hugging Face cache lock files.
- **Left for the user:** Install the package extra and run the 100-document
  FineWeb2 config. No remote dataset fetching or substantial training was run.
- **Next hands-on step:** Inspect the saved tokenizer, then change sample size
  or vocabulary size in a copied config with a new output directory.

## 2026-10-11 — Script environment file

- **Changes:** Added an ignored local `.env` with an empty `HF_TOKEN`, a tracked
  `.env.example` template, and `python-dotenv` to the tokenization extra. The
  training runner loads `.env` from the working directory before importing
  Hugging Face libraries, preserving variables already exported in the shell.
- **Verification:** Checked loading with dummy values, existing-variable
  precedence, Git ignoring `.env`, and diff whitespace. No network or training.
- **Left for the user:** Fill in the local token and install the updated extra.

## 2026-10-11 — Publish tokenization setup

- **Changes being pushed:** BPE training functions and CLI, TOML config,
  exploration notebook, offline tests, environment template, and updated agent
  guidance. Preserved the user's small notebook outputs.
- **Verification:** Prior offline checks passed; checked diff whitespace and
  confirmed `.env` and `artifacts/` are ignored, with no tracked artifacts.
- **Publishing:** User requested pushing to `origin/main` without artifacts.
  Large-file storage decisions are deferred to a future session.

## 2026-10-13 — Small GPT pretraining implementation

- **Changes:** Added a pure-PyTorch GPT-style model with explicit causal
  attention, learned positions, pre-normalized blocks, GELU, and tied weights.
  Added EOS document packing, shifted-target random batches, a single-device
  AdamW loop, validation loss, checkpoint saving, and a TOML-driven CLI using
  the existing FineWeb2 iterator and trained tokenizer. Included sampling from
  checkpoints in the root README; no knowledge docs were created.
- **Reference:** https://github.com/karpathy/build-nanogpt — architecture and
  training-loop inspiration. This does not load or reproduce GPT-2 checkpoints.
- **Verification:** Four tiny CPU tests passed: future-token masking, EOS and
  target alignment, loss reduction on a toy sequence, and a two-step local
  config run with checkpoint reload and generation. CLI help, TOML parsing,
  and diff whitespace checked. The local tokenizer has 8,000 tokens and EOS ID 0.
- **Left for the user:** Install `.[pretraining]`, run the FineWeb2 config,
  inspect train/validation losses, and sample text. No remote data or substantial
  training was run. Start with five updates before increasing the budget.
- **Current limits:** Full precision and in-memory token samples; constant
  learning rate; end-of-run checkpoint only; no automatic resume. Artifacts stay
  ignored and large-file storage is still deferred.

## 2026-10-13 — Publish initial pretraining implementation

- **User observation:** The user reported running training. Loss values and
  generated samples have not been reviewed in this session.
- **Changes being pushed:** GPT model, pretraining data and training functions,
  CLI, example TOML config, offline tests, and root README run instructions.
- **Verification:** The four tiny CPU tests passed during implementation;
  checked diff whitespace and confirmed `.env` and `artifacts/` are ignored,
  with no tracked artifacts.
- **Publishing:** User requested pushing to `origin/main`. Checkpoints and
  other artifacts remain local; large-file storage is still deferred.
- **Next hands-on step:** Inspect training and validation losses and sample
  from the saved checkpoint before choosing the next change.

## 2026-10-13 — Local run records

- **Changes:** Added `metrics.csv` for the existing step/train-loss/validation-loss
  output and `metadata.json` for timestamps, status, Git state, versions, resolved
  settings, device, parameter count, and tokenizer hash. Run folders now save
  config and tokenizer before data preparation; each CSV row is flushed so
  records survive Python exceptions or keyboard interruption.
- **Scope:** No new metrics, evaluation changes, plotting dependencies, or
  external tracking services. Evaluation design and comparison plots are deferred.
- **Verification:** Five small CPU tests passed, including CSV rows and metadata
  from a two-step local run, checkpoint reload, and preserving records on failure
  or interruption. Diff whitespace checked; no remote data or substantial training.
- **Left for the user:** Use a fresh output directory in each run config. New
  runs record their existing losses; previous checkpoints have no loss history.

## 2026-10-13 — Publish local run tracking

- **Changes being pushed:** CSV loss logging, JSON run metadata, runner
  integration, offline tests, and root README usage details.
- **Verification:** Five tiny CPU tests passed during implementation; checked
  diff whitespace and confirmed artifacts and `.env` remain ignored and untracked.
- **Publishing:** User requested pushing to `origin/main`. Run files stay local.
- **Next steps:** Decide evaluation metrics and design comparison plots.

<!-- Copy for future sessions:
## YYYY-MM-DD — Session topic

- **Focus:**
- **Changes / learning:**
- **Verification / observations:**
- **Left for the user:**
- **Open questions:**
- **Next hands-on step:**
-->

## 2026-11-13 — Parallel MLX pretraining on Mac

- **Changes:** Reviewed tokenizer, model, data, training, tracking, CLI, configs,
  tests, and prior project notes. Added `models/gpt_mlx.py` and
  `pretraining_mlx/` without modifying the existing PyTorch implementation.
  Preserved causal attention, learned positions, pre-norm blocks, tanh GELU,
  tied weights, initialization scales, shifted EOS-packed batches, validation,
  matrix-only AdamW decay with bias correction, clipping, and metrics cadence.
  Shared the existing tokenizer, dataset iterator, and CSV/status writer.
- **Artifacts:** MLX saves model and optimizer Safetensors with a JSON checkpoint
  manifest, config, tokenizer, metadata, and CSV losses. Added a separate
  five-step MLX config, optional dependency extra, run and sampling commands.
  No checkpoint conversion or automatic resume; seeded batches differ between
  backends because MLX batching uses an independent Python RNG.
- **References:** https://ml-explore.github.io/mlx/build/html/python/optimizers.html
  and https://ml-explore.github.io/mlx/build/html/python/nn/_autosummary/mlx.nn.GELU.html
  for MLX optimizer state, bias correction, and tanh GELU API behavior.
- **Verification:** Created ignored `.venv` with Python 3.12; installed MLX
  0.32.4 and PyTorch 2.15.0 for checks. All 18 offline tests passed, including
  existing tests, MLX toy loss reduction, two-step config/checkpoint reload and
  generation, deterministic validation, decay filtering, and one Metal GPU
  update. Identical-weight logits/loss and two clipped optimizer updates agreed
  with PyTorch within test tolerances. CLI help and diff whitespace passed.
  MLX runtime checks required running outside the sandbox for Metal access.
- **Left for the user:** No remote corpus fetch or substantial training was run.
  Activate `.venv` and run `python -m llm_training.pretraining_mlx --config
  configs/pretraining/tiny_gpt_mlx.toml` after ensuring the tokenizer exists.
  Inspect finite train/validation losses and sample the saved model; increase
  the step budget only after the small run, with a fresh output directory.
- **Next steps:** Compare actual runs before unifying config validation, ID
  packing, and run setup. Keep model math and checkpoint handling explicit for
  each backend until shared behavior is established. No commit or push requested.

## 2026-11-13 — Investigate tokenizer shutdown hang

- **Observation:** User reported the tokenizer prints its final saved message
  but does not exit. Both output files are written before that message. The
  original tokenizer process was no longer running when inspected; did not
  interrupt the user's active MLX pretraining process.
- **Investigation:** Found matching upstream partial-Parquet-stream shutdown
  reports: https://github.com/huggingface/datasets/issues/7467 and
  https://github.com/apache/arrow/issues/45214. This is a likely explanation,
  not a confirmed stack diagnosis of the user's stopped process.
- **Changes:** Added explicit bounded-stream iterator closure and garbage
  collection while Python is still running, including early-close and error
  paths. Shared data loading means this also applies to both pretraining paths.
  Did not force process exit, change dependencies, or change corpus sampling.
- **Verification:** Offline test added for completion, early closure, and invalid
  text cleanup. Full offline suite passed (19 tests). No remote fetch or full
  tokenizer retraining; the original shutdown hang has not been reproduced or
  confirmed resolved. Existing saved tokenizer remains usable.
- **Next step:** Observe normal shutdown on the next intentional remote run.
  If the hang persists, inspect that live process's native stack before choosing
  a dependency workaround. Use a new output directory for a fresh tokenizer run.

## 2026-11-13 — Automatic run directories

- **Changes:** Added a shared exclusive directory allocator to tokenizer,
  PyTorch pretraining, and MLX pretraining runners. Repeated paths increment
  trailing numbers (`run-01` to `run-02`); unnumbered names gain `-02`.
  Existing files/directories are skipped, preserving prior artifacts. Runners
  print and return the actual paths; metadata uses the allocated run name.
  Updated README and config guidance. Original requested config copies remain
  intact; this does not add checkpoint resume.
- **Verification:** All 21 offline tests passed, including repeated config runs
  in all three runners, existing-file collisions, and number-width overflow.
  Diff whitespace passed. No remote fetching or substantial training.
- **Left for the user / next step:** Rerun the same command after changing steps;
  inspect the printed run directory. Each invocation starts a new model. Select
  the newly printed tokenizer path explicitly when using a newly trained tokenizer.

## 2026-11-13 — Commit Mac training implementation

- **User observation:** User reports MLX training works; no loss curves or
  generated samples reviewed in this session.
- **Changes committed:** Parallel MLX model and pretraining pipeline, dependency
  extra, config, checkpoints and sampling instructions; automatic output run
  numbering in all runners; explicit dataset stream cleanup and offline tests.
  Preserved user's MLX config settings (5,000 steps, context 256, ten validation
  batches) and aligned README smoke-run guidance.
- **Verification:** Latest full offline suite passed all 21 tests, including
  one Metal update and PyTorch/MLX numerical comparison. Final diff whitespace
  passed; artifacts, virtual environments, and `.env` remain ignored.
- **Left for the user:** Substantial training and evaluation; stream-shutdown
  mitigation remains unconfirmed against the original reported hang.
- **Next steps:** Inspect real run losses and samples before backend unification.
- **Publishing:** User requested a local commit; no push requested.

## 2026-11-13 — Publish MLX implementation and inspect run records

- **Publishing:** User requested pushing the committed MLX implementation,
  automatic run directories, tokenizer cleanup, and tests to `origin/main`.
- **Verification:** Prior full offline suite passed 21 tests; working tree was
  clean before this log update. Artifacts and credentials remain ignored.
- **Local observations:** Latest completed run `tiny-gpt-mlx-run-03` reached
  5,000 steps. Recorded validation loss decreased from 9.0061 to 5.3375, with
  its lowest recorded value at step 5,000. Training loss on that final batch
  was 4.9940; this is not an interval mean. No new training or generation run.
- **Next step / left for user:** Inspect loss curves and checkpoint samples
  before increasing training budget or changing architecture. Existing runs
  have different settings, so final losses alone do not isolate a cause.

## 2026-11-13 — Checkpoint generation exploration

- **Changes:** Added `python -m llm_training.pretraining_mlx.generate` with run
  selection, repeatable prompts/seeds, multiple temperatures, token limit,
  device selection, and EOS stopping. Loads saved model/tokenizer together;
  no optimizer or dataset loading. Added reusable checkpoint/text generation
  functions and `notebooks/02_mlx_generation.ipynb` for manual exploration.
  README includes the command and links the notebook.
- **Verification:** Ten tiny offline MLX tests passed, including saved checkpoint
  loading, seed repeatability, EOS stopping, and invalid sampling arguments.
  CLI help, notebook code-cell compilation, and diff whitespace passed.
- **Left for the user:** Run the command or notebook against the existing trained
  run and inspect continuation quality across prompts, temperatures, and seeds.
  No real-checkpoint quality exploration, new training, or remote fetch performed.
- **Next step:** Compare repetition, sentence structure, and prompt consistency;
  use observations together with validation losses to choose the next change.

## 2026-11-13 — Periodic generation during MLX training

- **Changes:** Added optional `[generation]` settings, enabled by default. MLX
  config runs append readable continuations to `samples.txt` at step zero,
  every configured interval (default 500), and the final step. Default prompt
  is `Сегодня утром я`; example config supplies two Russian prompts. Each entry
  records step, prompt, temperature, seed, and token limit and is flushed.
  Disabled generation creates no sample file. Metadata records resolved defaults.
- **Implementation:** Reused standalone generation with local MLX PRNG keys;
  model generation accepts an optional explicit key. The callback restores model
  training mode even on error and does not change training or global RNG state.
- **Verification:** All 23 offline tests passed, including sample cadence,
  enabled/disabled config runs yielding identical model outputs, EOS stopping,
  RNG isolation, mode restoration on failure, and flushed sample retention.
  Syntax and whitespace checks passed. No substantial training or remote fetch.
- **Left for the user / next step:** Run the normal MLX training command and
  inspect or follow `<run-directory>/samples.txt`. Adjust `generation.every`,
  prompts, temperature, seed, and token limit; set `enabled = false` to skip it.
  Existing checkpoints and historical runs are unchanged.

## 2026-11-13 — Compact training progress

- **Changes:** Added a dependency-free progress display shared by PyTorch and
  MLX loops, replacing repeated evaluation print lines. Shows percentage,
  completed/total steps, elapsed time, remaining-time estimate, and latest
  logged losses. Refreshes a single terminal line at most once per second;
  redirected logs get initial/final status and at most one line per 30 seconds.
  Narrow terminals omit the visual bar and truncate to avoid wrapping.
- **Timing:** ETA uses average wall time per completed update, including
  validation and sampling. Data preparation and checkpoint writing are excluded.
  Early estimates may be noisy. Interruptions/errors print stopped status at
  actual recorded progress rather than claiming completion.
- **Verification:** All 26 offline tests passed, covering deterministic elapsed
  time/ETA/percentage, sparse redirected output, interruption cleanup, and
  existing training/sampling/checkpoint checks. Diff whitespace passed.
- **Left for the user / next step:** Run the usual training command to inspect
  the live display on a longer run. No substantial training, remote fetching,
  or new dependencies. CSV metrics and sample-file cadence remain unchanged.

## 2026-11-13 — Compare loss curves across runs

- **Changes:** Added `notebooks/03_compare_run_losses.ipynb` with run selection,
  separate training/validation curves, optional rolling training-loss smoothing,
  initial-step filtering, latest/best validation summaries, and settings/tokenizer
  hashes for comparison context. Rerunning the final cell reloads running CSVs;
  incomplete final lines are excluded. Added optional `analysis` Matplotlib
  dependency and README entry. No training code or run artifacts changed.
- **Verification:** Parsed every code cell; checked partial CSV rows, empty
  files, metadata rewrite fallback, and smoothing on tiny local fixtures.
  Executed the notebook cells against six existing runs, including the active
  run, with isolated Matplotlib dependencies under `/private/tmp`. Rendered and
  visually inspected both loss plots; checked smoothed/zoomed refresh. Notebook
  remains unexecuted on disk, without saved outputs. Diff whitespace passed.
- **Left for the user / next step:** Install `.[analysis]` in the notebook kernel
  environment, select runs, and rerun the final cell for updated curves.
  Runs 05/06 have a different tokenizer hash from earlier runs, so compare settings
  before attributing loss differences to training budget. No new model training,
  remote data access, or changes to the active training environment.

## 2026-11-13 — Notebook prose preference

- **Preference:** Keep notebook prose minimal and focused on running and
  understanding code; avoid unsolicited caveats and generic comparison advice.
  Saved in `AGENTS.md` for future sessions.
- **Changes:** Removed the interpretation/caveat cell from the loss comparison
  notebook. No code changes. Notebook JSON parsed and diff whitespace checked.

## 2026-11-13 — Short, runnable human-facing instructions

- **Preference:** Human-facing READMEs/instructions should be short, readable,
  and command-oriented; detailed agent guidance and continuity records belong
  in `AGENTS.md` and `PROGRESS.md`. Saved this distinction in `AGENTS.md`.
- **Changes:** Replaced the long root README with a five-step Mac workflow and
  stage links. Added module READMEs for tokenization, MLX pretraining, PyTorch
  pretraining, models, and post-training status. Simplified notebook instructions
  and replaced stale docs indexes with links to runnable module instructions.
- **Verification:** Checked all 11 READMEs, 29 local links, shell/Python snippet
  syntax, and diff whitespace. Documentation-only changes; no training run.
- **Next step:** User review before committing. Existing pending code, notebooks,
  and user config edits remain intact; no commit or push performed this turn.

## 2026-11-13 — Publish generation, progress, and notebooks

- **Changes being pushed:** Standalone and periodic MLX generation, sample files,
  compact progress for both training backends, generation/loss notebooks,
  plotting extra, concise workflow/module READMEs, and writing preferences.
  Preserved user's current configs: 10,000-document tokenizer/training samples,
  the second tokenizer artifact path, 200,000 steps, batch size 10, and selected
  generation prompts. Artifact paths refer to local files, not committed assets.
- **Verification:** Latest offline suite passed all 26 tests. Loss notebook
  rendered against existing runs with isolated plotting dependencies; partial
  row and refresh checks passed. README links/snippet syntax and final diff
  whitespace checked. No new substantial training or model evaluation.
- **Left for user / next steps:** Continue the active run, inspect samples, and
  refresh loss plots. Existing training artifacts and `.env` remain untracked.
- **Publishing:** User requested committing and pushing to `origin/main`.

## 2026-11-13 — Fixed-budget sequential disk corpus

- **Decision:** Keep 200,000 optimizer steps, batch 10, context 256. Prepare only
  the required 512,000,001 token IDs (512 million targets), with 20 million
  document records as an upper limit. Documents are streamed in source order;
  the final document may be truncated. Do not fetch 20 million documents merely
  to leave most unused, and do not random-resample training windows.
- **Changes:** Added a disk preparation CLI and separate sequential MLX config.
  Writes little-endian uint32 train/validation token files and a completion
  manifest; memory-maps them read-only and converts only batches to MLX arrays.
  Sequential batching visits each target position once without wrapping.
  Existing random/in-memory training remains available. Validation uses the
  existing fixed random windows, drawn from a separate cached split.
- **Cache behavior:** Reuses complete compatible caches without fetching data.
  Checks tokenizer hash/version, source settings, and file sizes; records actual
  documents/tokens and final-document truncation. Incomplete or undersized caches
  fail explicitly. No preparation resume; choose a new cache directory after an
  interruption. Metadata records cache identity/counts. Declared NumPy directly
  in the MLX extra (already installed transitively).
- **Verification:** All 30 offline tests passed, including stopping at budget,
  stream cleanup, cache reuse/mismatch/corruption, incomplete-source failure,
  exact sequential target coverage, memmap validation batches, and two-step
  config training with remote fetching forbidden. CLI help, budget arithmetic,
  syntax, README links, and diff whitespace passed.
- **Left for user:** Run prepare and training commands from the MLX README with
  `configs/pretraining/sequential_gpt_mlx.toml`. The train token file will be
  2,048,000,004 bytes (~1.91 GiB), plus validation. No large data preparation,
  downloads, or substantial training were run; user's small config edits remain
  untouched. Inspect printed document/token totals and subsequent loss curves.

## 2026-11-13 — Confirmed Arrow shutdown deadlock after cache preparation

- **Observed:** Inspected the live preparation process without stopping it. A
  one-second native stack sample showed the main thread in C runtime exit,
  waiting in `arrow::internal::ThreadPool::Shutdown` from libarrow 26. Python
  finalization had already completed; earlier explicit iterator cleanup did not
  prevent this native shutdown deadlock. Stack saved locally under `/private/tmp`.
- **Cache verified:** Completion manifest exists. Train file has 512,000,001
  tokens from 432,767 documents (last truncated); validation has 99,372 tokens
  from 100 documents. Both file sizes exactly match uint32 token counts. No
  full-file checksum/read or retraining performed.
- **Changes:** Preparation CLI now prints `Cache ready`, flushes stdout/stderr,
  and calls `os._exit(0)` after successful main completion, bypassing problematic
  native finalizers. Imported preparation functions retain normal behavior;
  exceptions do not enter the success exit path. Scope limited to this CLI.
  Reference: https://github.com/apache/arrow/issues/45214.
- **Verification:** Real existing-cache preparation command exited successfully
  without downloads. Subprocess test confirmed success skips shutdown hooks,
  while preparation errors retain nonzero exit, traceback, and normal hooks.
  Diff whitespace checked. A fresh remote streaming preparation was not repeated.
- **Left for user:** Stop the previously stuck preparation process and start
  sequential training with the existing complete cache. No rebuild is needed.

## 2026-11-13 — Publish sequential disk-cache training

- **Changes being pushed:** Budget-limited corpus preparation, read-only memmap
  cache reuse, sequential MLX batching, separate experiment config, metadata,
  short run instructions, and success-only CLI native-shutdown workaround.
  Preserved user's small-config change to 200,000 training document records.
- **Verification:** Full offline suite passed 30 tests before the CLI workaround;
  the additional subprocess test passed afterward. Existing-cache preparation
  exited successfully with no download. Final diff whitespace passed. User
  reports the updated workflow works; no new training outcomes inferred.
- **Left for user / next step:** Continue sequential training and inspect losses
  and generated samples. No fresh large preparation or substantial training run
  was performed by the agent. Caches, checkpoints, and credentials stay ignored.
- **Publishing:** User requested committing and pushing to `origin/main`.

## 2026-11-13 — Modular full and sliding-window attention

- **Changes:** Extracted backend-specific attention modules and a shared GPT
  config. Each block uses a small explicit factory; supported per-layer types
  are `full` and `sliding_window`. No plugin registry or backend framework.
  Missing attention fields preserve full attention for old configs/checkpoints;
  projection parameter paths, shapes, initialization, and counts are unchanged.
- **Algorithm:** Window W includes self, so query i sees max(0,i-W+1)..i.
  SWA computes query tiles of W positions against at most 2W-1 keys with a causal
  band mask. This bounds score storage/computation by O(TW) rather than masking
  a full T-by-T score matrix. Standard MHA and learned positions remain; no
  KV cache or custom kernels. No measured speed/memory benefit claimed.
- **Research:** https://arxiv.org/abs/2408.00118 (Gemma 2) and
  https://arxiv.org/html/2503.19786v1#S5.SS2 (Gemma 3). Reported layouts are
  1:1 local/global with window 4096 in Gemma 2, and 5:1 with window 1024 in
  Gemma 3. Gemma 3's text-only ablations report little perplexity impact from
  several ratios. These are reported large-model results, not local findings.
- **Experiment choice:** Separate four-layer 1:1 and 3:1 sequential MLX configs,
  local window 64 at context 256. Start with 1:1 as a simple four-layer mix;
  compare 3:1 without changing depth. Window 64 is an experimental choice,
  not an established optimum. Both configs reuse the existing token cache and
  retain baseline data, model width/depth, and training budget. Active run and
  baseline configs were not modified.
- **Verification:** All 35 offline tests passed. SWA outputs and gradients match
  an independent dense band-mask reference for windows 1, 3, T, and >T;
  boundaries, causal exclusion, tile sizes, selection, config validation,
  full-window equivalence, and old config defaults checked. PyTorch/MLX logits
  and two optimizer updates agree for full, local, and mixed models. Tiny mixed
  Metal update passed. Reran 13 MLX tests after adding SWA checkpoint reload and
  generation coverage; all passed. Config budget equivalence, notebook syntax,
  rendered mask plots, README links, and diff whitespace checked.
- **Left for user / next step:** Run `python -m llm_training.pretraining_mlx
  --config configs/pretraining/sequential_gpt_mlx_swa_1to1.toml`, then compare
  the 3:1 config and baseline in notebook 03. Notebook 04 contains source links
  and mask exploration. No substantial training, sweeps, or speed benchmark run.
  Open question: which window and layer mix best preserve quality here?

## 2026-11-13 — Publish attention variants

- **Changes being pushed:** Modular full/SWA attention in both backends, shared
  GPT config, 1:1 and 3:1 experiment configs, mask notebook, short model README,
  and attention tests. Existing defaults and baseline configs remain intact.
- **Verification:** Full offline suite passed 35 tests; subsequent 13-test MLX
  run passed with SWA checkpoint reload/generation coverage. Notebook rendering,
  matched experiment settings, local links, and final diff whitespace checked.
- **Left for user / next step:** Continue active training and compare full, 1:1,
  and 3:1 loss curves and samples. No substantial training or performance
  benchmark performed by the agent. Training process and local artifacts untouched.
- **Publishing:** User requested committing and pushing to `origin/main`.

## 2026-11-13 — Bounded MLX checkpoints and resume

- **Changes:** Added `[checkpoint] every=1000, keep=1` defaults to MLX runs.
  Saves completed step directories with weights, optimizer, config, host batch
  RNG state, tokenizer hash, and cache identity; the run's checkpoint.json points
  to the latest complete checkpoint. Publishes new files before pruning older
  owned step directories. No duplicate final model/optimizer files at run root.
  `every=0` saves only at the end. Retention is per run, with one extra temporary
  copy during saves; interrupted Python saves clean their temporary files.
- **Resume:** `--resume` accepts a run directory or retained checkpoint.json.
  Restores optimizer/model state, completed step/data position, and batch RNG;
  validates model/data/tokenizer and optimizer settings before creating output.
  Steps is the total target; resumed logs go into a new numbered run with source
  recorded in metadata. ETA counts only newly completed steps. Earlier-format
  checkpoints remain usable for generation but cannot resume through this CLI.
- **Verification:** All 38 offline tests passed. Interrupted/resumed mixed-SWA
  models and optimizer tensors matched uninterrupted CPU runs exactly for both
  random and sequential sampling. Checked retention 1/2, final-only saving,
  preserved previous checkpoint after simulated disk-full failure, retained
  checkpoint generation, incompatible resume rejection, and resumed ETA.
  CLI help, configs, README links/snippets, and diff whitespace passed.
- **User follow-up:** Latest local 3:1 checkpoint is format 2 at step 200,000,
  already the configured target. No further steps remain in this token budget.
- **Left for user:** New runs use periodic checkpoints; use --resume after an
  interruption with the original config and a target above the saved step.
  No substantial training or downloads performed by the agent; active process,
  user notebook edits, and unrelated config edits preserved. Not committed yet.

## 2026-11-13 — Sequential epochs beyond one corpus pass

- **Changes:** Sequential batches map the global step modulo full batches per
  epoch, repeating ordered passes until the total step target. Added shared
  epoch-size validation, startup/metadata epoch counts, and fractional epochs
  in progress output. Steps remains the only budget setting; no extra epoch
  config is required. A sub-batch tail is omitted on each pass (the existing
  512-million-token budget divides exactly, so it has no unused target tail).
- **Resume:** Completed or interrupted version-2 checkpoints resume in the
  correct epoch and batch using the saved global step, preserving optimizer
  state. The same cache can now support a higher total step count.
- **Preparation:** Sequential preparation accepts document/source limits below
  the requested token budget and reuses complete smaller caches for multiple
  epochs. Non-sequential preparation retains the prior short-source error.
  Existing datasets/caches were not modified; no large downloads performed.
- **Verification:** All 38 offline tests passed, including wraparound targets,
  invalid/small corpus checks, a completed one-pass checkpoint resumed into
  epoch two, and interrupted/resumed CPU models and optimizers matching an
  uninterrupted run across epoch boundaries. Smaller cache preparation/reuse,
  epoch progress, and diff whitespace checked.
- **Left for user / next step:** Set training.steps to 400000 in the 3:1 config,
  keep the current cache, and resume gpt-mlx-swa-3to1-512m-01 for a second pass.
  No substantial training started by the agent. Unrelated notebook/config edits
  preserved. Checkpointing and epoch changes remain uncommitted.

## 2026-11-13 — Publish checkpointing, resume, and epochs

- **Changes being pushed:** Periodic MLX checkpoints with keep=1 default,
  retention-safe publication, resume validation/restoration, multi-epoch
  sequential batching/cache reuse, epoch progress, tests, and short instructions.
  Includes user's 400,000-step 3:1 config, small-config document count change,
  and existing loss notebook outputs without modifying them.
- **Verification:** Latest full offline suite passed all 38 tests, including
  exact interrupted/resumed model/optimizer equivalence across epochs, retention,
  simulated save failure, and smaller cache reuse. Notebook JSON/code syntax and
  final diff whitespace checked; training artifacts and credentials excluded.
- **Left for user / next step:** Continue the second epoch and inspect losses
  and samples. No substantial training/downloads run by the agent; active process
  unaffected. PyTorch resume is outside this MLX change.
- **Publishing:** User requested committing and pushing to `origin/main`.

## 2026-11-14 — Audit recent softmax numerical report

- **Research:** Barron, Gnanapragasam, and Tschannen, A Fix for Softmax and
  Cross-Entropy (submitted October 22, revised October 29, 2026):
  https://arxiv.org/abs/2610.31642 and https://jonbarron.info/softmaxfix/.
  Distinguishes hard-target softmax collapse from soft-target cancellation.
  Author page includes an erratum for NaN gradients in an earlier proposed fix
  when masked rows have one effective finite logit; do not copy that early fix.
- **Local verification:** Tiny float32 probes with logits [9,-9,-9], target 0,
  reproduced collapse on PyTorch 2.15.0 CPU/MPS and MLX 0.32.4 CPU/Metal.
  Cross-entropy loss and target gradient were zero; two non-target gradients
  remained about 1.523e-8 each, giving gradient sum about 3.046e-8. Analytic loss
  is 3.046e-8, target gradient -3.046e-8, with zero gradient sum. Probed actual
  shared attention helpers too: dominant-probability gradients similarly lost
  their maximum entry. Both full and SWA use those helpers. MLX's single-valid-key
  masked row retained finite gradients with the existing library implementation.
- **Scope:** Current hard-target loss and attention are susceptible under these
  numerical conditions. Soft-target distillation cancellation is outside the
  implemented training objective. Did not measure occurrence/severity on trained
  checkpoints or infer damage to prior experiments. No model training, downloads,
  dependency updates, production math changes, or active-process changes.
- **Reproduction:** Temporary probe script/output remained under /private/tmp;
  no speculative knowledge docs/notebook added. Next possible task is a focused
  corrected-math implementation with masked-row/gradient regression checks.

## 2026-11-14 — Opt-in corrected softmax training experiment

- **Changes:** Added backend-specific stable log-softmax/softmax helpers using
  an explicit pivot, sum of non-pivot exponentials, and log1p. Hard-target CE
  gathers from the corrected log-softmax, keeping the implementation small.
  Config `[model] stable_softmax=true` selects the corrected attention and loss
  in both backends, plus PyTorch sampling. MLX categorical generation already
  operates directly on logits. Defaults remain false for baseline/old configs.
- **Source and differences:** https://jonbarron.info/softmaxfix/ section 2 and
  masked-row erratum. Uses log1p directly, not log(sum) followed by softplus;
  the latter can differentiate through log(0). MLX argmax indices explicitly
  stop gradients, while the gathered pivot value remains differentiable.
  This implements the correction needed for current attention/hard-target
  training, not a new soft-target distillation objective. Rows require at least
  one finite logit; existing causal/SWA masks keep self visible.
- **Experiment:** Added sequential_gpt_mlx_swa_3to1_stable.toml matching the
  current 3:1 config except stable_softmax and output path. Reuses the existing
  cache. Checkpoint config records the flag; changing math during resume is
  rejected, so use a fresh run for the comparison.
- **Verification:** All 44 offline tests passed on the final run. Confident
  float32 loss/target gradients remain nonzero on CPU, MPS, and Metal; actual
  attention-helper gradients checked. Single finite/effectively finite rows,
  one-key windows, ties, large/wrong-target logits, ordinary float64-reference
  agreement, Torch double gradcheck, and 8k-class MLX reductions checked.
  The 8k float32 reduction retains small rounding error (tested with relative
  tolerances), rather than catastrophic loss of the dominant gradient.
  Backend comparisons cover both flags across full/local/mixed attention.
  Corrected-math checkpoint/resume/retention tests and changed-math rejection
  passed. Experiment settings equivalence, README links, and whitespace checked.
- **Left for user / next step:** Run the stable config from scratch and compare
  curves/samples to the baseline. No substantial training, downloads, or speed
  benchmark run, and no active-process changes or dependency upgrades. Existing
  experiments and configs were preserved. Not committed or pushed.

## 2026-11-14 — Research MLX custom-kernel optimization

- **User observation:** User reports similar/worse generated examples and slower
  corrected-math training after 400k steps; no controlled quality/speed analysis
  performed in this session.
- **Research:** Official MLX 0.32.4 guides for custom Metal kernels,
  custom_function/VJP, and compile:
  https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html
  https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.custom_function.html
  https://ml-explore.github.io/mlx/build/html/usage/compile.html
- **Findings:** Python mx.fast.metal_kernel accepts Metal Shading Language source
  with explicit launch grid/threadgroups and output shapes/dtypes. Training needs
  a registered backward/VJP, commonly with a second custom kernel. mx.compile
  can fuse some ordinary operations first. Safe math matters for masked -inf
  and corrected reductions. Local standard MLX loss dispatches to fast.cross_entropy
  on Metal; our correction is composed array operations, so extra kernels and
  temporaries are plausible causes of slowdown, not a profiled attribution.
- **Scope / next step:** Explained the kernel model and proposed first optimizing
  corrected CE forward/backward, benchmarked against the reference and library.
  No kernels implemented, benchmarks run, production changes, or new docs made;
  user asked for general explanation only.

## 2026-11-14 — Compile MLX forward/backward

- **Changes:** Added opt-in `[training] compile_step=true` (default false).
  Compiles the complete loss/value-and-gradient function once, with model.state
  explicit as implicit inputs/outputs so optimizer updates cannot leave stale
  captured weights. Optimizer updates, validation, generation, logging, and
  checkpoint writes stay outside. Compilation is a runtime setting that may
  change on resume, unlike the stable_softmax model setting.
- **Experiment:** Added a compiled variant of the corrected 3:1 config, differing
  only in compile_step and output path. Notebook 05 benchmarks native, corrected,
  forward-only compilation, forward+backward compilation, and the full model.
  Uses synthetic tensors and synchronized evaluations; no data/checkpoints loaded.
- **Local measurements:** Forward-only compilation of corrected helpers showed
  negligible benefit (~1.0x). Compiling isolated CE+gradient together reduced one
  short measurement from ~12.9 to ~9.9 ms. Full four-layer model forward/backward
  at batch 10/context 256/vocab 8000, after warmup and five measured evaluations:
  native 11.183 ms, corrected 25.204 ms, compiled corrected 18.762 ms (~25.6% less
  time than corrected, ~1.34x throughput). This final repeat ran after our tests
  finished. Timings exclude optimizer, validation, generation, checkpointing,
  and first-use compilation; not a full-training throughput/quality result.
- **Verification:** All 45 offline tests passed. Checked compiled/uncompiled
  confident and masked-row gradients, updates with changing weights, tiny mixed
  models, checkpoint retention/resume, and toggling compilation during resume.
  Config equivalence, notebook code syntax, README links, and whitespace passed.
- **Left for user / next step:** Run the compiled config (or set compile_step in
  the existing config and resume normally) and compare observed progress timing.
  Notebook 05 reproduces isolated timings. No substantial training, custom GPU
  kernels, new dependencies, or active-process changes. Changes uncommitted.

## 2026-11-14 — Attention efficiency and model optimization audit

- **Audit:** Full attention computes the complete score matrix and masks it
  afterward. Existing SWA computes only nearby query/key tiles, giving O(TW)
  score work, but still materializes tile scores/weights and runs separate
  operations. Compilation does not substitute a specialized attention kernel.
  Packed QKV, batched heads, tied embeddings, and mmap batches are already used.
- **Research:** FlashAttention-2 uses tiling, online softmax/output accumulation,
  on-chip storage, skipped wholly future blocks, and masking at boundaries.
  Dense causal attention still has O(T²) arithmetic; local attention can restrict
  work to O(TW). Source: https://arxiv.org/html/2307.08691v1 . Current MLX API:
  https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.fast.scaled_dot_product_attention.html
  and version-pinned https://github.com/ml-explore/mlx/blob/v0.32.4/mlx/fast.cpp .
- **Local probe:** Float32 [1,4,256,32] inputs on Metal accepted causal and band
  masks with default fallback and finite forward/backward results. With
  force_fused=True, causal attention failed because head dim 32 is unsupported
  (message also notes float32/TF32 restrictions); band-masked attention failed
  because fused backward accepts causal masking only, not an array mask.
  Therefore the native fast API is not a verified fused drop-in for this setup.
  Installed Python API has no native window_size keyword. Changing head layout
  or precision needs a separate experiment; do not silently change architecture.
- **Other candidates:** Output logits at batch 10/context 256/vocab 8000 occupy
  ~78.1 MiB; one full layer's score matrix occupies 10 MiB. Corrected CE currently
  materializes full log probabilities and is a strong optimization candidate.
  Also consider measured optimizer/synchronization overhead, mixed precision as
  a separate test, and generation's full-prefix recomputation/all-position output
  projection. Learned positions require care when caching a sliding context.
- **Scope:** Research/code inspection and a tiny synthetic compatibility probe
  only. No production changes, new training, architecture changes, or speed
  benchmark in this audit. Recommend preserving reference attention, profiling
  components, then adding explicitly supported fused paths and corrected CE
  kernels rather than expecting a causal mask alone to avoid score computation.

## 2026-11-16 — Exploration backlog and fused full-attention experiment

- Added docs/explorations/README.md for explicitly parked topics; AGENTS.md
  records this cross-session convention as an exception to completed-work docs.
  Parked fused SWA: MLX 0.32.4 array-mask backward restriction, source, and next
  investigation (native window support or custom Metal kernels).
- Earlier speedup was compilation, not fused attention. Added opt-in model
  attention_backend=mlx_fused (reference remains default), using causal string
  mask and force_fused=True. Unsupported GPU/shapes fail rather than fallback;
  corrected softmax and SWA combinations rejected, PyTorch entry point rejects
  this MLX-only setting. Checkpoint model equality includes the new field.
- New sequential_gpt_mlx_full_fused.toml uses all-full attention, two heads of
  size 64 (previous four heads had unsupported size 32), native softmax, GPU,
  and compiled forward/backward. Existing token cache reused; new run required.
  For kernel-only comparisons set backend=reference with same other settings.
- Verification: 48 offline tests passed on Metal. Added output/QKV gradient
  comparisons at lengths 16/33/256, short-prefix inference at 1/7, compiled tiny
  model backward and generation, incompatible config rejection. Initial tight
  tolerances exposed float32 fused/reference differences: fixed-seed synthetic
  probes showed output max ~0.00204 and gradient max ~0.00189; tests allow
  atol/rtol 0.003. Short prefixes <=8 support fused inference but not backward
  in installed version; training config uses 256. TOML and git diff --check pass.
- Left for user: run new config and inspect loss, samples, and throughput.
  No substantial training or speed benchmark run; active training untouched.

## 2026-11-16 — Upstream fused SWA research

- Queried public GitHub API for all open MLX PRs and window/backward PR search;
  no open windowed-backward implementation found. Relevant native window PR
  #4734 merged 2026-10-23, after installed/latest stable v0.32.4. Current main
  supports window_size for forward but has explicit output_logsumexp + window
  rejection: window support for backward attention is NYI. Array mask restriction
  also remains. Updated exploration backlog with findings and source links.
- Release workflow schedules daily wheels/artifacts (scheduled publication is
  disabled by its publish expression); did not install builds or change venv.
  Main source itself still blocks fused windowed training, regardless of build.
- PR #4563 (merged Sep 29) explains Metal backward performance tradeoff: a
  specialized recomputing kernel did not improve speed; tiled Steel matmuls
  provided memory savings and speed. This supports implementation complexity as
  a likely reason for incremental coverage, not a confirmed maintainer reason
  for SWA specifically. No substantial computations or active-run changes.

## 2026-11-16 — Local SWA development setup

- Cloned upstream main at fc344c986c4169d99f76b5d95ae6b4a58a359a63 into
  ignored .local/mlx-swa; created experiment/windowed-backward branch.
  Read upstream AGENTS.md; no kernel edits or upstream submissions made.
- Created isolated .local/venv-mlx-swa and installed CMake, setuptools,
  typing_extensions, numpy, pytest, pre-commit. Training .venv unchanged.
- Added experiments/mlx_swa README and synthetic forward/QKV-gradient probe.
  Expected-failure flag checks the specific upstream window backward rejection;
  default mode requires implemented gradients. Covers self-only, partial tiles,
  window larger than sequence, and 256/64. Syntax and diff checks passed.
- BLOCKER: full Xcode is absent from /Applications; active developer path is
  CommandLineTools and xcrun cannot find metal. Build and GPU probe remain unrun.
  User must install/initialize Xcode and Metal toolchain, then follow README
  build/probe commands. Next: verify pristine build and reproduce guard, then
  implement window propagation and tile bounds in backward.

## 2026-11-16 — Save iteration before local kernel work

- Commit includes corrected softmax/CE, compiled MLX forward/backward, forced
  fused full-attention config, numerical/attention tests and benchmark notebook,
  exploration backlog convention, and isolated SWA development instructions/probe.
- Verification carried forward: 48 offline tests passed on Metal after model
  changes; SWA probe syntax and whitespace checks passed. Full training outcomes
  are user-run, not agent-verified.
- Xcode 27.2 and Metal Toolchain 27B47 now verified installed; metal --version
  works outside sandbox with DEVELOPER_DIR set. Updated build instructions.
- Isolated editable MLX build started in exec session 18709 and is still running
  at this checkpoint. Checkout fc344c9, local experiment/windowed-backward branch,
  .local/venv-mlx-swa. These ignored local assets are not included in this commit.
- Next iteration: inspect build result, run expected-failure SWA probe, then
  implement/test windowed backward. No upstream kernel edits yet.


### 2026-11-16 — MLX window backward, throughput metrics, and parked kernel experiments

- Added `mlx_fused_window` model backend and 4K 3local/1full training config.
  Preserved user's batch8/15625-step budget; corrected its explanatory comment.
  Window backend requires the isolated patched MLX environment. Reference and
  full-only fused backends remain available.
- Added cumulative elapsed/tokens/tok-per-second reporting to Torch and MLX
  training progress and CSV metrics. Notebook parser accepts both old and new
  CSV columns. Throughput includes in-loop reporting/evaluation/sampling costs.
- Local MLX starts at fc344c986c4169d99f76b5d95ae6b4a58a359a63. Saved three ordered
  patches: causal_window_backward, flash64_backward, flash64_nax_backward.
  First extends tiled backward with causal windows; second adds FP32/D64 on-chip
  SIMD kernels; third adds M5 TensorOps/register tiles and three tile shapes.
  Exact patch-chain reconstruction verified against current local source.
  Mode0(default)=tiled; mode1=SIMD/TF32off; mode2=NAX/TF32on. NAX16 means16×32
  Q/K tile. Other experimental restrictions: equal heads/lengths, causal,D64.
- Benchmarks located most time in forward/backward; optimizer compilation/data
  loading did not offer substantial gains. Smaller tiled backward blocks helped
  small batches. Original SIMD prototype saved memory but was slower and needed
  TF32off for consistent recomputation. NAX restored native TF32 compatibility.
  Short paired benchmarks suggested ~3–4% B2/~11% B8 gains over tuned tiled256,
  but user observed no noticeable gain in actual training. Parked without changing
  defaults. Resume with matched real-run timing and GPU counters before further
  tile reuse/pipelining work. BF16 and long-document continuation remain deferred.
- Verification before parking:60 strict attention comparisons across three NAX
  tile shapes; initial model-gradient differences <=7.57e-6; shape/precision guards,
  eager/compiled and window isolation passed. Default regression17tests and two
  experimental window tests passed. Original SIMD FP32 smoke still passed.
  Multi-update parameter equality failed, including unchanged-native repeats;
  small loss differences do not establish long-run quality. Diagnostic suites
  retain failed-array reporting; strict initial-gradient checks still raise.
- Kept reproducible scripts/tests/patches and concise experiment README. Raw results,
  intermediate reports and detailed session log archived locally under ignored
  `.local/mlx-swa-reports-2026-11-16/`; excluded from this commit at user's request.
  No long training/quality run performed by agent. Current user training left alone.
  Final commit checks: focused CPU test suite, Python syntax, notebook syntax and
  Git whitespace checks (outcome recorded below). User requested commit, no push.
- Final verification:29 focused tests ran (28passed,1expected skip for the custom
  MLX API in the stock environment). Experiment scripts and notebook code cells
  parsed/compiled; git diff --check passed. GPU tests were not rerun while the
  user's training is active; results above were obtained before that run.

## 2026-11-16 — Optimization review of saved training runs

- Read MLX/Torch optimizer loops and saved configs, metadata, checkpoints, and
  loss CSVs; no training or evaluation executed and no training behavior changed.
- Small 1.85M SWA model: validation ~9.009 at initialization, ~4.712 at 200k,
  ~4.691 at 400k. Larger 6.26M/4K run: ~9.031 to ~3.848 over 62.5k steps.
  Both one-pass budgets process 512M tokens; different model/context/eval windows
  mean their losses do not isolate the effect of model capacity.
- Current optimizer: matrix-only AdamW, betas (0.9,0.95), clip1, constant3e-4.
  Recommended next controlled experiment: linear warmup then cosine decay to
  10% of peak; first keep peak3e-4, other settings, and token budget fixed.
  Warmup is for fresh training, not a remedy for an existing late plateau.
  Scheduler implementation and user-run comparison remain future work.
- Run full-fused-01 config copy says3e-3, but metadata and checkpoint both say
  3e-4; do not treat it as evidence of an actual higher-LR experiment.
- Reference checked: https://github.com/karpathy/build-nanogpt/blob/master/train_gpt2.py
  uses linear warmup and cosine decay with a 10%-of-peak floor.

## 2026-11-16 — Lower-LR checkpoint continuation

- User requested a runnable lower-LR continuation. Selected completed 6.26M/4K
  SWA run gpt-mlx-swa-fused-4k-512m-01: checkpoint step62,500, validation~3.848.
  Added sequential_gpt_mlx_swa_fused_4k_low_lr.toml from its saved config:
  batch2 unchanged, constant LR3e-5, total68,750 steps (6,250 extra updates,
  51.2M targets). Fresh output base gpt-mlx-swa-fused-4k-low-lr-01.
- Resume now allows learning_rate changes and applies configured LR after loading
  optimizer state, retaining Adam moments/step and other compatibility checks.
  Updated MLX instructions. No scheduler or warmup added.
- Verified:13 MLX pretraining CPU tests passed, including exact restored weights,
  moments/step preservation and a lower-LR resumed update/checkpoint. Config model,
  tokenizer/data/cache identity, manifest and immutable training settings checked
  against source checkpoint; model/optimizer files exist. Whitespace check passed.
- Full continuation and GPU quality evaluation left to user. Command requires
  existing patched .local/venv-mlx-swa and --resume of the selected source run;
  compare held-out loss/sample quality to source. No active training modified.
- One isolated test invocation aborted during MLX import with duplicate nanobind
  DeviceType registration; immediate full-suite rerun passed all13 tests (1.38s).

## 2026-11-16 — Extend successful lower-LR continuation

- Inspected completed user-run gpt-mlx-swa-fused-4k-low-lr-01: steps62,500–68,750,
  val loss3.84849→3.67891; best at final step. Mean val over63,750–65,000 was
  3.71725 versus3.68684 over67,500–68,750, supporting further continuation.
  Observed runtime359.8s for6,250 updates. No new agent training performed.
- Added sequential_gpt_mlx_swa_fused_4k_low_lr_long.toml: total125,000 steps,
  constant3e-5 and batch2 unchanged, output gpt-mlx-swa-fused-4k-low-lr-long-01.
  Resume from low-lr-01 step68,750 adds56,250 updates/460.8M targets, reaching
  two total passes/1.024B targets; estimated54min at observed run speed.
- Verified source checkpoint model/optimizer files exist and config model/data/
  tokenizer/cache and all training fields except total steps match checkpoint.
  Whitespace check passed. User to run continuation and inspect validation trend
  and samples; plateau time remains unmeasured. No kernel/trainer changes.

## 2026-11-16 — MLX linear warmup and cosine LR decay

- Added opt-in lr_schedule="cosine", warmup_steps, min_learning_rate and optional
  lr_decay_steps to MLX TrainConfig. Constant remains default for existing runs.
  One-based update1 uses peak/warmup_steps; warmup ends at peak; cosine reaches
  floor on absolute lr_decay_steps (default training.steps), then stays there.
  No warmup starts at peak on update1. Invalid schedule/boundary settings reject.
- Trainer sets LR before each optimizer update. Absolute step determines LR on
  resume, retaining moments/count and avoiding warmup restart. Explicit decay
  horizon preserves curve when total budget is extended; schedule edits deliberately
  replan curve. Existing checkpoint LR override support retained.
- Added learning_rate CSV column (blank for initial/no-update row and Torch runs)
  and lr in MLX progress output. Updated stage README with settings/resume semantics.
  Reference: https://github.com/karpathy/build-nanogpt/blob/master/train_gpt2.py;
  local implementation uses explicit one-based peak/floor endpoints.
- New sequential_gpt_mlx_swa_fused_4k_cosine.toml is a fresh run using same4K model/
  batch2/cache, 125k total updates, 1250warmup, peak3e-4/floor3e-5. Output base
  gpt-mlx-swa-fused-4k-cosine-01. Existing active lower-LR continuation/configs
  untouched; no new training launched.
- Verification:27 focused CPU tests passed across MLX/Torch pretraining, checkpoint,
  and progress. New checks cover boundaries, validation, used/logged LR, serialized
  optimizer resume vs uninterrupted updates; existing compiled checkpoint test now
  also covers cosine and exact state equivalence. All MLX configs parsed/validated;
  sample schedule values2.4e-7(update1),3e-4(1250),1.65e-4(63125),3e-5(125000+).
  Standalone MLX config-validation import failed due sandbox Metal access; same
  lightweight command succeeded with escalation. Whitespace check passed.
- User to run fresh scheduled experiment and inspect validation/sample quality.
  No long GPU run or convergence result claimed.

## 2026-11-16 — Refresh training loss between evaluations

- User noticed train display changed only on eval. MLX and Torch loops now pass
  the latest batch loss to progress on every update; MLX also refreshes current LR.
  Cache scalar loss once after optimizer update and reuse for logging/display.
  Existing terminal throttle (1s interactive/30s redirected), validation and CSV
  cadence unchanged. Added concise MLX README explanation.
- Verification:25 focused pretraining/progress tests passed; git diff --check
  passed. No long training executed; running processes retain already loaded code.

## 2026-11-16 — Compare published LR ranges and schedules

- User asked whether3e-4→3e-5 is too narrow and how modern recipes compare.
  Verified primary sources: nanoGPT uses6e-4→6e-5 cosine after2000warmup;
  Llama3 405B uses8e-5→8e-7 cosine after8000warmup, then final linear annealing
  to0; DeepSeekV3 warms to2.2e-4 over2k updates, holds until10T tokens, cosine
  to2.2e-5 over4.3T, then final rates2.2e-5/7.3e-6; SmolLM3 uses2e-4 WSD,
  2000warmup and linear-to-zero decay over final10% updates.
- Ratio10x is a defensible baseline, not a tuned optimum for this project.
  Separate absolute peak, floor ratio, shape/horizon. Adam LR is not a fixed
  fraction of parameter values. Local cosine config's warmup starts2.4e-7.
  Suggested isolated comparisons: peak6e-4 with10%floor, or unchanged peak3e-4
  with1%floor3e-6; keep data/model/batch/budget fixed. No experiments run/changed.
- MiniCPM reports nominalLR0.01 with muP and parameter-dependent scaling;
  raw LR numbers across parameterizations cannot be copied directly.
- Sources: https://github.com/karpathy/nanoGPT/blob/master/train.py ;
  https://arxiv.org/html/2407.21783v3#S3.SS4 ;
  https://arxiv.org/html/2412.19437v2#S4.SS2 ;
  https://huggingface.co/blog/smollm3 ; https://arxiv.org/html/2404.06395v2

## 2026-11-17 — Explore training diagnostics before optimizer changes

- User wants established monitoring/gradient visualization/replay approaches
  before changing accumulation or optimization. Reviewed MLX loop: clip_grad_norm
  already returns global norm, currently discarded; logging has losses/LR/throughput.
  No trainer changes, app implementation, or computations performed.
- Discussed diagnostic priorities: preclip norm/clipping frequency; per-tensor
  gradient RMS and actual Adam update RMS/weight RMS; fixed train/held-out probe
  losses and token-level errors; optional activation statistics on fixed inputs;
  at fixed weights, multiple-batch gradient disagreement/noise estimates to assess
  accumulation. These suggest hypotheses, not definitive capacity diagnoses.
- Proposed modest replay UI: step slider over layer×time heatmaps, tensor details,
  fixed-example predictions, sampled metrics and sparse checkpoints. Individual
  weight movies/2D loss landscapes are secondary; projections cannot prove trapping.
  MLX lazy arrays require materializing preupdate snapshots if measuring true deltas;
  activation probes should be separate from compiled production forward/backward.
- Established references checked: TensorBoard scalar/histogram/embedding logging
  https://docs.pytorch.org/docs/stable/tensorboard ; TorchExplorer PyTorch module
  activations/parameters/gradient UI https://github.com/spfrommer/torchexplorer ;
  W&B watch source docs https://github.com/wandb/gitbook/blob/master/library/integrations/pytorch.md
  (live docs URL failed fetch); gradient noise scale https://arxiv.org/abs/1812.06162 ;
  normalized loss-landscape visualization https://arxiv.org/abs/1712.09913 ;
  Karpathy educational activations/gradient material https://github.com/karpathy/nn-zero-to-hero .
- No installation or external uploads. Further instrumentation awaits scope choice;
  existing training remains untouched. No claim about cause of latest plateau.

## 2026-11-17 — Optional MLX training-statistics collection and basic-model config

- User authorized statistics instrumentation before visualization/accumulation,
  returning to an earlier short-context model and parking attention optimizations.
  Added opt-in [statistics] every/probe_batches (default disabled), recorded in
  metadata. statistics.jsonl flushed per report, schema_version1, at initial/resume,
  update1, configured intervals, final update. No full tensors written to disk.
- Lightweight interval counters summarize every update's preclip global norm:
  mean,max,count,fraction above clip threshold. Reuse norm returned by existing
  clipping. Sampled reports capture materialized preupdate parameter snapshots
  and raw gradient RMS, then actual post-AdamW update RMS/weight RMS by tensor,
  with shape/element counts for later layer aggregation. Nearzero-weight ratios
  are null; absolute RMS remains. Initial row has no gradients/updates.
- Each report evaluates deterministic fixed train-corpus/validation windows using
  independent host RNGs and mode restoration. Probes are separate from ordinary
  val CSV. Records include snapshot/reduction/probe time, excluding deferred
  backward/compilation, file I/O and per-update norm/synchronization overhead.
  Extra backward work is not performed; raw gradients come from current train batch.
- Added sequential_gpt_mlx_diagnostics.toml: reference full attention, corrected
  math, T256,d128,L4,H4,batch10, compiled forward/backward, existing512M cache,
  200k total steps,2000warmup, cosine3e-4→3e-5. Eval250, stats1000×2probe batches,
  generation1000 with longer prompts; output gpt-mlx-basic-diagnostics-01.
  Cache/data manifest matches and budget512M targets/202statistics rows checked.
  No fitting/convergence outcome claimed. Existing4K configs untouched.
- Updated MLX stage README with command, fields/cadence/interpretation, and
  exploration backlog to prioritize basic fitting before4K/kernel work.
- Verification:30 focused CPU tests passed (2.30s), covering scalar math vs known
  gradients/weight deltas, interval reset/clipping fraction, deterministic probes,
  disabled mode/validation, JSONL CLI wiring/resume and flush, and exact identical
  weights/losses with stats on/off for eager and compiled tiny runs. Existing
  checkpoint, Torch, progress tests passed; git diff --check passed.
- No substantial training/download/GPU benchmarking launched. User to run new
  config and inspect fixed losses, clipping, layer gradients/updates, and report
  timing. Activation/noise-scale/token-error collectors and viewer remain unimplemented.

## 2026-11-17 — Prepare matched double-LR diagnostics experiment

- Created sequential_gpt_mlx_diagnostics_lr2x.toml from current diagnostics config:
  peak6e-4/floor6e-5, fresh output base gpt-mlx-basic-diagnostics-lr2x-01.
  Model/data/seed/batch/budget/warmup/schedule/reporting all unchanged.
- Parsed both TOMLs and asserted only LR endpoints and output directory differ;
  git diff --check passed. No training launched. User to run fresh (no --resume),
  then compare fixed probe losses, clipping and per-tensor relative updates at
  matched steps/tokens against baseline.

## 2026-11-17 — Analyze baseline and double-LR diagnostics runs

- User requested statistics analysis and notebook graphs. Read both completed
  gpt-mlx-basic-diagnostics(-lr2x)-01 runs:202statistics rows,802loss rows each,
  200k updates/512M tokens,1.85M parameters. Verified matching model, data/cache,
  tokenizer, seeds, budget, sampling, reporting, initial probe losses and tensor
  RMS; only training-config differences are2x peak/floorLR.
- Baseline/double final main val4.490215/4.497227; best4.441736/4.439418 both at
 185500; last10k means4.473583/4.484118. DoubleLR wins early(10k5.46765vs5.57755)
  then trails through middle(100k4.76470vs4.67098), finishes similar. No robust
  final advantage established. Probe val slightly favors double at endpoint but
  fixed train probe favors baseline; smaller probes use different windows.
- Weighted clipping fractions99.4165%/99.3600%; last50k mean preclip norms9.499/
 7.976. Raw gradients grow; blocks all have nonzero sampled gradient/update RMS.
  Final block update RMS~7.2e-6/~1.4e-5. No observed block-wide gradient disappearance;
  activation gradients/directions and gradient noise not collected.
- First attention-projection bias(128elements) contributes late sampled mean
 26.6%/26.0% of squared gradient norm; token embedding29.5%/38.0%. Final LayerNorm
  scale RMS1→14.34/15.91; token embedding final RMS0.0557/0.0994. Measured scale
  drift suggests activation/logit probes, not a confirmed failure mechanism.
- Suggested next controlled experiment: baseline LR schedule with grad_clip5
  instead of1; frequent clipping alone does not prove harm, especially under Adam.
  No inference that accumulation helps without noise/direction probes. No clear
  positive train/val probe gap, but no capacity diagnosis from that observation.
- Added notebooks/06_training_statistics.ipynb with matched-run assertions,
  tables,6embedded figures(loss/deltas/probes,norm/clipping,layer heatmaps,
  gradient-energy shares,scale drift), observations/inferences and proposed next
  test. Uses numpy,matplotlib,stdlib only; reads logs without model loading.
  Aggregated RMS uses element-weighted squared values; gradient shares use squared
  norm contributions. Updated notebook index and MLX README link.
- Installed already-declared analysis dependency matplotlib3.11.2 in .venv from
  cached wheels. Executed all8notebook code cells with stdout/PNG output capture;
  checked notebook JSON/syntax/execution outputs and visually inspected all6plots.
  Standalone PNGs under ignored artifacts/analysis/training-statistics/; notebook
  embeds graphs (~1.79MB). git diff --check passed. No training/evaluation run.
- Statistics JSONL~2.38MB/run; summed timed collector sections8.41/8.32sec versus
  total79.98/78.87min (~0.18%). This excludes sync/norm-transfer/I/O and does not
  measure incremental overhead; no stats-off speed comparison made.

## 2026-11-17 — Clip5 matched experiment and extended training probes

- User authorized grad_clip experiment config/command plus gradient-noise,
  activation and logit logging before next user-run training. Created
  sequential_gpt_mlx_diagnostics_clip5.toml with baseline3e-4→3e-5 schedule,
  T256,L4,d128,batch10,200k updates unchanged; only training-setting change clip1→5.
  Output base gpt-mlx-basic-diagnostics-clip5-01; new diagnostic flags enabled.
- Optional fixed-weight gradient-noise probes:K4 raw batch gradients every5000
  (also step0,1,final), independent host seed+4, same windows across reports.
  Logs mean-gradient norm, average batch norm, unbiased batch variance trace,
  squared-signal estimate ||gbar||²−S/K, noise/signal ratio, token-scaled noise
  estimate, mean pairwise cosine among nonzero gradients and probe timing.
  Nonpositive signal yields null ratios; no forced positive estimate. No clipping,
  Adam transform or optimizer updates. K4 is descriptive and tokens are correlated;
  not an exact optimal accumulation factor. 42reports/168extra backward passes.
  Reference read: https://arxiv.org/html/1812.06162v1 (simple noise-scale estimator).
- Added optional eager activation observer to GPT/Block, preserving identical
  unobserved forward arithmetic. On first fixed train-probe batch, log mean/std/
  RMS/absmax of embedding, normalized branch inputs, branch outputs, residuals,
  final norm. Logits get distribution/vocabulary std, entropy, max/target
  probabilities and top1 accuracy. Scalars only, no persistent tensors.
  Probes preserve model train/eval mode and training batch RNG.
- Extra options default off for older configs. Statistics schema2 retains existing
  fields, adds optional probes.activations/probes.logits/gradient_noise. Updated
  notebook06 loader to accept schemas1/2 without changing saved old-run plots.
  README documents command/cadence/fields/formula/finite-sample limits and overhead.
- Verification:39 focused tests passed (2.49s), including known-vector noise math,
  identical/opposed/zero gradients, uniform-logit entropy/probabilities, observer
  forward equality, mode restoration on failed probe, exact eager/compiled
  training weights/losses with all probes on/off, and CLI logging/resume with
  new flags. Existing checkpoint, Torch, progress, attention, numerical checks
  passed. Config comparison/cache identity/budget, Python/notebook syntax and
  git diff --check passed. No long training or GPU speed/quality claim.
- User to launch fresh clip5 run and compare existing stats against baseline;
  new fields have no historical counterparts. No accumulation implemented yet.

## 2026-11-17 — Analyze completed clip5 run and new probes

- User requested results check. Verified gpt-mlx-basic-diagnostics-clip5-01 completed
  200k updates with202stats/802loss rows; model/data/cache/tokenizer, measured
  initial tensors/probe losses match baseline; only training-config change clip1→5.
- Baseline/clip5 final val4.490215/4.495202; best4.441736/4.451872 at185500; last10k
  means4.473583/4.481474. Clip5 overall clipfraction61.438% vs99.4165%, but last50k
  clip5 also100%. No held-out improvement from loosening clipping; modestly worse
  main validation throughout most trajectory. Final small probe val favorsclip5
  by0.0047 but train probe slightly worse; no robust advantage established.
-42noise reports with four fixed2560token batches, all squared-signal estimates
  positive. Last50k median raw noise/signal5.59994, meanpairwisecos median0.15066;
  final ratio7.77506/cos0.11338/token-noisescale19904. Small-sample raw gradients,
  correlated tokens, one seed and reused probes do not establish exact optimal
  Adam/accumulation batch size. Supports testing accumulation4 (10240tokens/update),
  reverting baselineclip1 and token-matching budget512M/50k updates+LR schedule;
  no implementation or new training undertaken.
- First attention activation branch increasingly cancels embedding input: final
  input/output RMS0.05476/0.05356,sum0.01855; flattened cosine inferred exactly from
  RMS identity−0.94158 vs~0 atinitialization. Not proof of bug/information loss;
  possible normalization-scale sensitivity worth exploring later.
- Global logit std16.519 vs mean within-position vocabstd1.403; entropy4.820nats,
  mean maxprob0.2492,top1accuracy0.2648 on fixed training probe. Raw scale alone
  does not establish probability saturation. No calibration or held-out accuracy
  measured. Final block update RMS~7.0–7.2e-6; blocks remain active.
- Extended notebook06 with clip5 comparison/noise/activation/logit sections and
  four additional figures; prior analysis retained. Executed all12code cells,
  embedded10figures (~2.53MB), checked JSON/syntax/output integrity, visually
  inspected four newfigures, updated notebook index. StandalonePNG artifacts
  refreshed under artifacts/analysis/training-statistics. Whitespace check passed.
  Only log analysis; no model load/training/evaluation executed.
- Clip5 runtime80.53min; timed stats16.50s including noise4.89s; JSONL3.22MB.
  Does not isolate incremental overhead (norm transfer/sync/I/O excluded).

## 2026-11-17 — Implement MLX accumulation and prepare matched factor4 run

- User authorized gradient accumulation config/command; implemented optional
  training.gradient_accumulation_steps (positive integer, default1). Effective
  batch packed once and split into equal microbatches, averaging losses/gradients
  at fixed weights, materializing running sums to bound lazy graphs, clipping
  once, then one AdamW update. Steps/schedule/reporting count optimizer updates.
- Sequential epoch boundaries/tails, preparation budgets, throughput/token counts,
  and metadata now use effective batch B*A. Validation and fixed forward probes
  retain microbatch B to preserve existing windows. Gradient-noise probes average
  microbatch gradients for each effective-batch sample and report B*A*T tokens.
  Metadata adds effective_batch_size and tokens_per_update.
- Resume requires same accumulation factor, defaults missing old checkpoint field
  to1, and restores only completed optimizer updates, so no partial sums saved.
- Added sequential_gpt_mlx_diagnostics_accum4.toml: T256,L4,d128,H4 unchanged;
  microbatch10,A4→40sequences/10240tokens per update;50k updates/512M targets;
  warmup500,decay50000,LR3e-4→3e-5,clip1. Stats/checkpoint/generation250updates,
  noise1250,eval125 (every other baseline eval by tokens). Extended probes enabled.
  Adam betas/weight decay retained per update; fewer total updates intentionally.
  Output gpt-mlx-basic-diagnostics-accum4-01. Existing token cache identity and
  token budget match; no preparation/download needed. Fresh run, no --resume.
- Updated MLX README with command, effective-batch semantics, token-matched
  schedule/reporting, probe behavior, cache/epoch/resume handling. No accumulation
  changes to independent Torch trainer; no optimizer/LR scaling beyond config.
- Verification:44 focused tests passed(3.46s): accumulated gradients vs actual
  large-batch reference(eager/compiled), clip-once-after-average, sequential
  input/target coverage and wrap, tokens/optimizer counts, invalid factors,
  preparation cache budget includes accumulation, exact interrupted/resumed
  random/sequential compiled accumulated runs, rejection of factor changes and
  old checkpoint compatibility. Extended stats on/off still give identical
  training with accumulation; noise token counts effective. Existing attention,
  numerics, progress and Torch checks passed; syntax/config/cache/whitespace
  checks passed. No substantial training launched or quality/speed result claimed.
- User to run accumulation4 then compare losses by processed tokens against
  baselineclip1. Existing notebook step axes must account for4x tokens/update
  before adding the new run to analysis; historical baseline sections unchanged.

## 2026-11-17 — Analyze completed accumulation4 run

- User requested results check. Accum4 completed50k updates/512M targets with
  202stats/402metric rows. Verified same model/data/cache/tokenizer and measured
  initialization as baseline; same LR/clip1 with token-matched warmup/decay.
- Final main validation4.364533 vsbaseline4.490215; best4.350935 at492.8M tokens
  vs4.441736 at474.88M. Final perplexity78.61265 vs89.14059 (~11.81%lower).
  Accum slower early (0–128M matched mean delta+0.13882), then wins all300matched
  evaluations after128M. Matched last25.6M mean delta−0.110204 (20evals); whole
  last128M delta−0.106729. Fixed train/heldout probes4.261803/4.177821 vsbaseline
  4.371099/4.289553. Clear descriptive improvement for this seed/budget, not
  proof of seed-robustness or acceptable sample coherence (samples still weak).
- Overall clipping94.964%, again100%late; last25.6M interval normmean3.624 vs
  baseline10.563. Final LayerNorm weightRMS5.475vs14.336; firstattention activation
  cosine−0.446 vsclip5−0.942. Larger batch follows different scale trajectory;
  smaller raw norms cannot be attributed solely to variance reduction.
- Noise at identical initialization: ratio0.1322 vsclip5(singlemicrobatch)0.5112,
  consistent with4x averaging. Late median ratio5.07185/cos0.1660 vsclip5
  5.59994/0.1507 at different trained weights. Finalratio6.9957/token-scale71635.7
  is not evidence to set batchsize71k. Four fixed samples and raw-gradient estimate
  remain limited; late noise has not disappeared. Baselineclip1 lacks noise logs.
- Important mechanism ambiguity:4x fewer Adam steps at same betas/weightdecay
  changes token-scale momentum and cumulative regularization. Calculated isolated
  matrix decay product(exp sum log1p(-LR*WD))0.0369926baseline vs0.438559accum;
  this is not observed total weight shrinkage (gradients also act; LN vectors
  excluded). Future accumulated WD0.4 run could approximately restore baseline
  decay budget; repeat seed can check reliability. No new config/training started.
- Extended notebook06 with token-aligned4run comparison, matched deltas, noise
  and activation-scale plots. Executed all15code cells, embedded13figures(~3.22MB),
  visually checked3newfigures, checked JSON/syntax/output integrity. Updated index
  to explain accum_name and token comparison. No model loading/evaluation/training.
  Whitespace check passed. Prior notebook results retained.
- Observed runtime84.97min vsbaseline79.98; timed collector34.87sec. Not a controlled
  speed benchmark. Accum4 is current best quality baseline for next experiments;
  no claim that further accumulation/longer training will necessarily improve it.

## 2026-11-17 — Explain gradient-noise estimator and paper interpretation

- User requested calculation/paper takeaway/batch estimate explanation before
  further experiments. Re-read source2.2–2.6 andappendixA.1/A.2:
  https://arxiv.org/html/1812.06162v1 . Reviewed implemented estimator against it.
- Explained frozen-weight raw batch gradients, unbiased batch variance trace
  V=sum||gi-gbar||²/(K−1), corrected squared signal Q=||gbar||²−V/K, ratioV/Q,
  simple noise scale B*V/Q. Ratios are variance/squared-signal, not amplitude;
  negative/nonpositive Q is finite-sample uncertainty, logged null.
- Units: independent sampled windows are underlying examples; token scale is
  window count×fixedcontextlength, not an assumption of token independence.
  At same initial weights: B2560 ratio0.511→scale1309;B10240 ratio0.132→scale1354.
  Noise ratio decreases withbatch while underlying scale is approximatelystable.
- Prior19.9ktoken value was endpointclip5 estimate2560*7.775;would suggest
  ratio~1 at20k only at sameweights/distribution. Not a globally optimal batch.
  Current evolved-model estimate can differ, plus four fixedbatches are noisy.
- Paper predicts critical diminishing-returns batchscale at order-of-magnitude,
  distinguishes simplified traceΣ/||G||² from curvature-aware fullscale. Study
  tunes LR perbatch and does not directly prescribe lowest-validation-loss batch
  at fixedtoken budget. Parallel step savings are not serial accumulation speedup.
- Paper averages signal/variance estimates separately before ratio; our logger
  records lightweight four-batch point estimates (ratio biased/noisy). More probes
  or averaging components can improve reliability; no logging changes made here.

## 2026-11-17 — Prepare accumulation8 comparison config

- User requested factor8 config. Copied accumulation4 to
  sequential_gpt_mlx_diagnostics_accum8.toml: microbatch10,A8,effective80sequences/
  20480tokens;25k updates and250warmup,decay25k; LR3e-4→3e-5,clip1,WD0.1 unchanged.
  Stats/checkpoint/generation125updates,noise625 preserve token spacing;eval125
  corresponds to every other accumulation4 eval by tokens. All probes retained.
  Output gpt-mlx-basic-diagnostics-accum8-01; fresh run using existing cache.
- Parsed/compared TOMLs: only accumulation/step counts/report intervals/output
  differ; model/data/seed/optimizer parameters unchanged. Verified512Mtarget
  budget/cache identity and noise cadence divisibility. No code changes or
  training executed; no additional tests needed for config-only change.

## 2026-11-17 — Save gradient-noise explanation as Markdown

- User explicitly requested prior explanation in Markdown because formulas did
  not render in conversation. Added docs/pretraining/gradient_noise.md using
  note-template structure: frozen-weight noise intuition, V/Q estimator and
  correction, B*V/Q batch scale,19.9k worked example, ratio-vs-scale initialization
  table, paper takeaway, code differences, measured observations/open questions.
  Uses standalone $$ LaTeX blocks plus a plain-text formula fallback.
- Linked note from pretraining docs index and statistics module docstring.
  Checked balanced math/code fences, local links, Python docstring syntax and
  git diff --check. No runtime behavior changes, training or evaluation.

## 2026-11-17 — Commit and push optimization/diagnostics work

- User requested commit+push while their latest experiment trains. Reviewed all
  pending changes: MLX warmup/cosine schedules and LR overrides on resume;
  per-update train display; optional gradient/update/probe statistics, activation/
  logit and gradient-noise collection; gradient accumulation with token-correct
  preparation, progress and checkpoint compatibility; matched experiment configs;
  executed notebook06, gradient-noise note and updated instructions/backlog.
- Final verification for this snapshot:41 focused CPU tests passed(4.67s) across
  accumulation, statistics, pretraining, checkpoint, progress, prepare CLI and
  attention. Notebook15code cells/13embedded figures and new Python/config syntax
  validated; git diff --check passed. Did not rerun Metal/GPU checks or notebooks
  while user training is active; saved graph executions were verified earlier.
- Include source/configs/tests/docs/notebook+outputs and this log; ignored raw
  training artifacts, caches, checkpoints and local kernel assets remain local.
  No active run/config modified. Commit/push requested to origin/main.
- User-run work remaining: finish active experiment, analyze at matched token
  budgets, and choose next LR/weight-decay comparison. Discussed doubling LR and
  halving WD to preserve decay product; no such config/run created yet. Existing
  single-seed comparisons do not isolate accumulation's mechanism.

## 2026-11-17 — Analyze completed accumulation8 run

- Latest metadata by started_at is gpt-mlx-basic-diagnostics-accum8-01, completed
  25k updates/512M targets;202stats/202metrics rows. Matched initialization,
  model/data/cache/tokenizer against accumulation4 and verified same LR/clip/WD,
  token-matched schedule endpoints. No new training/model evaluation executed.
- Final main val4.416162 vsaccum4 4.364533 andbaseline4.490215;best4.409142 at
  24250updates/496.64M tokens. FinalPPL82.7779 vs78.6126(×4),89.1406(baseline).
  ×8 loses all200matched noninitial evals to×4: mean differences+0.19862first128M,
  +0.08184next128M,+0.05179next128M,+0.05386last128M. Last25.6M matched delta
  +0.053921(10evals). Fixedtrain/heldoutprobes4.29685/4.19510 vs×4
  4.26180/4.17782. ×4 remains best tested quality at this LR/budget.
- Noise improvement observed: last128M medianratio1.69587 vs×4 5.07185,
  meancosmedian0.37083vs0.16602 (different evolvedweights); finalratio1.9045,
  token-scale39004.4. Initialratio0.07583/token-scale1552.9,cos0.92965.
  Cleaner gradients did not yield better loss with unchanged LR and halfupdates;
  suggests testing higherLR, not proof that largebatches are intrinsically worse.
- Overall clipfraction89.764%,lastnormmean2.6206; finalLNweightRMS3.654vs5.475.
  Final logits trainprobe top1accuracy0.2480,entropy4.4583. Observedruntime74.11min
  vs×4 84.97; not a controlledspeedtest (evalcadence/hardwareconditions differ).
- Appended ×8 notebook section: token-alignedloss+matchedΔ, noise/cos plots,
  tables and observations. Suggested next experiment at same×8 isLR6e-4→6e-5,
  WD0.05 to preserve per-updateLR×WD; no config/run created yet.
  Executed all17code cells/15embeddedfigures(~3.61MB); visuallychecked2newplots,
  JSON/syntax/output validation and git diff --check passed. Updated notebookindex.
  New analysis remains uncommitted; earlier source snapshot was already pushed.

## 2026-11-17 — Higher-LR accumulation8 config and scaling explanation

- User authorized proposed ×8 higherLR/halfWD experiment and asked whether LR
  should scale8× with batch. Prepared sequential_gpt_mlx_diagnostics_accum8_lr2x.toml:
  peak6e-4/floor6e-5,WD0.05 vs×8baseline3e-4/3e-5,WD0.1; all other settings
  unchanged (25k updates,512M targets,250warmup,clip1,allprobes). Output base
  gpt-mlx-basic-diagnostics-accum8-lr2x-01. No training launched.
- Parsed/compared full TOMLs and cache budget; only LR endpoints/WD/output differ.
  Confirmed peak doubled andWDhalved preserve each update's LR×WD decay factor.
  No source changes; git diff --check passed. Full training remains user-run.
- Scaling explanation: ×8 vsoriginal×1 gives sqrt8 peak8.49e-4 or linear8 peak
  2.4e-3; ×8 vsbest×4 is only2×batch, giving sqrt2 peak4.24e-4 or linear2 peak6e-4.
  Prepared6e-4 is a reasonable first retuning point, not a claim of optimality.
  FullAdam SDE scaling also changesbetas/epsilon, unlike this LR-only retuning.
- Primary sources checked: Malladi author explanation
  https://sadhikamalladi.github.io/blog/2024/01/22/SDEs-ScalingRules/ ;
  https://arxiv.org/abs/2205.10287 ; gradient-noise paper §3.1/A.2/E.2
  https://arxiv.org/html/1812.06162v1 . SGDlinear/Adamsqrt heuristic and empirical
  exponents0.5–1 saturating with batch; no unconditional8×LR rule claimed.

## 2026-11-18 — Analyze higher-LR accumulation8 result

- Latest run accum8-lr2x-01 completed25kupdates/512Mtargets,202loss/202stats rows.
  Confirmed same initialization/model/data/cache/tokenizer as×8 and×4. Versus×8,
  onlyLR peak/floor doubled andWDhalved; LR×WD unchanged at bothendpoints and thus
  whole identical-shape schedule. No new training or model evaluation performed.
- New best: finalmainval4.314426,best4.300937 at496.64Mtokens,PPL74.77069.
  Compare×4 final4.364533/PPL78.61265(~4.9%PPLgain),×8 final4.416162/PPL82.77793
  (~9.7%PPLgain). HigherLR wins every matched noninitial eval againstboth.
  Last25.6MmatchedmeanΔ−0.049592vs×4/−0.103513vs×8. Train/heldoutfixedprobes
  improve to4.187645/4.104408. Supports LR retuning at largerbatch; not optimality
  or multiseedrobustness. Multiplicative decay schedule unchanged vs×8, so altered
  shrinkagefactor alone cannot explain result.
- Newrun81.748%updatesclipped;late medianrawnoise/signal2.90070 versus×8
  1.69587,cos0.25580vs0.37083. Bettervalidation despite higherlatemeasurednoise;
  different trainedweights and lowernoise is nottrainingobjective. FinalLNweight
  RMS4.28461vs×8 3.65418; logits entropy4.3513,top1trainprobeaccuracy0.2668.
  Sample grammar/coherence still weak. Runtime72.70min observed, not speedbenchmark.
- Added higher-LR notebooksection with table, matchedlossdifferences andnoise/cos
  comparisons. Executed all18codecells,16embeddedfigures(~4.07MB), visuallyinspected
  new4panel figure, validatedJSON/syntax/outputintegrity and git diff --check.
  No source changes or tests beyond analysis validation needed. No newexperiment
  config started by this resultscheck; currentnewbest setup remains×8,LR6e-4,
  floor6e-5,WD0.05,clip1 for future comparisons.

## 2026-11-18 — Review warmup, Adam betas, and remaining bottlenecks

- Reviewed current best config and model/data/optimizer code: warmup250/25k
  updates (1%,5.12M tokens), hardcoded Adam betas(0.9,0.95),1.850112M parameters
  including1.024M token embeddings and32,768 positional parameters. No obvious
  shift/mask/accumulation/decay correctness issue found; not an exhaustive audit.
- Single real256-token checkpoint forward/backward comparison on CPU passed:
  MLX/PyTorch loss absolute error9.54e-7,gradient relativeL2 error4.53e-6.
  Temporary audit script in/private/tmp; MLX import required sandbox escalation.
  Three Russian strings round-trip through tokenizer; three cache excerpts are
  readable heterogeneous web text with some boilerplate, not a corpus-wide audit.
- Reviewed warmup paper https://arxiv.org/abs/2406.09405 ; tied-beta article
  https://kexue.fm/archives/11593 (full page403; search-indexed excerpts only),
  optimizer comparison https://arxiv.org/html/2509.02046v1 and Hyperball paper
  https://arxiv.org/html/2606.16899v1 . Tied-beta bound concerns update stability,
  not universal convergence optimality; Hyperball is a separate optimizer change.
- Explained stationary EMA variance/lag assumptions and raw-gradient versus
  momentum-filtered noise. Suggested real-text overfit sanity check, wider model
  at fixed context, data ordering/quality checks, and isolated beta/warmup tests.
  No optimizer/config changes or training launched. Broader experiments remain
  user-run; current512M budget is200k microbatches,25k accumulation8 updates.

## 2026-11-18 — Run real Russian passage memorization diagnostic

- User explicitly requested running the test. Added/executed notebook07 with
  original289-token Russian passage, existing8k tokenizer, fresh1.850112M GPT,
  reference stable attention/context256, compiled production train loop,
  batch4/accumulation2, Adam(0.9,0.95),clip1,WD0.05,LR6e-4→6e-5,
  20warmup/1000updates. No production training source/config changed.
- First run(single passage+EOS=290tokens) has only34 possible256-token window
  starts,0–33. Loss~4.77e-7 and opening continuation exact, but prompts at64/128
  introduce unseen start positions and fail exact continuation. Preserved result:
  artifacts/pretraining/memorization-20261118-085320-271520.
- Second fresh run repeats passage twice(580tokens includingEOS), permitting
  starts0–323. Same architecture/settings/seed. Loss9.018880→0.002150 in1000
  updates/21.2seconds. Three64-token continuations atoffsets0/64/128 match exactly
  for greedy AND production temperature0.2 generation. Teacher-forced accuracy
  100%,100%,99.375%. Public checkpoint load preserves logits exactly.
  Result:artifacts/pretraining/memorization-20261118-085459-496348/summary.json.
- Notebook retains both runs,metrics,two embedded loss plots,all sample outputs,
  short interpretation and rerunnable cells. Added notebookindex entry. Verified
  codecell syntax/execution counts,embedded figures,saved pass/lowtemperature
  matches; visually checked final loss curve. GPU required approved escalation.
  Core path can memorize real text; generalization/full web-cache pipeline and
  accumulation8 are not established by this diagnostic. Wider-model/data/beta
  experiments remain unrun. No commit/push requested.

## 2026-11-18 — Prepare width256 capacity experiment

- Added sequential_gpt_mlx_diagnostics_width256.toml from current best accum8/lr2x
  config. Only functional changes: d_model128→256,stable_softmax=false at user's
  request,output gpt-mlx-basic-diagnostics-width256-01. Four layers/four heads,
  context256,reference attention,optimizer/schedule,all statistics remain unchanged.
- Budget remains25k optimizer updates/512M targets,20,480tokens/update,warmup250,
  LR6e-4→6e-5,WD0.05,clip1. Parsed TOML,validated GPTConfig,tokenizer/cache budget,
  verified exactly those three setting differences and unused output directory.
  git diff --check passed. No training launched; provided fresh-run command.

## 2026-11-18 — Analyze completed width256 experiment

- Confirmed completed25k updates/512Mtargets,202metrics/202statistics rows,
  5,273,088parameters. Data/cache/tokenizer,training/schedule,statistics and
  generation settings identical to previous best accum8/lr2x. Model differences
  are width128→256 AND stable_softmax true→false; effects are not isolated.
- Finalval3.818663 vs4.314426;PPL45.5433vs74.7707(39.09%lower),best3.805525 at
  step24250/496.64Mtokens. Wins all200matched evals after first update. Finalfixed
  train/heldoutprobe3.674362/3.611879vs4.187645/4.104408. Trainprobe top1accuracy
  34.6875%vs26.6797%; both train/heldout improve, no evidence of a growing
  overfitting gap from these probes. Final maintrain minibatch3.58393 is not a
  fixed trainset metric. Validation20k→25k improves3.854132→3.818663.
- Clippedupdates51.00%vs81.748%,lastintervalboth100%; finalnormweightRMS
  3.29187vs4.28461. Late(>20k) rawnoise/signalmedian8.1683vs2.9007,cosine
  .1090vs.2558 at different trainedweights, not evidence noise caused worse loss
  or an automatic batchsize recommendation. Saved generation remains incoherent
  with grammaticalerrors, despite large loss gain. Observedruntime45.88vs72.70min;
  softmax/hardware effects not separated in a controlled speed experiment.
- Appended notebook06 section,table,4panel token-aligned comparison and findings;
  updated notebookindex. Executed all19codecells(read-only analysis),preserved
  earlier outputs,embedded newplot and visually inspected it. JSON/code syntax,
  saved outputs and git diff --check verified. No training/new evaluation/config
  launched; width256/native-softmax is current best tested setup.

## 2026-11-18 — Prepare and start larger data cache

- User requested scaling512M cache to~2B. Added width256_2b config:100k updates
  and100k cosine decay,exact2.048B targets(4×512M),newcache fineweb2-rus-2b-tokens
  andnewrun gpt-mlx-basic-diagnostics-width256-2b-01. Allmodel,optimizer,diagnostics,
  data/tokenizer settings and absolute250-update warmup unchanged. Fresh training
  tests larger data AND longer training with stretched decay; not a data-only
  comparison. Existing cache/run remain intact.
- Validated TOML/GPTConfig/tokenizer,budget2,048,000,001cached IDs=8,192,000,004
  trainfile bytes,exactlyfour setting differences(steps,decay,cache,output),unused
  directories and~594GiB availabledisk. Added module README prepare/train commands.
- Started user-requested preparation with network/HF-cache escalation. Initial
  nohup launcher did not survive tool shell and wrote no cache; relaunched via
  persistentexecsession88519. Confirmed liveprogress>30Mtokens; preparation still
  running at handoff(~1.2Mtokens/s observed,roughlyhalf-hourtotal). Cache is ready
  only when manifest.json is published after bothsplits; no completed-cache claim.
  No training launched. Next: verify manifestcounts,validation and existing512M
  prefix after preparation; user can launch fresh training with supplied command.

## 2026-11-18 — Keep terminal progress visible when narrow

- Removed progress-line truncation for interactive terminals. It now writes the
  complete status string after clearing the current row; terminal soft-wrap shows
  all fields on multiple rows at narrow widths. Refresh still replaces the line.
- No tests run per current session instructions.

## 2026-11-18 — Add isolated μP/μTransfer proxy experiment

- Research: original μTransfer remains a useful width-transfer method when the
  model uses μP and coordinate checks pass (Yang et al., 2022,
  https://arxiv.org/abs/2203.03466). Microsoft `mup` is PyTorch-focused and
  archived; it does not plug into this MLX trainer. u-μP (ICLR 2025,
  https://proceedings.iclr.cc/paper_files/paper/2025/hash/e3130a164f5c724e37271b93bc76dd28-Abstract-Conference.html)
  is a unit-scaled variant, not required here. A recent empirical paper finds
  AdamW weight-decay transfer can be problematic at long horizons and proposes
  width-aware decay (https://arxiv.org/abs/2510.15262); current prototype keeps
  decay fixed. A 2026 theoretical extension studies several other optimizers
  (https://arxiv.org/abs/2602.20937).
- Added opt-in `parametrization="mup"` to GPTConfig, base-width attention and
  tied-readout scaling, fan-in-scaled hidden initialization, and matrix-only
  width-scaled AdamW updates. Standard configs remain on the existing path.
  Added standalone random-window proxy LR sweep and notebook 08 to compare
  activation/update RMS across widths. Added exact command/instructions; use
  the 512M cache and test a short width-256 continuation before using the 2B
  cache for a MuP run.
- The sweep and coordinate notebook were not executed: current environment lacks
  MLX and NumPy. Python syntax, notebook JSON, and `git diff --check` passed. No
  training launched. Implementation is an educational prototype, not yet an
  established μTransfer result; inspect the coordinate check before interpreting
  proxy LR candidates. Preserve existing standard checkpoints/configs.

## 2026-11-18 — Run initial μP coordinate check

- After explicit elevated execution restored Metal access, ran notebook 08's two
  code cells on widths 64 and 128. Both one-step updates completed. Loss was
  4.85278/4.85226. Embedding RMS fell 0.00355→0.00252 and attention-output
  RMS rose 0.000107→0.000180; corresponding hidden matrix update RMS roughly
  halved. The optimizer also currently treats 2D embedding matrices as hidden
  matrices. This is a failed/inconclusive coordinate check, not evidence that
  hyperparameters transfer. Corrected sweep report to preserve the base LR at
  target width and report the separately width-scaled matrix LR. Do not run the
  proxy sweep as a μTransfer experiment until parameter treatment is fixed and
  the width check repeated.

## 2026-11-18 — Correct embedding optimizer classification and rerun check

- Made MLX optimizer updates path-aware so token/position embeddings use base
  Adam LR, while hidden 2D matrices retain width-scaled AdamW LR. Reran
  notebook 08 cells with Metal access at widths64/128. Embedding update RMS is
  now 0.000299995/0.000299970 (previously 0.000150/0.000075); position
  embeddings likewise ~0.000300. Hidden first-MLP matrix update RMS remains
  0.000149905/0.000074909. Initial losses and activation RMS are unchanged:
  embedding 0.003551/0.002517, first attention output 0.000107/0.000180.
  Therefore the optimizer bug is fixed, but this initial activation check does
  not establish μP transfer. Sweep remains unrun.

## 2026-11-18 — Measure one-update functional change across widths

- Ran a same-seed synthetic-batch one-update check at widths64/128/256,
  base width32 and base LR3e-4. Initial loss 4.85278/4.85246/4.85217;
  updated loss 4.84242/4.84373/4.84475. Embedding activation change RMS
  0.000461/0.000459/0.000463 and first attention-output change RMS
  0.000308/0.000305/0.000320 are roughly stable. First MLP-output change RMS
  0.000324/0.000354/0.000465 drifts upward. Logit change RMS
  0.003266/0.002014/0.001493 shrinks, as does initial logit RMS
  0.008200/0.003816/0.001822. Current tied-readout scaling therefore needs
  correction before treating the proxy LR sweep as μTransfer.

## 2026-11-18 — Diagnose remaining logit-RMS drift

- Expanded the eight-update coordinate check to seeds7/17/27 at widths64/128/256.
  Full-vocabulary logit change RMS consistently decreases (~0.013→0.0093),
  but target-token logit mean change is stable at ~0.0673–0.0676 across all
  nine runs. Loss improvement is stable at ~0.0672–0.0676. Embedding and
  early hidden activation changes are also comparable. The RMS drift is a
  less task-relevant aggregate of all vocabulary logits, not evidence of a
  shrinking target-token training response in this check. Kept the principled
  μP output scaling; added loss-improvement and target-logit fields to the
  coordinate report. Full proxy-to-target LR transfer remains to be measured.

## 2026-11-18 — Show proxy sweep progress

- Added flushed step-0 and per-evaluation train/validation/best-loss progress
  for each LR candidate (default every100 of1000 steps). The final JSONL output
  remains one row per candidate. Python compilation and git diff --check passed;
  full GPU sweep remains for the user after the concurrent 2B run finishes.

## 2026-11-18 — Run proxy and target μP hyperparameter search

- Confirmed previous 2B standard run finished at step100,000. Updated sweep to
  use effective batch80 via8 microbatches of10, real .bin token cache, LR×WD
  grid, matching seed/data order, and incremental JSONL results. A three-update
  batch80 check completed. All substantive candidates used 2,000 updates,
  100-step warmup, cosine decay to10% peak, and validation every250 updates.
- Initial width128 LR bracket at WD0.05: LR .0012/.0024/.0048/.0096/.0192/
  .0384 produced best val5.151/4.864/4.795/4.703/4.850/4.816. Refinement
  .0068/.0136 gave4.713/4.691. At LR.0136, WD0/.05/.15/.3/.6/1.2/2.4
  gave4.695/4.691/4.637/4.609/4.564/4.609/4.721. Target width256 with
  WD.6 and LR.0096/.0136/.0192/.0384 gave4.523/4.480/4.392/4.403;
  WD1.2 at LR.0192 gave4.398. These files use a now-corrected extra factor
  in μP attention scaling, so are exploratory only.
- Corrected μP attention scale to 1/head_dim (the previous code multiplied by
  base_width/d_model again). Multi-seed eight-update coordinate check still
  showed similar target logit gain/loss improvement across widths. Reran the
  decisive proxy and target LR pair under corrected code, WD.6: width128
  LR.0136/.0192 yielded4.55346/4.58600; width256 yielded4.43446/4.35727.
  Thus exact proxy optimum failed to transfer in this short run; target
  preferred .0192. All corrected results saved separately. No 2B μP run.
- The 2,000-update sweep covers40.96M train targets/candidate and reaches LR
  floor at step2,000. It does not establish the best settings for a100k-update
  schedule or long-run weight decay; use a longer target pilot before spending
  the complete 2B-token budget. Syntax and git diff --check passed.

## 2026-11-18 — Untie μP readout and fix width scaling

- μP-only MLX GPT now uses a separate zero-initialized vocabulary readout;
  standard GPT retains its tied head. Input embeddings keep fixed 0.02 init;
  hidden matrix initialization scales as 0.02*sqrt(base_width/d_model).
  μP readout and embeddings use base Adam LR, hidden matrices use the
  width-scaled AdamW LR. Standard optimizer behavior is preserved by its
  original apply_gradients path.
- Added an eight-update synthetic coordinate script and ran widths64/128/256.
  Initial first attention output RMS 0.002152/0.002249/0.002218 and first MLP
  output RMS 0.006553/0.006367/0.006401. Eight-update loss
  4.78455/4.78466/4.78463 from identical 4.85203 initial loss. First
  attention-output change RMS 0.001528/0.001470/0.001572 and last residual
  change RMS 0.009156/0.008734/0.008802. Logit change RMS still decreases
  0.01301/0.01074/0.00931, so coordinate stability is approximate, not proven.
- Fixed sweep's actual cache format (.bin memmap), missing optimizer import,
  and candidate seed mismatch. A 3-update real-cache sweep smoke check ran on
  Metal and emitted valid JSON. No full proxy sweep or target training run.

## 2026-11-18 — Plot μP sweep results

- Added notebook 09 with the initial LR pass, wider LR and decay brackets,
  earlier width-256 checks, and corrected comparison at both widths.
- Executed all four code cells with the analysis environment and embedded
  three figures from the seven saved JSONL files. No training was run.

## 2026-11-18 — Prepare matched four-width μTransfer test

- Enabled μP widths below and at base width, preserving the base LR/no decay
  treatment for embeddings and readout at the base width. Sweep output now
  records final validation loss and evaluation histories, and distinguishes seeds
  and run settings when skipping completed candidates.
- Documented a matched 32/64/128/256 grid and added notebook plots for the
  shared LR grid and validation histories. The full grid was left for launch.
- Verified two Metal updates each at widths 32 and 64 on the real cache.
  Both runs saved final loss and evaluation histories. Syntax checks passed.

- Broadened the documented first-pass width grid to seven logarithmically
  spaced LRs from 1e-4 through 1e-1. Refine and repeat seeds near the observed
  minima after the broad pass. No training launched.
- Switched the first-pass grid to exact powers of two from 2^-13 to 2^-3
  (44 candidates), with a dedicated JSONL path and matching notebook ticks.
  Verified the documented rates and notebook syntax. No training launched.
- Added sweep training throughput per evaluation interval and per candidate.
  Rates count targets across all microbatches and exclude validation time.
  Python compilation passed.

- Plotted all 44 completed four-width sweep candidates in notebook 09. Saved
  LR response curves, validation histories at the width-32 choice, and
  throughput for 41 timed candidates. Executed the plotting cell on saved data.

- Prepared a fresh width-256 μP run for the existing 2.048B-token cache.
  Uses base LR 2^-7, zero decay, and the standard run's batch, warmup,
  schedule length and diagnostics. Checked TOML, cache budget and byte size,
  tokenizer path and fresh output path. No full training launched.

- Fixed the shared terminal progress display to wrap explicitly at the current
  width and erase all rows of its previous status before writing the next one.
  Added a resize regression check covering narrow to wide and back. All six
  progress tests passed. Redirected output retains sparse plain-text updates.

- Prepared the training configs, μP sweep, analysis notebooks, and terminal
  progress fix for commit. Earlier checks and experimental limits are recorded
  above. The user launched the width-256 μP run, and its results remain to be
  analyzed when training finishes.

## 2026-11-18 — Retire older experiments before architecture work

- Consolidated matched loss comparisons, the standard 2B reference, and lessons
  from clipping, noise, memorization, attention, and kernel benchmarks in
  docs/models/experiment_findings.md.
- Moved 35 legacy run directories, old plots/benchmarks, 17 experiment configs,
  notebooks 04–07, and the parked MLX SWA toolkit into ignored
  artifacts/archive/pre-mup. Tracked files are also recoverable at a22d1a8.
  Updated current usage docs and historical pointers.
- Preserved μP configs, notebooks, scripts, sweep outputs and run directories,
  usable token caches and tokenizer, generic quickstarts, and model/trainer code.
  No training or GPU evaluation launched.
- Verified live documentation links, remaining TOML files, archived dense 2B
  metrics and model checkpoint, both cache manifests, and all 44 saved μP grid
  rows. The existing user-authored MoE note retains its original whitespace.

## 2026-11-18 — Add opt-in rotary position encoding

- Added learned/rope model selection for PyTorch and MLX. RoPE replaces the
  learned position table with adjacent-channel query/key rotations before
  causal attention. Existing configs default to learned positions.
- Added a 2,000-update width-256 μP pilot on the existing 2B token cache and
  instructions for a matched learned-position control. Parked the mixed
  RoPE/NoPE experiment for follow-up.
- Four existing PyTorch attention tests passed. Verified relative score
  invariance, mixed-window PyTorch backward, MLX/PyTorch rotation agreement,
  two compiled μP updates on Metal, and MLX generation. Checked pilot TOML and
  cache coverage. No substantial training launched.

## 2026-11-19 — Add cosine annealing branches on MLX resume

- Added `--anneal-steps N` to branch from a checkpoint's actual optimizer LR
  and reach zero on the final update. The saved branch config retains the
  original schedule for interrupted resumes. Normal resume remains compatible.
- Run gpt-mlx-mup-width256-2b-03 ended at absolute step 100,000 with validation
  loss 3.72708, best 3.71071 at step 92,500, and final logged base LR 0.00078125.
  Its final checkpoint is the proposed branch source. Parked RoPE meanwhile.
- All three MLX checkpoint tests passed, including the saved LR versus config
  peak, cosine midpoint, exact zero, and identical final model and optimizer
  state after interruption. No substantial anneal training launched.

- Plotted base μP runs -02/-03 and both anneal branches by absolute update in
  artifacts/analysis/mup-anneal-branches.png. All runs agree at fork step
  100k, validation 3.72708. At +1k, short/long anneals were 3.71399/3.74932.
  The long anneal finished at 3.69969 after +4k, below the base best 3.71071.
  Read saved metrics only.

## 2026-11-19 — Prepare matched fresh-data anneal experiment

- Fork all seven runs directly from the final step-100,000 checkpoint of
  gpt-mlx-mup-width256-2b-03. The control holds base LR 0.00078125 for 20k
  updates. Test cosine anneals of 1k/3k/6k/10k/15k/20k and compare each
  endpoint with the control at the same update.
- Switched the preparation budget from 819.2M to 409.6M targets when the
  user clarified the fork point. Started the corrected cache preparation.
  It skips 1,538,808 nonblank documents in source order, checks the tokenized
  boundary document, and copies the old validation split byte-for-byte.
  The original cache was unpinned, so the boundary check does not certify
  the entire dataset revision or eliminate duplicates.
- Added explicit --resume-new-cache for sequential continuation with
  identical validation, retaining model/optimizer state and absolute steps
  while restarting the cache cursor. Persist the cursor origin for regular
  resume and anneal resume. All four checkpoint tests passed, including
  direct anneal with the cache switch. Training branches were not launched.
- Fresh cache completed with 409,600,001 IDs across 258,862 documents. Verified
  the manifest, file sizes, and identical validation bytes. Checked that the
  control LR matches the source optimizer's float32 LR.

## 2026-11-19 — Defer IsoFLOP experiment until after architecture work

- Parked the proposed three-budget/four-width IsoFLOP calibration and single
  larger prediction check in docs/explorations/README.md. Current priority is
  RoPE, followed by RoPE/NoPE and other architecture experiments.
- Documentation change only; no scaling-law runs launched.

- Analyzed the completed seven-run fresh-data branch experiment in notebook10.
  Confirmed common checkpoint, cache, model, data offset, initial loss and
  completed endpoint/zero LR per anneal. Executed three code cells and embedded
  two figures, also exported PNGs. Visually inspected both figures.
  Anneal endpoint losses at1k/3k/6k/10k/15k/20k were3.71462/3.72337/
  3.72479/3.72594/3.72063/3.71895. All beat the control at equal steps;
  constant control ended3.75668. This fresh-data experiment did not beat the
  base historical best3.71071 or the old-data4k endpoint3.69969.

## 2026-11-19 — Prepare larger-batch anneal comparison

- Added configs and a sequential script for 2x/4x/8x effective batches versus
  the completed 1k anneal. Accumulation16/32/64 and updates500/250/125 all
  consume20.48M targets from the same fresh prefix and use the same saved LR.
- Added explicit --allow-accumulation-change limited to a new-cache anneal,
  retaining strict ordinary-resume checks. Four checkpoint regression tests
  passed, including rejection without the flag and correct new batch size
  and cursor with the flag. Checked shell syntax. Full trials left to user.

## 2026-11-19 — Prepare staircase annealing comparison

- Added staircase LR schedule holding100/50/25/10% over successive quarters,
  reaching the floor at the final update. Added explicit anneal-schedule
  selection and persisted it for interrupted resumes, retaining cosine defaults.
- Prepared1k/3k/5k configs at original effective batch80 from the same step100k
  checkpoint and fresh-data prefix, plus a sequential launch script.
  Five checkpoint tests passed including exact staircase boundaries and
  interrupted-resume model/optimizer equivalence. Full runs left to user.

- Added larger-batch comparison to notebook10 with token-aligned validation
  curves and noise/variance/cosine plots, executed on saved results and visually
  inspected both exported figures. Final losses baseline/2x/4x/8x:
  3.71462/3.71083/3.70965/3.71085. Final noise/signal:
  75.37/17.78/6.63/3.13; variance scales approximately inversely with batch.
  Four-batch fixed probes and different endpoint weights limit causal claims.
  No training launched.

- Checked completed staircase runs and added curves to notebook10. Endpoints
  1k/3k/5k:3.71549/3.71989/3.72195, all below matched constant controls.
  Staircase minus cosine endpoint loss at1k/3k:+0.00088/-0.00349.
  Final raw noise/signal27.04/36.55/36.43. No5kcosine comparator exists.
  Saved staircase PNG and notebook output. No training launched.

## 2026-11-19 — Prepare 150M-target RoPE architecture run

- Added fresh width256/four-layer μP RoPE config for7,325 updates/150.016M
  targets on the original2B cache. BaseLR2^-7,zeroWD,clip1,batch80 unchanged;
  warmup250updates,cosine reaches10%floor atupdate7,325. Updated run command.
- Validated TOML/model configuration,cache identity,token budget,and unused
  output path. GPU behavior was verified in the earlier RoPE implementation
  checks. Full150M training is ready for the user to launch.

## 2026-11-19 — Add interactive transformer architecture explorer

- Added standalone notebooks/transformer-explorer.html with current RoPE,
  learned-position μP, earlier standard width128, and proposed width512
  presets. Controls expose context, width, head count, depth, vocabulary,
  microbatch and tied/independent output weights.
- Selectable blocks show residual paths, QKV projection, heads, RoPE, and4x
  GELU MLP shapes. Parameter breakdown and reference attention score memory
  update with controls. Counts match saved model metadata. JS syntax and
  preset/head/context calculations passed a DOM-stub execution check.
  Browser appearance was not inspected. No training launched.

- Fixed transformer explorer stack interactions with delegated component
  selection. Added explicit selected labels, per-layer weight paths, and
  clickable token/position embeddings, final norm and output projection with
  parameter counts and tensor shapes. JS syntax and simulated DOM click checks
  passed for layer3, embeddings, norm and tied/untied output inspectors.

## 2026-11-19 — Prepare narrow-window RoPE comparisons

- Confirmed archived context256 experiments used window64. Window256 belonged
  to the later context4096 setup and was an experimental choice.
- Added window32 and16 configs using three local layers plus final full
  attention, matching the all-full RoPE150.016M model/training settings except
  window/layout and output path. Validated GPTConfig and exact settings
  differences. Reference tiling supports both windows; speed remains to be
  measured. No training launched.

## 2026-11-19 — Probe first-position attention preferences

- Read-only Metal probe reconstructed full attention on32 fixed validation
  windows, comparing late queries64–255 and checking reconstructed logits
  against normal forward. None of the window-start tokens was EOS.
- μP learned2B model: position0 mean mass3.9635% vs0.1763% per key1–15,
  layer2head3 mass19.884% and first-key argmax100% of sampled late queries.
  RoPE150M model:0.1521% vs0.1593%, no comparable first-position preference.
  Standard learned2B model:7.6039% vs0.2480%. Uniform causal reference0.719%.
- Saved probe script, scalar JSON and averaged NPZ maps, and executed notebook11
  with three plots. Visually checked head map. Training histories differ;
  probabilities alone do not establish sink value contribution or RoPE causality.

- Added individual reading guides directly before each attention-sink figure,
  explaining axes, averaging, color scales, causal reference, head selection
  and the first-column versus diagonal pattern. Clarified plot labels and
  regenerated all three saved figures from the probe summaries. No GPU work.

- Expanded notebook11 with an unbiased overview of every head, full-context
  received-attention profiles with uniform-causal reference, and distance-bin
  mass per layer. Used saved averaged attention maps, verified distance bins
  sum to1, and inspected head grids and distance bars. Included per-figure
  guides and explained nonlinear brightness, visibility and averaging.

- Added standalone attention map viewer generated from saved NPZ maps, linked
  near the top of notebook11. Supports model/layer/head selection, cell zoom,
  drag panning, resizable viewport, color maximum, and exact hover readout.
  Verified float32 embedding against source arrays, JS syntax, and selection,
  zoom, fit and readout handlers using a stub DOM. No GPU work. Browser
  appearance was not inspected.

## 2026-11-19 — Replace attention viewer navigation with a local canvas app

- Added loopback HTTP server with static JS/CSS modules and binary endpoints
  for saved probe arrays. App supports pointer-anchored wheel zoom, drag/pinch
  pan, fixed axes, overview navigation, fit, fullscreen, keyboard controls,
  head/layer selection, color scaling and exact hover values. Camera draws
  into a fixed viewport instead of resizing a scrollable bitmap.
- Started http://127.0.0.1:8765 in exec session94815. Checked all static assets
  and API arrays against source NPZs. Three camera regression tests passed for
  zoom anchoring, reaching corners and fit at narrow/wide dimensions.
  JS/Python syntax checks passed. Browser access host was unavailable and
  native Chrome access timed out, so visual browser testing remains unverified.
- Notebook11 and previous HTML launch page now point to the local app. Refresh
  probes loads new saved results. No GPU work or training changes.

## 2026-11-19 — Add SWA-32 RoPE attention-sink experiment

- Added opt-in per-head sink logits in reference Torch/MLX attention, including
  all full and local layers. Zero-initialized logits enter the denominator,
  with no value contribution; 16 new parameters for four layers/four heads.
  μP vector optimizer rules apply. Fused backends reject this option.
- Prepared 150.016M SWA32 RoPE config matching the plain SWA32 training settings.
  Five Torch attention tests passed including analytical sink attenuation and
  gradients. Initial strict GPU parity differed by ~0.0026 with TF32 enabled;
  rerunning strict FP32 (MLX_ENABLE_TF32=0) passed cross-backend parity, three
  compiled mixed-window μP updates, learned sink changes, and checkpoint reload.
  No full training launched.

## 2026-11-19 — Prepare WSD sink-model comparison

- Enabled explicit decay start after warmup to implement WSD using the cosine
  schedule. New SWA32/RoPE/sink150M config warms250,holds peak to5860,
  decays to10%at7325. Same LR endpoints,budget and other training settings.
- Focused schedule test covers warmup,stable hold,mid-decay,floor and invalid
  start-before-warmup. Pure Python checks verified exact configured boundaries.
  No substantial training launched.

## 2026-11-19 — Probe GPT-2 Small block dimensions locally

- Prepared12layers,width768,12heads,FFN3072,8kvocab. Retains our μP/RoPE/
  SWA32(3local:1full repeated)/sink/WSD setup and context256. Parameters
  97,344,144 total,85,056,144 outside token embeddings/readout.
- Config uses microbatch4×accumulation20,150.016Mtargets,borrowed smaller-model
  baseLR2^-7. Two real-cache compiled optimizer updates completed on Metal.
  Loss8.98720→8.98692; firstupdate5.713s,second2.339s(~8755tok/s).
  PeakMLXmemory3.559GiB,active1.451GiB. Another WSD trainer was concurrently
  active; these are short feasibility measurements. Full training not launched.
  Saved repeatable probe script and JSON report; model config validated.

## 2026-11-19 — First trainable MoE and tutorial

- Researched Switch Transformers (arxiv:2101.03961), Mixtral (2401.04088),
  and DeepSeek-V3 (2412.19437). Implemented explicit MLX token-choice routing,
  selected-expert gather_mm, bias-free GELU experts, normalized top-k gates,
  and Switch-style balancing loss. Top-1 retains its full-softmax gate so
  task gradients reach the router. No capacity limit or token dropping.
- Integrated optional MoE FFNs into GPT and the compiled trainer. Training
  includes auxiliary loss; validation/probe CE remains separate. Statistics
  record expert assignments, router probabilities/entropy and balancing loss.
  Dense defaults remain compatible. Initial MoE supports standard parameterization;
  μP router/expert scaling is not validated and is explicitly rejected.
- Added width64/two-layer/four-expert/top2 tiny config (677,504 parameters,
  1,000 updates, 256k targets) and notebook12 with routing walkthrough,
  equations, explicit expert reference, parameter counts, sources and plots.
- Verification: 29 MoE/checkpoint/statistics/pretraining tests passed, including
  selected outputs/gradients versus dense reference, unselected-expert gradients,
  compiled updates, generation and checkpoint reload. Production entry point
  completed three real-cache updates with routing JSON and a saved checkpoint.
  Executed all nine notebook code cells: repeated-passage probe CE fell
  8.9706 to 0.04354 in 250 updates; reload preserved identical logits.
  Visually checked four embedded figures. Full 1,000-update run left to user;
  next inspect expert usage and compare with a matched dense baseline.

## 2026-11-19 — Preserve stable GPT-2-dimensions continuation checkpoint

- Confirmed active 150M WSD run holds base LR 0.0078125 through step5860,
  then cosine-decays to 0.00078125 at7325. Retention keep1 would remove
  earlier checkpoints; changing the config would not affect the active trainer.
- Copied complete step3500 (71.68M targets, still peak LR) into the run's
  preserved/step-000003500 directory, outside checkpoint pruning. Verified
  manifest model/optimizer/tokenizer paths and copied tensor file sizes.
  Model, optimizer moments and batch RNG are retained for later continuation.
  Active process and schedule unchanged. A nearer-to-decay checkpoint may
  additionally be preserved while the run is still in its stable phase.

## 2026-11-19 — Optional decay and protected stable checkpoints

- Added training.lr_decay=false: scheduled warmup still runs once, then LR
  stays at peak regardless of the endpoint. Default true preserves existing
  schedules; explicit --anneal-steps overrides false for anneal branches.
- CheckpointWriter forces a save at the last peak-LR step before decay,
  publishes stable-checkpoint.json, and exempts that directory from pruning.
  Without decay the stable pointer follows regular saves after warmup.
  Retention can use one additional checkpoint beyond keep. Updated module README.
- Prepared sequential_gpt_mlx_mup_gpt2_dims_stable_150m.toml for continuation
  from the active GPT-2-dimensions run at unchanged peak LR and total150M budget.
  Checked config compatibility against latest checkpoint3625, still before decay.
  Resume creates a separate output run and preserves optimizer/data position.
- Verification:21 checkpoint/pretraining tests passed, including forced
  between-interval stable save, protected retention, restoring stable weights,
  disabled-decay continuation, anneal override, and interrupted versus continuous
  model/optimizer equivalence with accumulation and no warmup restart.
  No full training stopped or resumed by the agent; provided user command.

## 2026-11-19 — Unpack MoE primitives in the tutorial

- Expanded notebook12 with an ordinary two-matrix GELU FFN, explicit expert
  weight banks, and a hand-set router scoring three hidden vectors. Explained
  ln2/residual-stream inputs, learned dot-product scores, top-k selection,
  selected softmax gates, token dispatch, weighted combination and residual use.
- Added a literal per-token/per-expert forward pass, router-score and router-weight
  task gradients, the fixed-selection gate derivative, and how discrete choices
  change across updates. Distinguished conditional expert execution from sparse
  parameter matrices and from the elementwise GELU activation function.
- Unpacked both production gather_mm calls with token indices, intermediate
  slot indices, a full shape table and equality assertion against SparseMoE.
- Executed all14 code cells successfully on Metal: primitive assertions,
  gate normalization, zero unselected-score task gradients, gathered output
  equivalence, tiny memorization CE8.9706→0.04354 and identical checkpoint reload.
  Implementation and full training configs unchanged.

## 2026-11-19 — Prefer executable notebook examples

- Removed fenced pseudocode from the MoE tutorial. The FFN and router
  explanations now lead directly into their existing executable MLX cells;
  rewrote the gradient-flow text diagram as prose. Preserved all verified
  cell outputs. Checked that no text-code fences remain. User prefers actual
  code cells over Markdown pseudocode in Jupyter tutorials.

## 2026-11-19 — Prepare GPT-2 continuation to 300M tokens

- Added stable300M config targeting14649 total updates/300,011,520 targets,
  same peak LR, accumulation and cache, no end decay. Latest stable150M run
  completed step7325 with decay disabled; command resumes that checkpoint into
  a separate stable300M output. Parsed config and checked target arithmetic.
  Training left for user to launch.

## 2026-11-20 — Trainable MLA and tutorial

- Read DeepSeek-V2 section2.1/AppendixC (https://arxiv.org/html/2405.04434v5),
  V3 section2.1.1 (https://arxiv.org/html/2412.19437v2), and official V3
  inference/model.py. Implemented MLX joint KV latent compression, low-rank
  queries, latent RMSNorms, decoupled shared-key RoPE and per-head values.
- Added attention_architecture=mla and explicit latent/head dimensions.
  Initial support is full/reference attention with standard parameterization;
  unsupported μP, windows, sinks and Torch paths reject explicitly. Existing MHA
  defaults and old checkpoint config normalization remain compatible.
- Training expands K/V; attention.decode uses absorbed content queries and
  latent value mixtures, caching only normalized KV latents and rotated keys.
  Cache is caller-owned. GPT.generate still recomputes context; no fused MLA
  kernel, distributed inference or YaRN scaling implemented.
- Added tiny604,512-parameter corpus config, model README command and notebook13.
  All11 notebook cells executed;3 plots visually checked. Explicit projections,
  RoPE pairs, attention weights, absorbed algebra and chunked cache agree.
  Notebook memorization CE8.9670→0.06507 in250updates; weight reload identical.
- Verification:29 MLA/MoE/checkpoint/pretraining tests passed. Independent Torch
  output, parameter-gradient and input-gradient reference; absorbed gradient
  equivalence; token/chunk caches; causality; compiled training with dense/MoE
  FFNs; invalid configs; generation and save/load. Production real-cache smoke
  trained3updates, restored model/optimizer at3 and continued to4 with statistics.
  Full corpus training left for user; no substantial experiment launched.
- Also prepared requested MoE150M config: user said150m steps, interpreted
  explicitly as150M tokens matching GPT experiments. Width64/two-layer/top2-of4,
  context256, microbatch16×accum5,7325updates/150.016Mtargets,250warmup and stable
  LR1e-3. Provided launch command during MLA work; full run not launched by agent.

## 2026-11-20 — Diverse prompts and decoding comparisons during training

- Training sampling defaults now cover five short Russian narrative/news/
  cooking/science/dialogue prompts and temperatures[0,.3,.5,.8]. Zero selects
  true argmax decoding. Every samples.txt continuation labels its decoding
  mode, temperature, seed and prompt. Legacy single-temperature configs work.
- Updated current GPT-2 stable150M/300M, MoE tiny/150M and MLA tiny configs;
  existing running processes retain their loaded settings until restart/resume.
  Updated module README and standalone generation CLI, including zero-temp support.
- Verification:30 pretraining/checkpoint/MoE/MLA tests passed. Greedy output
  matches explicit repeated argmax and is seed-independent; sampling and greedy
  preserve training RNG. Cadence, all four modes, flush-on-error, train-mode
  restoration, invalid settings and legacy temperature behavior checked.
  No training launched or interrupted.

## 2026-11-20 — Prepare full-corpus MoE continuation with end decay

- Verified MoE width64/top2-of4 run completed7325updates/150.016Mtargets at
  stableLR1e-3. Prepared width64_2b continuation config:100000totalupdates/
  2.048Btargets,hold peak until80000,cosine decay to1e-4 at100000.
  Retains model,data,optimizer-compatible settings and expanded sampling prompts.
  Config parsed and checked against source checkpoint. New output run; protected
  stable checkpoint will be saved at80000. Full training left for user to launch.

## 2026-11-20 — Einsum tutorial and smaller interactive notebook steps

- Added notebook14:56 small NumPy cells with saved native execute_result
  outputs. Builds index notation from reductions/products/transpose through
  matrix multiplication, diagonals, batching, ellipsis, attention and both
  MLA contractions. Includes per-entry and per-head equivalents, shape mistakes,
  and expanded-versus-latent equality checks. Links official NumPy/MLX references.
- Split notebook13's projection, normalization, head expansion, RoPE, scores
  and absorbed contractions into bite-size logical cells with immediate native
  values/shapes. Kept established loops/functions larger. Added an einsum link.
- Saved user's style preference in AGENTS:build abstractions incrementally,
  native expression results adjacent to operations, inline flow comments,
  prints mainly for loops/progress. Updated notebook index.
- Verification:all56 einsum cells executed on CPU; comparisons passed. Reran
  MLA derivation and setup cells on Metal,34code cells in revised notebook;
  retained previously verified output for unchanged250-update training cell.
  No training rerun and no production implementation changes.

## 2026-11-20 — Prepare 150M-token MLA experiment

- Added sequential_gpt_mlx_mla_width64_150m.toml:unchanged width64/two-layer
  MLA,dense FFNs,context256,microbatch16×accum5,7325updates/150.016Mtargets.
  Training/statistics/generation settings match the initial150M MoE run:
  warmup250,stableLR1e-3,decay disabled,expanded prompts and decoding modes.
- Parsed config and verified token arithmetic and matching comparison settings.
  Updated model README's MLA launch command to point at this experiment;
  retained the tiny smoke config. Full run left for user to launch.

## 2026-11-20 — Tokens per parameter and MLA continuation to 512M

- Progress displays tok/param in both backends, dividing all processed training
  targets by total parameter count (including embeddings and all MoE experts).
  MLX checkpoints now store tokens_processed_total and carry it forward across
  resumes, cache switches and effective-batch changes. Legacy fixed-batch
  checkpoints infer total tokens from saved step/batch/context. Throughput
  remains scoped to the current invocation; no CSV schema change.
- Verified29 progress/checkpoint/pretraining tests, including display values,
  legacy fallback, changed-accumulation token totals across repeated resumes,
  unchanged model/optimizer resume equivalence and terminal redraws.
- Prepared sequential_gpt_mlx_mla_width64_512m.toml, continuing completed
  MLA150M checkpoint7325 to25000totalupdates/exact512Mtargets. Retains stable
  LR1e-3 and all other settings. Parsed config, checked source compatibility
  and token arithmetic. Provided launch command; no training launched.

## 2026-11-20 — Save accumulated architecture and training work

- Prepared all accumulated changes for commit/push:authorized legacy-experiment
  retirement and findings, RoPE/SWA/sinks, fresh-data/anneal/staircase controls,
  attention viewer/model explorer, MoE/MLA implementations and tutorials,
  einsum notebook, greedy/multi-temperature samples, protected stable checkpoints,
  cumulative tok/param progress and experiment/continuation configs.
- Final verification:Python discovery ran77tests successfully,with1skip for
  the optional local windowed MLX build; all3viewer camera tests passed.
  Parsed27changed/newPython files,22TOMLconfigs and5notebooks. Diff whitespace
  check reports only the previously preserved user-authored MoE note's spaces.
- Training artifacts/caches/checkpoints and retired local archives remain
  ignored. Full training and sweeps remain user-run. Next:launch the prepared
  MLA512M continuation and inspect the MoE/MLA learning curves and routing stats.

## 2026-11-20 — Prepare larger MLA on the 2B cache

- Added sequential_gpt_mlx_mla_width128_2b.toml:two layers,width128,four heads,
  doubled query/KV ranks and per-head content/RoPE/value dimensions. Parameter
  count from matrix/norm dimensions is1,391,296. Fresh training required because
  dimensions differ from width64 checkpoints.
- Uses context256,microbatch16×accum5,100000updates/2.048Btargets,warmup250,
  peakLR1e-3 held until80000 then cosine decay to1e-4. Retains diverse decoding
  samples,statistics and protected stable checkpoint behavior.
- Validated model/generation/schedule configs, endpoint LRs and token arithmetic.
  Full training left for user; no GPU training or hyperparameter sweep launched.

## 2026-11-20 — Prepare next MLA size: width256

- Added sequential_gpt_mlx_mla_width256_2b.toml with width256,two layers,
  four heads,query rank128,KV rank64,content/value dim64 and RoPE dim32.
  Calculated3,511,680 total parameters. Model config validated against tokenizer.
- Other sections exactly match width128:2.048Btargets,100000updates,250warmup,
  peakLR1e-3,final20%cosine decay to1e-4. Fresh run; no checkpoint resizing.
  Full training left for user; no GPU execution or LR sweep performed.

## 2026-11-21 — GPT-2-scale MoE + MLA with flash-style SWA training

- Added expanded-Q/K/V fused training to MLA using MLX SDPA, with equal
  combined-QK/value dimensions64or128. Added per-layer sliding windows to
  reference training and latent-cache decoding; mixed full/local patterns work.
  Windowed fused training uses the patched local MLX API. Compressed decoding
  still uses reference contractions and retains the prefix cache. MLA sinks
  and μP remain unsupported; no architecture transfer claim is made.
- Prepared sequential_gpt_mlx_moe_mla_gpt2_dims_2b.toml:12layers,width768,
  12heads,context256,top2-of4 GELU experts with hidden1024,query rank256,
  KV rank128,content32/RoPE32/value64. Total96,761,856parameters,approximately
  59,013,120active-path parameters with shared embeddings included. Same total
  size as our97.34M GPT-2-dimensions reference. Uses3local(SWA32):1full repeated,
  standard parameterization,tied embeddings,MLX fused-window backend.
- Fresh2.048Btoken run:100000updates,microbatch4×accum20,warmup1000,peak3e-4,
  hold through80000 then cosine to3e-5. Eval/statistics/checkpoints every500,
  gradient-noise probes every2500,and20decoding samples every1000updates.
- Initial full-size two-update probe exposed unsorted gather_mm backward's
  per-slot matrix intermediates:44.67GiB peak,49.89s second update(~410tok/s).
  Changed MoE dispatch to sort expert slots,gather aligned input rows,call
  sorted_indices=True,and undo the permutation before gate mixing. This enables
  MLX segmented weight gradients while preserving selected-expert computation,
  all assignments,parameter names and checkpoint compatibility.
- Repeat real-cache probe at exact configured batch/accumulation:96,761,856
  parameters,2.557s first update,1.793s second(~11,421tok/s),3.470GiB peak.
  Finite losses/gradient norms; objective9.15758→9.15531. This excludes periodic
  eval/generation/statistics and establishes feasibility only. Report under
  artifacts/benchmarks/moe-mla-gpt2-dims-feasibility.json. Added config/output
  arguments to the existing two-update probe so the measurement is repeatable.
- Verification:all80tests passed in the patched MLX environment. Includes
  fused64/128 output/gradient parity,window masks/chunked latent caches,
  compiled mixed-window MLA+MoE updates,generation,checkpoint reload and dense
  expert-reference parity. Executed all21MoE tutorial cells after updating the
  dispatch walkthrough; memorization CE0.04354 and saved reload match.
  Updated model/probe instructions and MLA tutorial scope. No full training
  launched; user launch command uses MLX_ENABLE_TF32=0 to match verification.

## 2026-11-25 — Commit and push MLA/MoE scaling work

- Reviewed pending fused MLA/SWA support, expert-sorted MoE dispatch,
  width128/256 and GPT-2-scale experiment configs, probe CLI and tutorial updates.
- Validation recorded above:80tests passed in patched MLX;21MoE notebook cells
  executed;full-size two-update feasibility probe completed at3.47GiB peak.
  Rechecked changed Python/notebook syntax,TOML parsing and diff whitespace.
- Training artifacts remain ignored. No additional training or sweeps launched
  for this commit. Next work is analysis of the user-run architecture experiments.

## 2026-11-26 — Investigate prior local Flint serving workaround

- Located November 9 Claude session outside this workspace and Homebrew
  vllm-metal0.33.0 installation (mlx-lm0.32.3.dev12+g4cfc64784).
- Recorded workaround changed checkpoint files, not serving source: removed
  language_model. prefixes from1798 tensor names and per-layer quantization
  keys, then separately removed47all-zero expert_bias tensors. Fixed copy is
  ~/models/flint-oQ2e-fixed; prefix conversion script is
  ~/scripts/strip_flint_prefix.py and does not include the separate bias removal.
- Verified original/fixed index differences, both quantization dictionaries,
  and zero bytes for all47original bias tensors using safetensors headers and
  small tensor reads. No model execution or package changes performed.
- Upstream mlx-lm Flint source inspected via GitHub still lacks these name
  adaptations. Likely contribution belongs in mlx-lm checkpoint/config loading;
  prospective fix needs regression coverage and explicit nonzero-bias handling.
  No contribution prepared or submitted; current-main end-to-end load untested.

## 2026-11-26 — Diagnose mlx-lm Flint baseline test failure

- Inspected clean sibling mlx-lm checkout6fe0ce48c90c with MLX0.32.5.
  Reproduced test_flint left-padding decode parity failure; other two Flint
  tests passed. No checkpoint loading occurs in the failing test.
- Tiny seeded diagnostic: prefill matched exactly; decode maximum difference
  was0.001523 with default GPU precision. Cache/window variants retained it.
  MLX_ENABLE_TF32=0 reduced decode difference to4.92e-7; all3Flint tests passed
  with the same environment setting. No sibling repository files changed.
- Next: use TF32-disabled baseline for checkpoint compatibility regression
  tests; actual checkpoint loading and implementation remain unrun.

## 2026-11-26 — Prepare mlx-lm Flint checkpoint compatibility fix

- Applied local changes in sibling ~/Desktop/learning/mlx-lm: normalize
  language_model. weight prefixes in Flint checkpoint.sanitize; discard only
  zero-valued MoE expert_bias tensors and reject nonzero biases explicitly.
  Existing infer_quant_config handles mixed quantization after weight renaming,
  so no generic loader/config changes were needed.
- Added synthetic strict-load regression with prefixed names and quantization
  maps, mixed2/4/8-bit weights, zero routing biases, exact parameter equality,
  and output parity; separate test covers zero/nonzero biases with both layouts.
- Verified new regressions fail before applying production fix. Afterwards all
  5Flint tests and all514unit tests passed with MLX_ENABLE_TF32=0 (133.788s).
  Black,isort,ruff hooks passed on both changed files; git diff --check passed.
- Offline smoke: original cached flint-oQ2e checkpoint loaded unchanged and
  generated16tokens successfully (13.946GB peak). Log /private/tmp/flint-patched-smoke.log;
  full test log /private/tmp/mlx-lm-flint-suite.log. No vLLM integration test run.
- Two local files changed in mlx-lm; no commit,push,or PR created. User reviews
  diff and writes submission text per mlx-lm policy; integration optional next.

## 2026-11-26 — Simplify mlx-lm Flint regression tests

- At user request removed the synthetic mixed-quantization file-loading test.
  Extended existing test_flint_sanitize to cover bare/prefixed weights plus
  a zero routing bias through strict loading and existing output comparison.
  Kept one separate nonzero-bias rejection test. Production fix unchanged.
- All4Flint tests passed with TF32 disabled; formatting/lint and whitespace
  checks passed. Previous full-suite and real-checkpoint smoke results remain
  applicable to the unchanged production fix; full suite not rerun for test
  simplification. Tests preserve known layout support, not future upstream
  naming changes. No commit or PR submitted.

## 2026-12-01 — Fixed-loop transformer implementation and tutorial

- Researched Universal Transformers (https://arxiv.org/abs/1807.03819), Ouro
  (https://arxiv.org/abs/2510.25741), Huginn/recurrent depth
  (https://arxiv.org/abs/2502.05171), and November2026revision of Closing the Loop
  (https://arxiv.org/abs/2610.00673). Implemented the fixed-count shared-stack
  baseline, keeping its differences from learned halting, exit losses, input
  injection, variable-depth training and truncated backpropagation explicit.
- Added model.loop_repeats(default1), execution-order/effective-depth helpers,
  and MLX repeated block calls with full gradient flow. Parameters are stored
  once; embeddings enter once; final normalization/readout/loss follow the last
  visit. Residual initialization uses executed depth as the existing heuristic.
  μP recurrence is rejected pending validation; Torch rejects loop_repeats>1.
- Existing MLA/MoE/reference/fused/SWA options compose with recurrence. Activation
  and routing statistics label loop visits separately; MoE auxiliary loss averages
  over executed visits. Weight and token/parameter counts stay unique. Metadata
  records effective_depth. Default one-pass paths and legacy checkpoints retain
  their prior behavior. Forward/generation and CLI support inference loop overrides.
- Added612,096-parameter width64/two-block/three-pass configs:150.016Mtargets
  atcontext256 as the main experiment,plus a1,000-update/context64 smoke config.
  Both use the existing8ktokenizer/cache. Full corpus runs left for user.
- Created notebook15 with29small executable cells/native outputs:linear shared
  gradients, explicit transformer unroll, parameter/depth comparison, per-visit
  hooks,250-update memorization, inference-budget comparison and saved reload.
  All cells executed;3plots visually checked. Fixed-passage CE9.0090→0.03953.
  Inference loop losses were1:2.2545,2:0.1292,3:0.03953,4:0.1286,6:3.3988;
  this is a toy trained at3passes and does not demonstrate reasoning or monotonic
  test-time gains. Source links and implementation differences are in notebook.
- Verification:all86tests passed in the patched MLX environment. New checks
  compare logits and summed shared gradients with an independent untied unroll,
  parameter counts,causality,per-visit observers,compiled MLA+MoE+flash/SWA,
  generation,strict loop-config resume compatibility,and exact interrupted versus
  uninterrupted model/optimizer states. Config arithmetic and syntax checked.
  No full training launched;updated model README and notebook index.

## 2026-12-03 — Open-model speculative decoding and dialog notebook

- Researched AI2's Nov 30 Olmicro release (275M–2.7B base, hybrid recurrent
  Gated DeltaNet/full attention). Chose full-attention Qwen3 4B Instruct 2507
  4-bit target + Qwen3 0.6B 4-bit draft for this initial chat/rollback experiment.
  Olmicro requires recurrent-state rollback beyond this decoder's trimmable KV
  interface. Sources and implementation scope are linked in notebook 16.
- Added `src/llm_training/inference/`: explicit greedy block proposal/verification,
  accepted-prefix KV rewind, correction/bonus handling, EOS and budget stopping,
  per-round context/proposed/accepted/compared/emitted/timing statistics. Acceptance
  denominator includes rejected and unused proposal tails. Target-only baseline
  shares the same request/timing interface; no stochastic sampling implementation.
- Dialog runner validates tokenizers, checks context budgets, saves full transcript,
  exact prompt/output tokens, per-round statistics and model/version metadata.
  Teacher-token JSONL export supports a later draft-distillation experiment;
  previous 8k-tokenizer checkpoints cannot directly produce this target's IDs.
  No draft training implemented or performed in this session.
- Notebook 16 has bite-size mechanism cells, editable dialog and optional live
  input loop, proposal-weighted acceptance/context and per-turn plots, accepted
  prefix histogram, optional warmed/alternating matched-prompt K=2/4/8 timing
  comparison and fixed-question/growing-background probe. Reports exact output
  equality and prefill/decode/total latency separately; each request uses fresh
  caches. Plot descriptions identify the specific denominators and comparisons.
- Created isolated `.venv-inference`, installed stable MLX-LM 0.32.2, MLX 0.32.5,
  Transformers 5.25.1, matplotlib and ipykernel; registered the environment-local
  `llm-inference` kernel. Training environments untouched; added inference extra,
  short module README, root/notebook links, and ignored the new environment.
- Verification: eight tests passed on Metal in the inference environment, including
  prefix-dependent synthetic rejection/rewind, all-accepted/always-rejected/partial
  rounds, EOS, tiny random Qwen vs uncached greedy oracle, dialog export/replay,
  tokenizer mismatch/context guard, plotting, and matched-prompt comparisons.
  Syntax/notebook-cell compilation and whitespace checks passed. Executed all 26
  notebook code cells with a tiny random Qwen fixture and the real target tokenizer;
  optional extended benchmarks remained off. Fixture outputs stay in /private/tmp,
  notebook remains unexecuted for the user. Visually inspected the fixture plots.
- Downloaded only tokenizer/config/chat-template files to ignored artifacts;
  selected pair has identical 151,669-entry tokenizers and working chat formatting.
  No open-model weights, substantial generation, or performance sweeps downloaded
  or run. Next user action: open notebook 16 with `.venv-inference` and run the
  model-loading and dialog cells; enable optional benchmarks when desired.

## 2026-12-03 — Standalone target versus draft throughput

- Added `compare_model_speeds` and notebook 16 section **Is the draft cheap enough?**
  to time each loaded model independently on the same recorded prompt. Both generate
  exactly 128 tokens by default, with EOS stopping disabled, fresh caches, warmups,
  and alternating order over three repeats. Each follows its own greedy continuation.
- Reports tok/s, ms/token, prefill/decode/first-token latency, and paired decode speed
  ratio; added median/individual-repeat plots and `model-speeds.json` export. Kept
  standalone token cost distinct from target block verification cost in the explanation.
- Verification: nine offline tests passed, including equal output workloads, alternating
  model order, timing arithmetic, input/context validation and the new plot. Notebook
  cells compile and whitespace checks pass. Real-model comparison left for the user
  in the notebook; no pretrained-weight downloads or real-model measurements run.

## 2026-12-03 — Multilingual corpus and small Qwen-tokenizer MLA draft

- Added `experiments/speculative/prepare_multilingual.sh` and a training config for
  a fresh two-layer width-128 MLA draft, context 512, fused full attention, tied
  embedding/readout. Target tokenizer IDs are copied from the inference target's
  repository; its padded 151,936 output rows are preserved (151,669 named tokens).
  Actual parameter count: 19,868,352. No prior 8k checkpoint is resumed.
- Added multilingual disk-cache preparation through the existing prepare CLI:
  exact token quotas and interleaved documents, batched Rust tokenization, bounded
  streaming, progress every five seconds, per-source counts and resolved dataset
  revisions in the completed manifest. Mix: English40/Russian20/Chinese15/
  Spanish10/French5/German5/Arabic5 percent. English uses FineWeb-Edu sample-10BT
  with a deterministic reserved document prefix; other languages use FineWeb2
  official train/test splits. Sources linked in the short experiment README.
- Cache holds 2,048,000,001 train tokens and 2,048,000 validation tokens (~8.2GB
  token files). Training consumes 2.048B targets in 100,000 updates with effective
  batch 20,480 targets; microbatch2×context512, accumulation20. Warmup/stable/end
  cosine decay follows the recent small MLA recipe; stable checkpoints retained.
- Added imported tokenizer provenance/byte-integrity checks and padded-vocabulary
  support in MLX train/load. Save the original tokenizer bytes in the run rather
  than reserializing: SHA-based resume/cache checks otherwise reject imported JSON
  solely because serialization formatting changes. Added a compact-JSON tokenizer
  padded-vocabulary train/save/load/resume regression covering this case.
- Verification: six multilingual/tokenizer tests, two existing cache tests, eight
  checkpoint tests and sixteen existing MLX training/generation tests passed.
  Exact quotas, English holdout separation, exhaustion/incomplete-cache rejection,
  reuse identity, EOS, stream cleanup and tokenizer provenance tested offline.
  Production-shaped full-vocabulary compiled forward/backward/optimizer microbatch
  passed on Metal: finite loss, 1.338 GiB peak allocation. Preparation and training
  environments both use tokenizers0.22.2. Shell syntax, TOML budget arithmetic,
  Python compilation and whitespace checks passed.
- Full corpus streaming/download and 2B-target training are left for the user;
  neither started. This is multilingual base pretraining. Target-trajectory
  distillation and cached inference integration are subsequent work; acceptance
  and speed for the new model are not yet measured.

## 2026-12-03 — Fix multilingual preparation memory kill

- Investigated the user's `zsh: killed` report. macOS kernel log at17:38:01 reports
  `killing largest compressed process Python [80184] 63733 MB` after `no paging
  space action`. This confirms memory-pressure SIGKILL rather than a keyboard
  interrupt; leaked semaphore warning is abrupt-exit cleanup. Old train.bin stopped
  at1,524,465,672bytes. Disk had649GiB free when checked.
- Original builder kept seven remote streaming/Parquet iterators live. Parquet
  defaults retain full row-group batches and prebuffer column reads; combined
  reader, shuffle and encoded-document buffers were not suitably constrained.
  Reworked preparation to tokenize one language at a time into local token and
  document-length shards, then copy whole documents into the weighted mixed cache
  using256KiB copy chunks. Final token quotas, split separation and document order
  within each source are preserved.
- Added text-only Parquet projection,64-row batches, disabled prebuffering and
  buffered reads; reduced shuffle buffer1000→64 and tokenizer batch64→8, capped
  tokenizer Rayon threads at4 in the wrapper. Explicitly close readers and release
  unused Arrow buffers between languages. Progress prints process peak RSS.
- Added atomic build state with frozen source revisions and completed-language
  metadata. Reruns reuse completed languages/splits and restart unfinished source
  or mixing work. Language staging is removed only after final manifest publication.
  Staging temporarily adds~8.2GB disk use; instructions updated accordingly.
- Preserved the original unrecognized partial cache by reversible rename to
  `artifacts/data/fineweb-multilingual-qwen3-2b-tokens-interrupted-01`; no data deleted.
  The unchanged wrapper command now has its intended destination available.
- Verification:7 multilingual tests (including one-active-reader invariant and
  interruption/restart),7 tokenizer tests (including actual local Parquet scanning
  with the low-memory settings), and2 existing cache tests passed. Real streaming
  smoke with English/Russian:8,192train+64val tokens peaked at0.533GiB; then a
  131,072train+64val-token check using configured shuffle/tokenizer/Parquet buffer
  sizes peaked at1.908GiB. Temporary smoke corpora removed by TemporaryDirectory.
  Python compilation, shell syntax and whitespace checks passed. Full2B build not
  restarted; user can rerun `./experiments/speculative/prepare_multilingual.sh`.

## 2026-12-03 — Confirm completed corpus and clean successful CLI exit

- User reported the semaphore warning again, this time after `Cache ready` with
  peakRSS3.25GiB and no `killed` message. Verified the actual completed cache via
  `open_cache`: identity matches current config/tokenizer, both binary sizes match
  the manifest,2,048,000,001train tokens and2,048,000val tokens, expected language
  counts. No rebuild or training was started.
- Remaining warning came from the deliberate `os._exit(0)` Arrow-shutdown workaround
  skipping multiprocessing atexit semaphore cleanup. Explicitly run CPython
  multiprocessing's `_exit_function` before flushing and the final low-level exit;
  retain the workaround avoiding Arrow's problematic interpreter destructors.
- Verification: reran the normal preparation wrapper against the completed cache;
  it reused the cache, printed `Cache ready`, exited0, and produced no semaphore
  warning. No corpus tokens rewritten. User can proceed directly to training.

## 2026-12-04 — Durable experiment registry and dense multilingual baseline

- Added standard-library SQLite registry (`experiments/registry.sqlite3`, ignored)
  and portable Git-trackable snapshot (`experiments/registry.json`) outside disposable
  artifacts. Backfilled37 retained run invocations and103 measured100M-token loss
  milestones from available metadata/CSV/checkpoint manifests; no model arrays loaded.
  Nested checkpoint copies are not duplicate runs. Deleted archive metrics are not
  reconstructed or invented. Existing artifacts/checkpoints were not modified.
- Queryable run summaries retain architecture/dimensions/parameter count, complete
  training/data config JSON, tokenizer/validation identity, resume source and historical
  token-count provenance, final/best loss, invocation wall throughput, median throughput
  between logged evaluations, status and artifact/checkpoint availability. Milestones
  use first measured eval at/after each boundary, storing actual tokens and offset;
  resumed invocations do not fabricate measurements before their observed range.
- Resume counts prefer explicit historical totals, then checkpoint totals/parent
  history, with legacy fixed-batch estimates labeled. Historical batch-size-change
  branches now retain parent token budgets rather than multiplying all past steps
  by the new batch. Validation fingerprint uses token-byte hash where available;
  preserve it if corpus files are later deleted. Unknown legacy values stay null.
- Both training loggers share automatic summary updates at eval and finalization for
  project artifacts, plus explicit `LLM_EXPERIMENT_DB` override/off. DB failures warn
  without aborting training. UUIDs in new run metadata survive moves; old IDs derive
  from stable run metadata. New MLX metadata includes device properties and historical
  targets before resume. Added sync/list/read-only-query/export/restore CLI; missing
  DB automatically restores its adjacent JSON snapshot. Short instructions linked
  from root README and speculative workflow.
- Added dense GPT-style multilingual2B config: same Qwen vocabulary/context512,
  width128/two blocks/tied weights, full fused MHA with two64-channel heads, standard
 4x GELU FFN and RoPE. Microbatch8/accumulation5 (vs MLA2/20); same20,480 targets
  per update,100k updates, LR/token schedule, data/cache/validation. New output name
  `gpt-mlx-dense-draft-qwen-multilingual-2b-*`. No corpus rebuild or full run started.
- Verified old140k+ throughput exists and new MLA draft's last logged invocation
  rate is35,745tok/s at30.72M targets. Vocabulary/output rows grew8,000→151,936;
  this raises output projection/CE cost substantially, without establishing how much
  of slowdown is due to attention/architecture. Registry rates include eval/sampling/
  checkpoint overhead; they are not isolated training kernels or inference speed.
- Verification:7 registry tests and16 existing MLX training/logging/generation tests
  passed. Tested idempotent backfill/moves, artifact deletion, validation identity
  preservation, explicit and reconstructed resume counts, milestone offsets, automatic
  logger updates, JSON restore, and nonfatal DB errors. Dense full configured update
  (five accumulation microbatches) on random IDs passed fused compiled forward/backward/
  optimizer update:19,844,608params, finite loss,5.351GiB peak allocation. First cold
  update~0.63s is a smoke result, not a steady-state throughput claim. GPU and CPU
  device metadata serialization verified. Python/TOML/snapshot and whitespace checks
  passed. User command and query examples are ready; full2B training left to user.

## 2026-12-04 — Test the trained dense model as a cached speculative draft

- Selected dense multilingual run checkpoint step34,000 /696,320,000 targets,
  19,844,608params, valCE5.54517. Added inference-only CachedGPT adapter over the
  existing training weights: per-layer trimmable KVCache, offset-aware full MHA,
  RoPE/learned positions, unchanged LayerNorm/GELU/tied or μP readout. Training
  forward/model files unchanged. Reject unsupported MLA/MoE/SWA/loop/sink configs.
- `load_pair` now accepts a local run/checkpoint manifest as draft, validates token
  mapping/encoding/decoding and padded output rows, retains immutable selected weights
  path/checkpoint step/token provenance, and enforces the pair's minimum context.
  Raw local tokenizer inherits target chat formatting and stop IDs. Fixed a false
  tokenizer incompatibility: Transformers changes ByteLevel trim_offsets and serializes
  unused ByteLevel decoder options differently. Normalize only offset-only metadata
  and unused decoder options; still reject token mapping, prefix/regex, normalization
  or actual decoding mechanism differences. English/Russian/Chinese/chat/numeric
  examples produced identical target/local token IDs.
- Notebook16 defaults to the trained dense run,128 response tokens,K2,64-token plot
  bins, separate local-dense-draft output folder, context-aware probe sizes. Added a
  native-results cell reading the saved32-token pilot, showing its recorded step,
  standalone speeds, acceptance, output equality and speculative speedup. Local limit
  is512 prompt+generated tokens; extended dialogs require a fresh conversation.
  Notebook/module/experiment instructions updated; user should restart inference kernel.
- Ran a small real-model pilot using already-cached4-bit Qwen3 4B target weights,
  no downloads/training: one English KV-cache question,32-token outputs, one measured
  repeat after warmup. Actual loaded draft's cached/chunked logits matched full
  training forward exactly on this prompt (maxabs0). Both K2/K4 speculative outputs
  matched target-only token IDs. Standalone target96.03tok/s(10.414ms/token), draft
 1179.31tok/s(0.848ms/token),~12.28x faster. K2 acceptance2/59=3.3898%, speedup0.8152x;
  K4 acceptance2/116=1.7241%, speedup0.7262x. Thus low agreement outweighed the faster
  draft on this short prompt; these are pilot measurements, not a broad benchmark.
- Saved full pilot to ignored `artifacts/inference/local-dense-draft/smoke-check.json`.
  Extended durable registry with `inference_benchmarks` summaries, exported/restored
  alongside training summaries: distinct standalone inference throughput and speculative
  metrics, checkpoint/token budget/parameter identity, prompt length, repeats and
  output equality. Recorded both measured block sizes; repeated imports idempotent.
  No raw prompt/output IDs in central DB. Refreshed training registry:38runs now include
  the dense run; its100M milestones available from retained training logs.
- Verification:14 offline inference tests passed (5local-adapter+9existing), covering
  chunked prefill, cached per-token logits, rewind/replay, positional offsets, nonzero
  μP readout, checkpoint load/provenance, invalid context/architectures, tokenizer
  compatibility and speculative output vs uncached oracle.8registry tests passed,
  including inference summary idempotency and portable snapshot recovery. All notebook
  cells compile; whitespace checks pass. Full dialog/long-context sweep and additional
  draft training left for the user.

## 2026-12-04 — Commit accumulated experiment work

- Reviewed the accumulated looped-model/tutorial, speculative inference/local draft,
  multilingual corpus/configuration, memory/shutdown fixes, and durable experiment
  registry changes. Portable summary JSON is included; checkpoints, corpus binaries,
  virtual environments, SQLite working files and benchmark artifacts remain ignored.
  Prior session log entries retained.
- Full offline training-environment regression suite passed:114 tests,10 inference-only
  skips. Separate inference environment:14 tests passed. Updated preparation CLI mocks
  for the new tokenizer-validation dependency, and added a real named-semaphore check
  verifying successful native-shutdown workaround cleanup without suppressing failures.
  Changed notebook cells/configs parse; whitespace checks pass.
- No additional training, large downloads or sweeps run for this commit. Full notebook
  dialog/benchmark exploration and target-imitation draft training remain future work.
  User requested a commit; no push requested.

## 2026-12-04 — Research tiny-model recipes and quantized training on Metal

- Researched TinyStories (https://arxiv.org/abs/2305.07759), MobileLLM
  (https://proceedings.mlr.press/v235/liu24ce.html), SmolLM2-135M's model card,
  MiniCPM, textbook-style data, and the newly released Olmicro paper
  (https://allenai.org/papers/olmicro). Distinguish coherent narrow-domain
  generation at millions of parameters from broadly capable small models trained
  on hundreds of billions/trillions of tokens. Suggested a compact-vocabulary,
  deeper dense TinyStories baseline; these are proposed experiments, not local results.
- Inspected latest dense-draft config/metadata: tied vocabulary table has
  151,936 × 128 = 19,447,808 of 19,844,608 parameters (~98%); multilingual
  web training and shared target vocabulary serve a different goal from tiny
  standalone story generation. Recorded hardware is M5 Pro, 48GiB unified memory.
- Checked upstream MLX/MLX-LM source/docs: QLoRA trains adapters over frozen
  packed weights; QQLinear supports differentiable NVFP4/MXFP8 computation while
  retaining higher-precision training weights; BitNet also retains master weights.
  Learned quantization/DWQ improves existing-model quantization. Q-GaLore genuinely
  reduces training state but its published implementation is PyTorch/bitsandbytes,
  not a ready MLX/Metal trainer. Adafactor is available in upstream MLX.
  Sources: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md,
  https://github.com/ml-explore/mlx/blob/main/python/mlx/nn/layers/quantized.py,
  https://arxiv.org/abs/2504.12285, https://github.com/VITA-Group/Q-GaLore.
- No models downloaded, training/benchmarks run, dependencies installed, or training
  code/configs changed. Existing unrelated working-tree edits preserved. Actual
  Metal QQLinear speed/memory and larger-model fit remain unmeasured; recommend
  profiling before claiming training gains. Findings delivered in chat only.

## 2026-12-04 — Add a deeper dense model with the existing Qwen tokenizer

- User wants ordinary pretraining without distillation while retaining tokenizer
  compatibility for potential later speculative decoding. Added
  `configs/pretraining/sequential_gpt_mlx_dense_depth16_qwen_multilingual_2b.toml`:
  16 independent blocks instead of 2; retain width128/two heads, full fused MHA,
  RoPE, standard parameterization and existing tied embedding/readout. Existing
  residual projection initialization already scales with depth; no model-code edit.
- Preserve complete tokenizer/vocabulary, multilingual cache/data, context512,
  microbatch8/accumulation5, 2.048B-target budget and LR schedule. Separate fresh-run
  output prefix `gpt-mlx-dense-depth16-qwen-multilingual-2b-*`. New description
  explains the depth comparison and baseline hyperparameter choices. Analytic
  parameter counts: 19,844,608 baseline vs22,620,416 deeper; embedding table remains
  19,447,808. Greater depth adds serial computation; throughput/quality unmeasured.
- Updated speculative experiment README with exact command/output location and
  same-token loss/sample comparison. Removed the prescribed distillation next step.
- Verification:4 existing experiment-description tests pass; parsed/validated both
  GPT configs and asserted only depth differs in model fields, all data/tokenizer/
  training settings match, outputs differ, and effective batch remains20,480.
  No training, GPU benchmark, corpus rebuild or downloads run. User should launch
  the documented training command and inspect milestone losses/samples and tok/s.

## 2026-12-04 — Explain diffusion language modeling and decoding speed

- Researched masked diffusion training/generation (https://arxiv.org/abs/2406.07524,
  https://arxiv.org/abs/2502.09992) and caching/parallel decoding in Fast-dLLM
  (https://arxiv.org/abs/2505.22618; https://nvlabs.github.io/Fast-dLLM/v2/).
  Explain repeated block denoising, token-dependency/quality tradeoffs and cache
  invalidation; fewer serial iterations do not establish lower wall time. Fast-dLLM
  v2 reports up to2.5x vs AR in its benchmarks, not a local Metal measurement.
- No implementation, training or benchmarks requested/run. Existing tokenizer can
  remain, but diffusion needs a masking convention, attention/objective changes and
  its own sampler; the current causal checkpoint cannot use it unchanged.

## 2026-12-04 — Require experiment descriptions in training configs

- Added project guidance requiring a nonempty top-level training `description`
  covering intent/question, overall architecture and main hyperparameter rationale,
  including reused baselines. Descriptions must change with the experiment.
- Added intent/architecture/hyperparameter-choice descriptions to33 existing current
  training configs. The concurrently added depth16 config already contains a description;
  all34 current training TOMLs validate. Preserved parallel research/depth16 edits and
  session entries. Historical saved artifact configurations were not rewritten.
- Both training CLIs now require a description for fresh runs and save it into metadata;
  full config persistence carries it into checkpoints. MLX legacy checkpoint resumes
  remain supported without a description. Updated fresh-run test fixtures accordingly.
- Added queryable `runs.description` and `description_source` fields, shown by registry
  list. Existing SQLite databases add columns automatically; old JSON snapshots restore
  with nullable descriptions. Retain existing known descriptions when later imports
  have none. Backfill from metadata/saved config or an unambiguous exact match of all
  saved settings against a described repo config (ignore only description/output path),
  recording the source. Never infer intent merely from a related filename.
- Registry refresh currently contains40 retained runs,23 with sourced descriptions;
  unmatched historical intent remainsnull. Portable snapshot updated. Existing
  milestones and inference summaries retained. Added short config example and
  registry/CLI instructions without expanding the root walkthrough.
- Verification: full offline regression suite passed119 tests, with10 inference-only
  skips. Tests cover new-run validation, all current config descriptions, registry schema
  migration/retention/export/restore, saved-config backfill, both backends' metadata,
  and description-free legacy resume. TOML and whitespace checks passed. No training,
  model downloads or sweeps launched for this change. Not committed in this turn.

## 2026-12-09 — Local live training dashboard

- Added `python -m llm_training.monitoring`: read-only standard-library localhost
  HTTP server, browser dashboard and locally served Plotly bundle. Optional monitoring
  extra installed in .venv (Plotly6.9.0); training environments need no plotting/server
  dependency. Server binds127.0.0.1, supports root/run selection, port and retained-point
  limits, and never loads model weights or corpus arrays. Launched at127.0.0.1:8766
  for the user; no training restarted or launched.
- Viewer polls every2s, compares up to4 runs, plots train/validation loss, interval and
  cumulative wall throughput, LR, pre-clip gradient norms/clip scale, tensor weight/
  gradient/update RMS and arbitrary numeric diagnostic channels (including logged
  noise/activation/logit probes). Step/absolute-target axes, EMA, log loss, pan/zoom,
  reset/follow, pause, samples/intent/provenance and visible-data JSON export. Validation
  and probe values appear only when measured. Loss comparison warns on different
  tokenizer/data settings. Last metric-write age is distinct from viewer connectivity;
  metadata status does not establish process liveness.
- Incremental CSV/JSONL readers retry incomplete final lines, reset on truncation or
  rotation, retain bounded records, and normalize resumed token budgets. Scalar keys
  interned; API sends only selected diagnostic channels plus a channel catalogue,
  avoiding retransmission of every tensor scalar every poll. Sample tail bounded32KiB.
  HTTP only serves registered runs/fixed assets. UI uses textContent for samples and
  metadata. Plotly UI revision remains stable after user zoom; unchanged select options
  are retained to avoid resetting dropdowns on live refresh.
- Both training backends automatically flush `live.jsonl` on first/final update and
  every10updates by default. Records use existing loss/gradient norm, LR, wall metrics,
  total historical targets and clipping scale; no extra validation or gradient probes.
  Optional `[monitoring] every=N`,0disables. Cadence validated/saved in metadata and
  registry environment JSON. Frequent live records bypass the summary-registry update
  path. Existing running processes remain viewable at their original logging cadence;
  new scalar cadence takes effect on a new/restarted process.
- Verification: full offline training suite passed123tests with10inference-only skips.
 21focused PyTorch/MLX training tests passed after adding assertions for live.jsonl
  steps, historical token totals and gradient values.4monitoring tests cover scalar
  configuration/disable, partial writes, retention/truncation, selected channels,
  resume normalization, sample handling, HTTP refresh and path restrictions. Node
  client fixture tests six plots, displayed values/token axes, zoom/follow preservation
  after another poll, and pause. JS/Python syntax and whitespace checks passed.
- Real server HTTP checked40run listings and depth16 run's17eval/statistics rows with
 1384available diagnostic channels. Local Plotly asset served200 (~4.85MB). Browser
  automation host was unavailable; native Chrome binding also timed out. Visual/browser
  rendering was therefore not verified; client behavior tested with DOM/Plotly fixtures.
  Root/stage README links and short monitoring workflow/config instructions added.
  Existing unrelated working-tree config/registry/progress changes preserved.

## 2026-12-09 — Clarify sparse diagnostic time series

- User screenshot showed isolated points, ambiguous axes, and a collapsed tensor
  selector. Inspected selected depth16-02 run: statistics records only at steps0/1,
  live scalars through step350, detailed statistics cadence500. Update/gradient values
  are absent at step0; each plotted selected diagnostic has one usable point at step1.
  Embedding update RMS at step1 is9.557943e-7, not zero. No training settings changed.
- Fixed Plotly axis titles to object/text form so training-progress units are actually
  displayed. Added y-axis titles/scientific ticks, shared nonnegative observed-progress
  x ranges, sensible relative ranges for constant/single-point values, and zero/one
  measurement annotations. Small series show markers and lines once multiple actual
  points exist; no synthetic/interpolated measurements added.
- Added per-channel measurement counts, latest step/value and next statistics/noise
  probe cadence. Stopped metadata statuses are labeled instead of promising another
  record. Fixed tensor/measurement controls with labeled grid columns and mobile
  stacking; selected full tensor name exposed via hover title.
- Verification: Node client checks now cover Plotly title structure, nonnegative
  progress range, tiny RMS scaling, single-point/cadence messages, and transition to
  a two-point time series, in addition to pause and preserved zoom. JS syntax and
  whitespace checks pass. Existing dashboard server serves changed static assets;
  user should refresh browser. No restart, extra probes, or training run launched.

### 2026-12-09 — Highlight hovered dashboard measurements

- Replaced Plotly's arrow labels with a white-ringed point on the hovered curve
  and a bounded plain-text tooltip. Labels identify the measurement, token count
  in millions (or optimizer step), recorded step, run, and train-loss EMA setting.
- Hover coordinates use the selected trace's axes, including logarithmic and
  secondary axes. Labels and points clear on unhover, zoom/pan, and data refresh.
- Verification: Node client checks pass with added hover position, labeled EMA
  value/progress/step, and unhover assertions; JS syntax and git diff whitespace
  checks pass. Browser visual verification remains unavailable. Refresh the open
  dashboard to load the updated static assets; training needs no restart.

### 2026-12-09 — Parameter dynamics overview and linked heatmap

- Added a full-width parameter overview: embeddings, attention, MLPs/experts,
  normalization, routers, and other tensors. Default relative-update curves show
  medians and 10–90% bands across tensors; optional pooled RMS weights squared
  values by element count. Pooled relative updates use group update RMS divided
  by group weight RMS. Matching recorded weights and biases are included.
- Added a layer-ordered, vertically scrollable/resizable tensor/time heatmap with
  selectable run, shared metric and name filter, log/linear color scales, actual
  values on hover, and clickable rows opening individual tensor histories.
  Undefined values remain gaps; log views omit zeros. Heatmaps retain endpoints
  when sampling to 250 columns; summary curves use all retained records.
- API optionally returns one whitelisted tensor metric plus pooling inputs;
  existing diagnostic channel filtering remains available. No training changes,
  dependencies, probes, or extra GPU work. Updated viewer instructions and
  restarted the existing localhost:8766 dashboard (session 60189).
- Verification: five Python reader/API/HTTP tests pass. Node client checks cover
  eight plots, quantiles, element-weighted RMS and relative-update math, natural
  layer order, log heatmap/raw hover values, click-to-history, pooled toggle,
  empty filter results, hover, pause, and preserved zoom. JS syntax and whitespace
  checks pass. Loaded real depth16-02 logs: 195 relative-update tensors across 11
  snapshots at inspection; reductions produce finite grouped medians/RMSs.
- Browser access host remains unavailable, so interactive visual QA is unverified.
  User: refresh the dashboard, inspect the overview and click heatmap rows. No
  training restart required. Layer-at-a-selected-step profile remains a possible
  later addition; this change implements the agreed summary and heatmap first.

### 2026-12-09 — Compact parameter heatmap scale

- Replaced the full-height Plotly colorbar with a horizontal HTML scale above
  the heatmap's scroll area. It stays visible during internal scrolling, uses
  five labeled ticks in actual measurement units, and shares exact color stops
  and bounds with the heatmap. Removed the unused right-hand colorbar margin.
- Legend handles log/linear and constant ranges, and hides for empty results.
  Updated viewer instructions. Node client checks (including scale endpoints,
  shared colors and empty-state visibility), JS syntax and whitespace checks pass.
  Visual QA remains unavailable; refresh the dashboard to load static changes.

### 2026-12-09 — Distinct curve colors and graph help

- Replaced dashed/dotted curve differentiation with solid lines and distinct
  colors for train/validation, interval/average throughput, gradient summaries
  and clipping, and each run/group pair in parameter summaries. Extended the
  palette to cover four runs × six groups; percentile shading matches its line.
- Added hidden-by-default ⓘ explanations for all eight charts, accessible on
  hover and keyboard focus. Explain measurements, axes, sampling, and relevant
  patterns to inspect; heatmap help also clarifies parameter-free MLP layer 1.
  Tooltips anchor to the heading to stay within the panel on narrow screens.
- Verification: Node client checks pass, including solid and distinct colors
  within multi-series graphs and unique accessible help links for all charts.
  JS syntax and git diff whitespace checks pass. Browser visual QA remains
  unavailable. User: refresh the dashboard; no server or training restart needed.

### 2026-12-09 — Separate gradient norms from clipping

- Split the dual-axis graph into stacked gradient-norm and clipping charts.
  Norms retain raw and interval-mean series, with per-run horizontal reference
  lines for positive configured grad_clip thresholds. Clipping shows sampled
  scale and logged interval.clipped_fraction on one bounded 0–1 scale (with top
  padding). No synthesized clipping-frequency estimates or additional probes.
- Both plots share follow bounds and synchronize manual x-axis pan/zoom/reset.
  Added clipping hover help, updated norm explanation and viewer instructions;
  retained distinct solid-line colors and existing measurement tooltips.
- Verification: Node client checks pass for nine charts, no secondary norm axis,
  threshold value, separate scale/fraction values, bounded clipping axis, initial
  shared bounds and bidirectional zoom/reset synchronization, plus prior checks.
  JS syntax and git diff whitespace checks pass. Browser visual QA remains
  unavailable. Refresh the dashboard; no server or training restart needed.

### 2026-12-09 — Clip-scale interval medians and explicit curve explanations

- Clipping now defaults to median sampled clip scale and a matching 10–90% band,
  alongside the logged fraction clipped. Raw samples are initially legend-only.
  Quantiles use retained live-log samples grouped by actual statistics boundaries;
  empty intervals stay gaps, resumed start samples are excluded, and the current
  tail is marked partial. Without boundaries, use cadence windows ending at
  recorded samples. Hover shows sample count, step bounds, and partial status.
- Rewrote gradient help as explicit explanations of pre-clip norm, interval mean
  over all updates, and configured threshold; clipping help explains each line,
  band, strength versus frequency, sampling and retained/partial coverage.
- Verification: Node client checks pass with added interval boundary, quantile,
  empty-window, partial-tail, resumed-start, raw visibility and band assertions;
  JS syntax and whitespace checks pass. Real depth16-02 logs reduce successfully:
  latest complete interval at step 23500 has 50 samples, median scale ~0.761;
  current partial interval at step 23940 has 44 samples, median ~0.731.
  Browser visual QA remains unavailable. Refresh dashboard; no training or server
  restart needed. No new GPU probes or training-logging changes.

### 2026-12-09 — Resume-aware branch visualizations

- Added default-enabled Show parent history & forks. Resume metadata resolves
  registered parent run IDs (including stable/snapshot checkpoint paths and moved
  roots), fork optimizer step and normalized historical token count. Ancestor
  payloads are clipped at each source fork, recurse with cycle/depth protection,
  and never load model weights or follow arbitrary URL/metadata file paths.
  --run viewers discover available ancestors in sibling run directories too.
- Client deduplicates common ancestor history, draws automatic parents in gray,
  preserves selected branch colors, and marks fork positions across scalar and
  parameter-summary plots. Parent explicitly selected = full continued control
  trajectory. Scalar curves anchor only to exact measured fork values; train EMA
  inherits parent state using the same logged channels as the parent curve.
  Heatmaps/cards/samples remain focused on selected runs. Threshold reference
  lines are limited to each run's observed span in branch mode.
- Sidebar lists lineage and reports missing/retained-away parent histories.
  Absolute token coordinates remain correct across changed accumulation/batches.
  Export retains ancestor payloads. Turning branch view off restores independent
  comparisons; no training instrumentation or new dependencies.
- Verification: six Python tests pass (HTTP/assets, snapshot ancestry, cutoffs,
  effective-batch change, --run family, unavailable parent, cycles, prior reader
  checks). Node checks pass for shared-parent union, explicit-parent control,
  exact anchor/no invented missing anchor, EMA continuity, fork marker positions,
  branch toggle, and prior nine-chart interactions. JS syntax/whitespace pass.
  Real anneal-3000 lineage resolves fork step 100000 / 2.048B targets and two
  ancestors; parent eval histories end exactly at steps 100000 and 15000.
- Restarted localhost:8766 dashboard with new API (session 76712). Browser host
  remains unavailable, so visual QA is unverified. User: refresh, select up to
  four branches, optionally include the parent control; no training restart.

### 2026-12-09 — Matched 1,000-step clipping continuation configs

- Latest interrupted dense-depth16 multilingual run is -2b-02; immutable source
  checkpoint is checkpoints/step-000025500/checkpoint.json at 522.24M targets.
  Added sequential_gpt_mlx_dense_depth16_clip{1,2}_1k.toml with intent/architecture/
  rationale descriptions and distinct outputs. Both target absolute step 26500
  (+1000 updates / 20.48M targets); only experimental difference is grad_clip 1
  versus 2. Preserve architecture, Adam state, data position/seed, batch 20480,
  LR .001, original warmup and 80k–100k decay horizon, and logging/eval settings.
- Added explicit --allow-grad-clip-change resume override; ordinary resumes still
  reject clipping mismatches. Override requires --resume and bypasses only the
  grad_clip compatibility check. Updated short resume instructions.
- Verification: all ten tiny MLX checkpoint/resume tests pass outside sandbox
  (Metal access required), including new default-rejection/opt-in, source intact,
  preserved start step/metadata, continued normal resume and other-setting guard
  checks. Parsed both configs and compared against source checkpoint config:
  only descriptions, output, total steps and the intended threshold differ.
  Confirmed immutable manifest/model/optimizer files exist. Actual 1k branches
  remain unrun for the user; launch both sequentially from that same snapshot and
  compare equal-token validation plus clip-scale medians/fractions in dashboard.

### 2026-12-09 — Full-window graph mode

- Added Full screen / Exit full screen controls to all nine charts. A viewport
  overlay reuses the same Plotly element, fills available height for scalar plots,
  preserves chart state/live updates and dashboard layout space, and restores
  the dashboard with Escape or the toggle. Explicit Plotly resize runs on entry
  and exit; normal resize support remains active.
- Heatmap fullscreen retains its compact legend and scrollable natural row height.
  Clicking a tensor exits heatmap fullscreen before opening its detailed history.
  Added dialog labels, focus return, keyboard focus containment, background scroll
  lock, and visible chart titles in expanded mode. Updated viewer instructions.
- Verification: Node client checks pass for expansion/collapse, resize, Escape,
  focus containment, preserved expanded state/zoom revision through polling,
  heatmap toggling and click-to-history exit. HTML structure check confirms all
  nine chart wrappers and heatmap legend containment; JS syntax/whitespace pass.
  Browser visual QA remains unavailable. Refresh dashboard; static-only changes
  require no server/training restart.

### 2026-12-10 — Save monitoring and experiment-tracking progress

- Reviewed pending changes for commit/push: required training-config descriptions
  and registry provenance/export; dense multilingual depth16 config and matched
  clipping continuations; explicit clipping-change resume override; inexpensive
  live logging in both training loops; local dashboard with parameter summaries,
  heatmaps, clip quantiles, branch lineage, hover explanations and fullscreen.
- Final verification: offline Python suite ran 126 tests successfully, with 10
  skipped (116 passed). Node dashboard client checks pass, all three JavaScript
  modules pass syntax checks, all 36 training configs have descriptions, and git
  diff whitespace checks pass. Artifacts, local environments, caches and SQLite
  database remain ignored; portable experiment summary JSON is included.
- User has run the clipping branches; their displayed short-run losses overlap
  despite substantially different clipping frequencies. No new substantial run,
  evaluation, corpus download or notebook execution launched during this save.
- Remaining: browser automation is unavailable for visual QA; continue reviewing
  exact equal-token validation metrics before selecting the next experiment.
  Local dashboard remains running on localhost:8766 (session 76712).
