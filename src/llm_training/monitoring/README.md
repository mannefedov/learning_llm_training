# Live training monitor

From the repository root, install the viewer extra and start the local server:

```sh
.venv/bin/python -m pip install -e '.[monitoring]'
.venv/bin/python -m llm_training.monitoring
```

Open **http://127.0.0.1:8766**. Select up to four runs to compare. The viewer reads
existing files and uses no GPU; it can attach while training is already running.
Plots and Plotly JavaScript are served locally, with no external logging service.

For **branch comparisons**, select continuation runs and leave **Show parent
history & forks** enabled. Recorded resume metadata adds available ancestor logs
in gray, once per parent, through the relevant fork. Vertical markers show fork
positions; the sidebar lists parent → child, step and token count. Select the
parent too to display its full continued training as a control. Total-token axes
account for effective-batch changes. Training-loss EMA carries over parent history;
curves connect at recorded fork measurements. Missing parent logs or history
outside `--points` retention leave gaps. Parent discovery uses the runs directory;
`--run` also discovers ancestors in sibling directories.

To watch a specific run:

```sh
.venv/bin/python -m llm_training.monitoring \
  --run artifacts/pretraining/gpt-mlx-dense-depth16-qwen-multilingual-2b-01
```

Use `--root` for another runs directory, `--port` for another port, or `--points`
to change retained history (default: latest 4,000 records per file). Polling is every
two seconds. Pan/scroll zoom, reset, pause refresh, change step/token axes, smooth
training loss, select parameter/diagnostic channels, inspect samples, or export the
visible data as JSON. Model weights and corpus binaries are never loaded.
Hover a curve to highlight a recorded point and see its labeled value, progress,
and optimizer step. Smoothed training-loss values show the selected EMA setting.
Curves use distinct colors and solid lines. Hover or keyboard-focus the ⓘ beside
each graph title for its measurements and patterns to look for.
Use **⛶ Full screen** above any graph to fill the browser window. Zoom, pan and
live updates stay active; **Escape** or **Exit full screen** restores the dashboard.
Gradient norm and clipping are separate stacked graphs with linked progress
zoom/pan. Norms include configured clipping-threshold reference lines; clipping
shows median sampled scale with a 10–90% band and the interval fraction of updates
clipped on a 0–1 axis. Hover the median for sample count and interval boundaries;
click the raw-scale legend entry to show individual samples. Scale quantiles use
retained live-log samples; clipped fraction uses the recorded statistics interval.

**Parameter dynamics overview** groups embeddings, attention, MLPs/experts,
normalization and routers. Curves show tensor medians with 10–90% bands; switch
to element-weighted RMS to pool by parameter count. For relative updates, pooling
uses group update RMS / group weight RMS. The default metric is relative update.
Filter tensor names, choose a heatmap run, and click a heatmap row to open its
history. Log scale omits zeros; missing values stay blank. The heatmap scrolls
vertically, with a compact color scale above the scroll area, and shows up to
250 evenly sampled recorded steps; summaries use all
retained records. Only tensors recorded by the run's statistics settings appear.

New MLX/PyTorch training runs automatically flush inexpensive scalars to
`live.jsonl`: training loss, LR, wall tok/s, gradient norm before clipping and clip
scale. The first/final update and every ten updates are recorded by default.
Optional config:

```toml
[monitoring]
every = 10  # Optimizer updates; 1 for every update, 0 to disable live scalars.
```

Existing processes keep their current logging cadence until restarted. Their
`metrics.csv`, `statistics.jsonl` and `samples.txt` can be viewed immediately.
Validation, activations, logits, parameter RMS and gradient-noise probes retain
existing evaluation/statistics frequencies; the monitor does not add GPU probes.
The diagnostic explorer shows every numeric channel actually recorded for a run.

The header's refresh time means the viewer connected successfully. **Last metric
write** shows log freshness; metadata status alone does not establish that a process
is still running. All tok/s curves are wall-clock rates including overhead. Compare
losses using matching tokenizers/data; run descriptions and provenance are available
below the plots. `--points` limits displayed history; original logs remain unchanged.
