"""Proposal-weighted acceptance and matched-prompt timing plots."""

from collections import defaultdict
from statistics import median

import matplotlib.pyplot as plt


def plot_dialog(records, *, bin_tokens=512):
    if not records:
        raise ValueError("Collect at least one dialog turn first")
    if bin_tokens < 1:
        raise ValueError("bin_tokens must be positive")
    bins = defaultdict(lambda: [0, 0])
    histogram = defaultdict(int)
    for turn in records:
        for row in turn["rounds"]:
            if row["proposed"]:
                group = bins[row["context_tokens"] // bin_tokens]
                group[0] += row["accepted"]
                group[1] += row["proposed"]
                histogram[row["accepted"]] += 1
    if not bins:
        raise ValueError("These records contain no speculative rounds")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
    ordered = sorted(bins)
    axes[0].plot([(b + .5) * bin_tokens for b in ordered],
                 [100 * bins[b][0] / bins[b][1] for b in ordered], "o-")
    axes[0].set(xlabel=f"Context tokens at verification ({bin_tokens}-token bins)",
                ylabel="Accepted / all proposed (%)", ylim=(-2, 105), yticks=range(0, 101, 20),
                title="Proposal-weighted acceptance as context grows")
    speculative = [r for r in records if r["acceptance"] is not None]
    axes[1].plot([r["prompt_tokens"] for r in speculative],
                 [100 * r["acceptance"] for r in speculative], "o-")
    for r in speculative:
        axes[1].annotate(str(r["turn"]), (r["prompt_tokens"], 100 * r["acceptance"]),
                         xytext=(4, 4), textcoords="offset points")
    axes[1].set(xlabel="Prompt tokens at turn start (labels = turn number)",
                ylabel="Accepted / all proposed (%)", ylim=(-2, 105), yticks=range(0, 101, 20),
                title="Acceptance over the complete response, per turn")
    keys = sorted(histogram)
    axes[2].bar(keys, [histogram[k] for k in keys])
    axes[2].set(xlabel="Accepted proposals in one verification round", ylabel="Target calls",
                title="How much draft work survives each target call", xticks=keys)
    for ax in axes:
        ax.grid(axis="y", alpha=.25)
    plt.show()
    return fig


def plot_comparison(rows):
    if not rows:
        raise ValueError("Run a matched-prompt comparison first")
    groups = defaultdict(list)
    for row in rows:
        groups[row["draft_tokens"]].append(row)
    keys = sorted(groups)
    labels = ["Target only" if k == 0 else f"Draft {k}" for k in keys]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, metric, title in zip(axes, ("decode_speedup", "total_speedup"),
                                ("Decode phase", "Prefill + decode")):
        ax.bar(labels, [median(r[metric] for r in groups[k]) for k in keys])
        for i, k in enumerate(keys):
            ax.scatter([i] * len(groups[k]), [r[metric] for r in groups[k]], c="black", s=15)
        ax.axhline(1, color="gray", ls="--")
        ax.set(ylabel="Speedup vs target only (×)", title=f"{title}: median and individual repeats")
        ax.grid(axis="y", alpha=.25)
    mismatches = sum(not r["matches_target"] for r in rows)
    fig.suptitle(f"Matched-prompt greedy decoding · {mismatches} output mismatches")
    plt.show()
    return fig


def plot_model_speeds(rows):
    """Show standalone throughput and prefill with individual measured repeats."""
    groups = {role: [r for r in rows if r["model"] == role] for role in ("target", "draft")}
    if any(not values for values in groups.values()):
        raise ValueError("Provide standalone timing rows for both target and draft")
    labels = ["Target alone", "Draft alone"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, metric, ylabel, title in zip(
        axes, ("tokens_per_second", "prefill_seconds"),
        ("Generated tokens / second (higher is faster)", "Prefill seconds (lower is faster)"),
        ("Single-token decode: equal output token counts", "Same prompt, fresh cache for every run"),
    ):
        values = [[r[metric] for r in groups[role]] for role in groups]
        medians = [median(v) for v in values]
        bars = ax.bar(labels, medians)
        ax.bar_label(bars, fmt="%.2f", padding=4)
        for i, samples in enumerate(values):
            ax.scatter([i] * len(samples), samples, color="black", s=15)
        ax.set(ylabel=ylabel, title=title)
        ax.margins(y=.15)
        ax.grid(axis="y", alpha=.25)
    ratio = median(r["decode_speedup_vs_target"] for r in groups["draft"])
    fig.suptitle(f"Standalone model speed · draft {ratio:.2f}× target decode throughput")
    plt.show()
    return fig
