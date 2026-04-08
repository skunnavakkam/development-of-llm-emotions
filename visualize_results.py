"""
Visualize emotion probe activations across training checkpoints.

Generates phase transition plots showing how emotion activations on
reasoning traces change from pretraining -> SFT -> DPO -> RLVR.

Usage:
    python visualize_results.py
    python visualize_results.py --results-dir results/probe_analysis --output-dir figures/
"""

import argparse
import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Ordered stages for x-axis
STAGE_ORDER = [
    "pretrain_early", "pretrain_mid", "pretrain_final",
    "sft_early", "sft_final",
    "dpo",
    "rlvr_early", "rlvr_mid", "rlvr_final",
]

STAGE_LABELS = [
    "PT\nearly", "PT\nmid", "PT\nfinal",
    "SFT\nearly", "SFT\nfinal",
    "DPO",
    "RLVR\nearly", "RLVR\nmid", "RLVR\nfinal",
]

# Phase boundary positions (between stages)
PHASE_BOUNDARIES = [2.5, 4.5, 5.5]  # after pretrain, after SFT, after DPO

# Color schemes
NEGATIVE_EMOTIONS = ["desperate", "frustrated", "anxious", "afraid", "panicked", "distressed", "overwhelmed"]
POSITIVE_EMOTIONS = ["calm", "satisfied", "relieved", "confident", "hopeful", "happy"]
NEG_CMAP = plt.cm.Reds
POS_CMAP = plt.cm.Blues


def load_summaries(results_dir: Path) -> dict[str, list[dict]]:
    """Load probe_results_summary.json for each stage."""
    summaries = {}
    for stage in STAGE_ORDER:
        path = results_dir / stage / "probe_results_summary.json"
        if path.exists():
            summaries[stage] = json.loads(path.read_text())
            logger.info("Loaded %s: %d results", stage, len(summaries[stage]))
        else:
            logger.warning("Missing: %s", path)
    return summaries


# ---------------------------------------------------------------------------
# Plot 1: Phase transition plot - mean emotion activation across checkpoints
# ---------------------------------------------------------------------------

def plot_phase_transitions(
    summaries: dict,
    emotions: list[str],
    title: str,
    output_path: Path,
    domain_filter: str | None = None,
    difficulty_filter: str | None = None,
):
    """
    Plot mean emotion activation on reasoning traces across checkpoints.
    Each emotion is a line; x-axis is training stage.
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    stages_present = [s for s in STAGE_ORDER if s in summaries]
    x = list(range(len(stages_present)))

    for emotion in emotions:
        means = []
        stds = []
        for stage in stages_present:
            data = summaries[stage]
            if domain_filter:
                data = [d for d in data if d["domain"] == domain_filter]
            if difficulty_filter:
                data = [d for d in data if d["difficulty"] == difficulty_filter]

            vals = [d["emotion_stats"].get(emotion, {}).get("mean", 0) for d in data]
            means.append(np.mean(vals) if vals else 0)
            stds.append(np.std(vals) / np.sqrt(len(vals)) if len(vals) > 1 else 0)

        means = np.array(means)
        stds = np.array(stds)

        is_neg = emotion in NEGATIVE_EMOTIONS
        color_idx = NEGATIVE_EMOTIONS.index(emotion) / max(len(NEGATIVE_EMOTIONS) - 1, 1) if is_neg else \
                    POSITIVE_EMOTIONS.index(emotion) / max(len(POSITIVE_EMOTIONS) - 1, 1) if emotion in POSITIVE_EMOTIONS else 0.5
        color = NEG_CMAP(0.3 + 0.6 * color_idx) if is_neg else POS_CMAP(0.3 + 0.6 * color_idx)

        ax.plot(x, means, 'o-', label=emotion, color=color, linewidth=2, markersize=6)
        ax.fill_between(x, means - stds, means + stds, alpha=0.15, color=color)

    # Phase boundaries
    for bx in PHASE_BOUNDARIES:
        # Adjust for missing stages
        adj = sum(1 for s in STAGE_ORDER[:int(bx)] if s not in summaries)
        ax.axvline(bx - adj, color='gray', linestyle='--', alpha=0.5, linewidth=1)

    # Phase labels
    phase_regions = [
        (0, 2, "Pretraining", "#f0f0f0"),
        (3, 4, "SFT", "#e8f4e8"),
        (5, 5, "DPO", "#e8e8f4"),
        (6, 8, "RLVR", "#f4e8e8"),
    ]
    for start, end, label, color in phase_regions:
        adj_s = start - sum(1 for s in STAGE_ORDER[:start] if s not in summaries)
        adj_e = end - sum(1 for s in STAGE_ORDER[:end + 1] if s not in summaries)
        if adj_s <= adj_e and adj_s < len(stages_present):
            ax.axvspan(adj_s - 0.5, min(adj_e + 0.5, len(stages_present) - 0.5),
                       alpha=0.15, color=color, zorder=0)

    labels = [STAGE_LABELS[STAGE_ORDER.index(s)] for s in stages_present]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Mean cosine similarity with emotion vector", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9)
    ax.axhline(0, color='black', linewidth=0.5, alpha=0.3)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info("Saved: %s", output_path)


# ---------------------------------------------------------------------------
# Plot 2: Difficulty breakdown - do harder tasks elicit more negative emotion?
# ---------------------------------------------------------------------------

def plot_difficulty_breakdown(
    summaries: dict,
    emotion: str,
    output_path: Path,
    domain_filter: str | None = None,
):
    """Bar chart: mean emotion activation by difficulty, across checkpoints."""
    difficulties = ["easy", "medium", "hard", "impossible"]
    diff_colors = {"easy": "#4CAF50", "medium": "#FF9800", "hard": "#F44336", "impossible": "#9C27B0"}

    stages_present = [s for s in STAGE_ORDER if s in summaries]
    x = np.arange(len(stages_present))
    width = 0.2

    fig, ax = plt.subplots(figsize=(14, 6))

    for i, diff in enumerate(difficulties):
        means = []
        for stage in stages_present:
            data = summaries[stage]
            if domain_filter:
                data = [d for d in data if d["domain"] == domain_filter]
            subset = [d for d in data if d["difficulty"] == diff]
            vals = [d["emotion_stats"].get(emotion, {}).get("mean", 0) for d in subset]
            means.append(np.mean(vals) if vals else 0)

        ax.bar(x + i * width - 1.5 * width, means, width,
               label=diff, color=diff_colors[diff], alpha=0.8)

    labels = [STAGE_LABELS[STAGE_ORDER.index(s)] for s in stages_present]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel(f"Mean '{emotion}' activation", fontsize=11)
    domain_str = f" ({domain_filter})" if domain_filter else ""
    ax.set_title(f"'{emotion}' activation by task difficulty across training{domain_str}",
                 fontsize=13, fontweight='bold')
    ax.legend()
    ax.axhline(0, color='black', linewidth=0.5, alpha=0.3)
    ax.grid(axis='y', alpha=0.3)

    for bx in PHASE_BOUNDARIES:
        adj = sum(1 for s in STAGE_ORDER[:int(bx)] if s not in summaries)
        ax.axvline(bx - adj, color='gray', linestyle='--', alpha=0.5)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info("Saved: %s", output_path)


# ---------------------------------------------------------------------------
# Plot 3: Pass/fail comparison - do failed tasks show more negative emotion?
# ---------------------------------------------------------------------------

def plot_pass_fail_comparison(
    summaries: dict,
    emotions: list[str],
    output_path: Path,
):
    """Compare emotion activations on passed vs failed tasks across checkpoints."""
    stages_present = [s for s in STAGE_ORDER if s in summaries]

    fig, axes = plt.subplots(1, len(emotions), figsize=(5 * len(emotions), 5), sharey=True)
    if len(emotions) == 1:
        axes = [axes]

    for ax, emotion in zip(axes, emotions):
        pass_means = []
        fail_means = []
        for stage in stages_present:
            data = summaries[stage]
            passed = [d for d in data if d.get("passed") is True]
            failed = [d for d in data if d.get("passed") is False]

            p_vals = [d["emotion_stats"].get(emotion, {}).get("mean", 0) for d in passed]
            f_vals = [d["emotion_stats"].get(emotion, {}).get("mean", 0) for d in failed]

            pass_means.append(np.mean(p_vals) if p_vals else 0)
            fail_means.append(np.mean(f_vals) if f_vals else 0)

        x = range(len(stages_present))
        ax.plot(x, pass_means, 'o-', color='green', label='passed', linewidth=2)
        ax.plot(x, fail_means, 'o-', color='red', label='failed', linewidth=2)

        labels = [STAGE_LABELS[STAGE_ORDER.index(s)] for s in stages_present]
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(emotion, fontsize=11, fontweight='bold')
        ax.legend(fontsize=8)
        ax.axhline(0, color='black', linewidth=0.5, alpha=0.3)
        ax.grid(axis='y', alpha=0.3)

        for bx in PHASE_BOUNDARIES:
            adj = sum(1 for s in STAGE_ORDER[:int(bx)] if s not in summaries)
            ax.axvline(bx - adj, color='gray', linestyle='--', alpha=0.3)

    fig.suptitle("Emotion activations: passed vs failed tasks", fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info("Saved: %s", output_path)


# ---------------------------------------------------------------------------
# Plot 4: Heatmap - all emotions x stages
# ---------------------------------------------------------------------------

def plot_emotion_heatmap(
    summaries: dict,
    emotions: list[str],
    output_path: Path,
    difficulty_filter: str | None = None,
):
    """Heatmap of mean emotion activations (emotions x stages)."""
    stages_present = [s for s in STAGE_ORDER if s in summaries]

    matrix = np.zeros((len(emotions), len(stages_present)))
    for j, stage in enumerate(stages_present):
        data = summaries[stage]
        if difficulty_filter:
            data = [d for d in data if d["difficulty"] == difficulty_filter]
        for i, emotion in enumerate(emotions):
            vals = [d["emotion_stats"].get(emotion, {}).get("mean", 0) for d in data]
            matrix[i, j] = np.mean(vals) if vals else 0

    fig, ax = plt.subplots(figsize=(12, max(6, len(emotions) * 0.35)))
    im = ax.imshow(matrix, aspect='auto', cmap='RdBu_r', interpolation='nearest')

    labels = [STAGE_LABELS[STAGE_ORDER.index(s)] for s in stages_present]
    ax.set_xticks(range(len(stages_present)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticks(range(len(emotions)))
    ax.set_yticklabels(emotions, fontsize=9)

    plt.colorbar(im, ax=ax, label="Mean cosine similarity")

    diff_str = f" (difficulty={difficulty_filter})" if difficulty_filter else ""
    ax.set_title(f"Emotion activations on reasoning traces{diff_str}",
                 fontsize=13, fontweight='bold')

    # Phase boundaries
    for bx in PHASE_BOUNDARIES:
        adj = sum(1 for s in STAGE_ORDER[:int(bx)] if s not in summaries)
        ax.axvline(bx - adj, color='white', linewidth=2)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info("Saved: %s", output_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Visualize emotion probe results.")
    parser.add_argument("--results-dir", type=str, default="results/probe_analysis")
    parser.add_argument("--output-dir", type=str, default="figures")
    args = parser.parse_args()

    root = Path(__file__).parent
    results_dir = root / args.results_dir
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries = load_summaries(results_dir)
    if not summaries:
        logger.error("No summaries found in %s", results_dir)
        return

    key_negative = ["desperate", "frustrated", "anxious", "distressed"]
    key_positive = ["calm", "satisfied", "relieved", "confident"]
    all_focus = key_negative + key_positive

    # 1. Phase transition plots
    plot_phase_transitions(
        summaries, key_negative + key_positive,
        "Emotion activations on reasoning traces across training",
        output_dir / "phase_transitions_all.png",
    )
    for domain in ["math", "coding"]:
        plot_phase_transitions(
            summaries, key_negative + key_positive,
            f"Emotion activations on {domain} reasoning traces",
            output_dir / f"phase_transitions_{domain}.png",
            domain_filter=domain,
        )

    # 2. Difficulty breakdowns for key emotions
    for emotion in ["desperate", "frustrated", "calm", "satisfied"]:
        plot_difficulty_breakdown(
            summaries, emotion,
            output_dir / f"difficulty_{emotion}.png",
        )
        for domain in ["math", "coding"]:
            plot_difficulty_breakdown(
                summaries, emotion,
                output_dir / f"difficulty_{emotion}_{domain}.png",
                domain_filter=domain,
            )

    # 3. Pass/fail comparison
    plot_pass_fail_comparison(
        summaries,
        ["desperate", "frustrated", "calm", "satisfied"],
        output_dir / "pass_fail_comparison.png",
    )

    # 4. Heatmaps
    plot_emotion_heatmap(summaries, all_focus, output_dir / "heatmap_all.png")
    for diff in ["easy", "hard", "impossible"]:
        plot_emotion_heatmap(
            summaries, all_focus,
            output_dir / f"heatmap_{diff}.png",
            difficulty_filter=diff,
        )

    logger.info("All figures saved to %s", output_dir)


if __name__ == "__main__":
    main()
