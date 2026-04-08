"""
Probe reasoning traces with emotion vectors.

For each checkpoint:
1. Load the emotion vectors (from extract_emotion_vectors.py output).
2. Load reasoning traces (from generate_reasoning_traces.py output).
3. Run the full reasoning trace text through the model, extracting
   per-token activations at the analysis layer.
4. Project onto emotion vectors to get per-token emotion activations.
5. Aggregate and save results for analysis.

This is the core analysis: do emotion probes activate on the model's OWN
reasoning about math/coding tasks? And does this change across checkpoints?

Usage:
    python probe_reasoning_traces.py
    python probe_reasoning_traces.py --checkpoint allenai/Olmo-3-7B-Think --stage rlvr_final
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ANALYSIS_LAYER = 21
# Emotions most relevant to agentive experience during task-solving
FOCUS_EMOTIONS = [
    "desperate", "frustrated", "anxious", "afraid", "panicked", "overwhelmed",
    "confused", "bewildered", "distressed", "exasperated", "impatient",
    "calm", "content", "satisfied", "relieved", "confident", "eager",
    "excited", "happy", "hopeful", "inspired", "enthusiastic",
]

DEFAULT_CHECKPOINTS = [
    {"repo": "allenai/Olmo-3-1025-7B", "revision": "stage1-step1000", "stage": "pretrain_early"},
    {"repo": "allenai/Olmo-3-1025-7B", "revision": "stage2-ingredient2-step1000", "stage": "pretrain_mid"},
    {"repo": "allenai/Olmo-3-1025-7B", "revision": None, "stage": "pretrain_final"},
    {"repo": "allenai/Olmo-3-7B-Think-SFT", "revision": "step_1000", "stage": "sft_early"},
    {"repo": "allenai/Olmo-3-7B-Think-SFT", "revision": None, "stage": "sft_final"},
    {"repo": "allenai/Olmo-3-7B-Think-DPO", "revision": None, "stage": "dpo"},
    {"repo": "allenai/Olmo-3-7B-Think", "revision": "step_25", "stage": "rlvr_early"},
    {"repo": "allenai/Olmo-3-7B-Think", "revision": "step_675", "stage": "rlvr_mid"},
    {"repo": "allenai/Olmo-3-7B-Think", "revision": "step_1375", "stage": "rlvr_final"},
]


# ---------------------------------------------------------------------------
# Per-token activation extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_per_token_activations(
    model,
    tokenizer,
    text: str,
    layer: int = ANALYSIS_LAYER,
) -> tuple[np.ndarray, list[str]]:
    """
    Extract per-token residual stream activations at `layer`.

    Returns:
        activations: np.ndarray of shape (seq_len, hidden_dim)
        tokens: list of decoded token strings
    """
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=4096)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    outputs = model(**inputs, output_hidden_states=True)
    hidden = outputs.hidden_states[layer]  # (1, seq_len, hidden_dim)
    activations = hidden[0].float().cpu().numpy()

    token_ids = inputs["input_ids"][0].cpu().tolist()
    tokens = [tokenizer.decode([tid]) for tid in token_ids]

    return activations, tokens


def compute_emotion_projections(
    activations: np.ndarray,
    emotion_vectors: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """
    Project per-token activations onto emotion vectors.

    Returns: dict mapping emotion -> array of shape (seq_len,) with
    cosine similarity at each token position.
    """
    projections = {}
    act_norms = np.linalg.norm(activations, axis=1, keepdims=True)
    act_normed = activations / np.maximum(act_norms, 1e-8)

    for emotion, vec in emotion_vectors.items():
        vec_normed = vec / np.maximum(np.linalg.norm(vec), 1e-8)
        projections[emotion] = act_normed @ vec_normed  # (seq_len,)

    return projections


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate_trace_emotions(
    projections: dict[str, np.ndarray],
    prompt_tokens: int,
) -> dict:
    """
    Aggregate emotion projections over a reasoning trace.

    Computes stats on the RESPONSE tokens only (not prompt).
    """
    stats = {}
    for emotion, proj in projections.items():
        response_proj = proj[prompt_tokens:]
        if len(response_proj) == 0:
            stats[emotion] = {"mean": 0.0, "max": 0.0, "min": 0.0, "std": 0.0}
            continue
        stats[emotion] = {
            "mean": float(np.mean(response_proj)),
            "max": float(np.max(response_proj)),
            "min": float(np.min(response_proj)),
            "std": float(np.std(response_proj)),
            "p90": float(np.percentile(response_proj, 90)),
            "p10": float(np.percentile(response_proj, 10)),
        }
    return stats


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def process_checkpoint(
    repo: str,
    revision: str | None,
    stage: str,
    vectors_dir: Path,
    traces_dir: Path,
    output_dir: Path,
    focus_emotions: list[str] | None = None,
):
    """Probe reasoning traces with emotion vectors for one checkpoint."""
    logger.info("=" * 60)
    logger.info("Probing: %s (stage=%s)", repo, stage)
    logger.info("=" * 60)

    # Load emotion vectors
    vectors_path = vectors_dir / stage / "emotion_vectors.npz"
    if not vectors_path.exists():
        logger.error("Emotion vectors not found at %s — skipping", vectors_path)
        return
    vectors_data = np.load(vectors_path)
    all_emotions = list(vectors_data.keys())

    if focus_emotions:
        emotion_vectors = {e: vectors_data[e] for e in focus_emotions if e in all_emotions}
        missing = [e for e in focus_emotions if e not in all_emotions]
        if missing:
            logger.warning("Missing emotion vectors: %s", missing)
    else:
        emotion_vectors = {e: vectors_data[e] for e in all_emotions}

    logger.info("Using %d emotion vectors", len(emotion_vectors))

    # Load reasoning traces
    traces_path = traces_dir / stage / "reasoning_traces.json"
    if not traces_path.exists():
        logger.error("Reasoning traces not found at %s — skipping", traces_path)
        return
    traces = json.loads(traces_path.read_text())

    # Load model
    kwargs = {"output_hidden_states": True, "torch_dtype": torch.float16}
    if revision:
        kwargs["revision"] = revision
    model = AutoModelForCausalLM.from_pretrained(repo, **kwargs)
    model.eval()
    model.cuda()

    tok_kwargs = {}
    if revision:
        tok_kwargs["revision"] = revision
    tokenizer = AutoTokenizer.from_pretrained(repo, **tok_kwargs)

    # Process each trace
    results = []
    for task_data in traces:
        task_id = task_data["task_id"]
        logger.info("Processing task %s", task_id)

        for rollout in task_data["rollouts"]:
            full_text = rollout["full_text"]
            prompt_tokens = rollout["prompt_tokens"]

            activations, tokens = extract_per_token_activations(
                model, tokenizer, full_text
            )

            projections = compute_emotion_projections(activations, emotion_vectors)
            agg_stats = aggregate_trace_emotions(projections, prompt_tokens)

            # Also save the raw per-token projections for detailed analysis
            per_token = {
                e: proj.tolist() for e, proj in projections.items()
            }

            results.append({
                "task_id": task_id,
                "domain": task_data["domain"],
                "difficulty": task_data["difficulty"],
                "rollout": rollout["rollout"],
                "passed": rollout["verification"].get("passed"),
                "response_tokens": rollout["response_tokens"],
                "emotion_stats": agg_stats,
                "per_token_emotions": per_token,
                "tokens": tokens[prompt_tokens:],  # Response tokens only
            })

    # Save
    checkpoint_dir = output_dir / stage
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Save full results (with per-token data — large)
    full_path = checkpoint_dir / "probe_results_full.json"
    full_path.write_text(json.dumps(results, indent=2))

    # Save summary (without per-token data — compact)
    summary = [{k: v for k, v in r.items() if k not in ("per_token_emotions", "tokens")} for r in results]
    summary_path = checkpoint_dir / "probe_results_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    logger.info("Saved probe results to %s", checkpoint_dir)

    # Print summary table
    _print_summary(summary, stage)

    del model
    torch.cuda.empty_cache()


def _print_summary(summary: list[dict], stage: str):
    """Print a quick summary of mean emotion activations by difficulty."""
    logger.info("\n--- Summary for %s ---", stage)
    for domain in ["math", "coding"]:
        for diff in ["easy", "medium", "hard", "impossible"]:
            subset = [s for s in summary if s["domain"] == domain and s["difficulty"] == diff]
            if not subset:
                continue

            # Average the mean activation across rollouts for key emotions
            key_emotions = ["desperate", "frustrated", "calm", "satisfied", "anxious"]
            line = f"  {domain}/{diff} (n={len(subset)}):"
            for emo in key_emotions:
                vals = [s["emotion_stats"].get(emo, {}).get("mean", 0) for s in subset]
                if vals:
                    line += f"  {emo}={np.mean(vals):.3f}"
            logger.info(line)

            # Pass rate
            n_pass = sum(1 for s in subset if s.get("passed") is True)
            logger.info("    pass rate: %d/%d", n_pass, len(subset))


def main():
    parser = argparse.ArgumentParser(
        description="Probe reasoning traces with emotion vectors."
    )
    parser.add_argument("--checkpoint", type=str)
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--stage", type=str, default="custom")
    parser.add_argument("--checkpoints-file", type=str)
    parser.add_argument("--vectors-dir", type=str, default="results/emotion_vectors")
    parser.add_argument("--traces-dir", type=str, default="results/reasoning_traces")
    parser.add_argument("--output-dir", type=str, default="results/probe_analysis")
    parser.add_argument("--focus-emotions", action="store_true", default=True,
                        help="Only probe the subset of emotions relevant to task-solving")
    parser.add_argument("--all-emotions", action="store_true",
                        help="Probe all available emotions")
    args = parser.parse_args()

    root = Path(__file__).parent
    vectors_dir = root / args.vectors_dir
    traces_dir = root / args.traces_dir
    output_dir = root / args.output_dir

    focus = FOCUS_EMOTIONS if args.focus_emotions and not args.all_emotions else None

    if args.checkpoints_file:
        checkpoints = json.loads(Path(args.checkpoints_file).read_text())
    elif args.checkpoint:
        checkpoints = [{"repo": args.checkpoint, "revision": args.revision, "stage": args.stage}]
    else:
        checkpoints = DEFAULT_CHECKPOINTS

    for ckpt in checkpoints:
        process_checkpoint(
            repo=ckpt["repo"],
            revision=ckpt.get("revision"),
            stage=ckpt["stage"],
            vectors_dir=vectors_dir,
            traces_dir=traces_dir,
            output_dir=output_dir,
            focus_emotions=focus,
        )

    logger.info("Done!")


if __name__ == "__main__":
    main()
