"""
Extract emotion vectors from OLMo 3 7B checkpoints.

For each checkpoint:
1. Run emotion stories through the model, extract residual stream activations
   at the analysis layer (~2/3 depth = layer 21 of 32).
2. Average activations across tokens (starting at token 50) and across stories
   per emotion to get raw emotion vectors.
3. Center by subtracting the mean across all emotions.
4. Denoise by projecting out top PCs of neutral transcript activations.

Usage:
    python extract_emotion_vectors.py --checkpoint allenai/Olmo-3-7B-Think
    python extract_emotion_vectors.py --checkpoint allenai/Olmo-3-7B-Think --revision step_1375
    python extract_emotion_vectors.py --checkpoints-file checkpoints.json --output-dir results/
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

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

ANALYSIS_LAYER = 21  # ~2/3 of 32 layers
TOKEN_OFFSET = 50    # Skip first 50 tokens per Sofroniew methodology
NEUTRAL_PC_VARIANCE_THRESHOLD = 0.50  # Project out PCs explaining 50% of variance

# Default checkpoints spanning the full training pipeline
DEFAULT_CHECKPOINTS = [
    # Pretraining (early, mid, late)
    {"repo": "allenai/Olmo-3-1025-7B", "revision": "stage1-step1000", "stage": "pretrain_early"},
    {"repo": "allenai/Olmo-3-1025-7B", "revision": "stage2-ingredient2-step1000", "stage": "pretrain_mid"},
    {"repo": "allenai/Olmo-3-1025-7B", "revision": None, "stage": "pretrain_final"},
    # SFT (early, late)
    {"repo": "allenai/Olmo-3-7B-Think-SFT", "revision": "step_1000", "stage": "sft_early"},
    {"repo": "allenai/Olmo-3-7B-Think-SFT", "revision": None, "stage": "sft_final"},
    # DPO
    {"repo": "allenai/Olmo-3-7B-Think-DPO", "revision": None, "stage": "dpo"},
    # RLVR (early, mid, late, final)
    {"repo": "allenai/Olmo-3-7B-Think", "revision": "step_25", "stage": "rlvr_early"},
    {"repo": "allenai/Olmo-3-7B-Think", "revision": "step_675", "stage": "rlvr_mid"},
    {"repo": "allenai/Olmo-3-7B-Think", "revision": "step_1375", "stage": "rlvr_final"},
]


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model_and_tokenizer(repo: str, revision: str | None = None):
    """Load an OLMo checkpoint with hidden state output enabled."""
    logger.info("Loading %s (revision=%s)", repo, revision)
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
    return model, tokenizer


# ---------------------------------------------------------------------------
# Activation extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_activations(
    model,
    tokenizer,
    texts: list[str],
    layer: int = ANALYSIS_LAYER,
    token_offset: int = TOKEN_OFFSET,
    batch_size: int = 8,
) -> np.ndarray:
    """
    Extract mean residual stream activations at `layer` for each text.

    For each text, activations are averaged across all token positions
    starting at `token_offset`.

    Returns: np.ndarray of shape (len(texts), hidden_dim)
    """
    all_activations = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
        ).to(model.device)

        outputs = model(**inputs)
        # hidden_states: tuple of (n_layers + 1) tensors, each (batch, seq, hidden)
        hidden = outputs.hidden_states[layer]  # (batch, seq, hidden)
        attention_mask = inputs["attention_mask"]  # (batch, seq)

        for j in range(hidden.shape[0]):
            seq_len = attention_mask[j].sum().item()
            start = min(token_offset, seq_len - 1)
            # Mean over token positions [start, seq_len)
            act = hidden[j, start:seq_len, :].float().mean(dim=0)  # (hidden,)
            all_activations.append(act.cpu().numpy())

        if (i // batch_size) % 10 == 0:
            logger.info("  Processed %d / %d texts", min(i + batch_size, len(texts)), len(texts))

    return np.stack(all_activations)


# ---------------------------------------------------------------------------
# Emotion vector computation
# ---------------------------------------------------------------------------

def compute_raw_emotion_vectors(
    model,
    tokenizer,
    stories_dir: Path,
    layer: int = ANALYSIS_LAYER,
    batch_size: int = 8,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """
    Compute raw (centered but not denoised) emotion vectors.

    Returns:
        emotion_vectors: dict mapping emotion name -> vector (hidden_dim,)
        mean_vector: the grand mean subtracted for centering
    """
    story_files = sorted(stories_dir.glob("*.json"))
    logger.info("Found %d emotion story files", len(story_files))

    emotion_activations = {}  # emotion -> (n_stories, hidden_dim)

    for sf in story_files:
        emotion = sf.stem
        data = json.loads(sf.read_text())
        texts = [s["text"] for s in data["stories"]]
        logger.info("Extracting activations for emotion '%s' (%d stories)", emotion, len(texts))

        acts = extract_activations(model, tokenizer, texts, layer=layer, batch_size=batch_size)
        emotion_activations[emotion] = acts

    # Mean activation per emotion
    emotion_means = {e: acts.mean(axis=0) for e, acts in emotion_activations.items()}

    # Grand mean across all emotions (for centering)
    all_means = np.stack(list(emotion_means.values()))
    grand_mean = all_means.mean(axis=0)

    # Center
    emotion_vectors = {e: v - grand_mean for e, v in emotion_means.items()}

    return emotion_vectors, grand_mean


def compute_neutral_pcs(
    model,
    tokenizer,
    neutral_path: Path,
    layer: int = ANALYSIS_LAYER,
    variance_threshold: float = NEUTRAL_PC_VARIANCE_THRESHOLD,
    batch_size: int = 8,
) -> np.ndarray:
    """
    Compute principal components of neutral transcript activations.

    Returns: projection matrix P of shape (n_pcs, hidden_dim) where n_pcs
    PCs explain >= variance_threshold of neutral activation variance.
    """
    data = json.loads(neutral_path.read_text())
    texts = [t["transcript"] for t in data]
    logger.info("Extracting activations for %d neutral transcripts", len(texts))

    acts = extract_activations(model, tokenizer, texts, layer=layer, batch_size=batch_size)

    # Center
    acts_centered = acts - acts.mean(axis=0, keepdims=True)

    # SVD
    U, S, Vt = np.linalg.svd(acts_centered, full_matrices=False)
    explained_var = (S ** 2) / (S ** 2).sum()
    cumvar = np.cumsum(explained_var)

    n_pcs = int(np.searchsorted(cumvar, variance_threshold)) + 1
    logger.info(
        "Neutral PCs: %d components explain %.1f%% of variance",
        n_pcs, cumvar[n_pcs - 1] * 100,
    )

    return Vt[:n_pcs]  # (n_pcs, hidden_dim)


def denoise_emotion_vectors(
    emotion_vectors: dict[str, np.ndarray],
    neutral_pcs: np.ndarray,
) -> dict[str, np.ndarray]:
    """Project out neutral PCs from emotion vectors."""
    denoised = {}
    for emotion, vec in emotion_vectors.items():
        # Project out: v' = v - P^T @ P @ v
        proj = neutral_pcs.T @ (neutral_pcs @ vec)
        denoised[emotion] = vec - proj
    return denoised


# ---------------------------------------------------------------------------
# Full pipeline for one checkpoint
# ---------------------------------------------------------------------------

def process_checkpoint(
    repo: str,
    revision: str | None,
    stage: str,
    stories_dir: Path,
    neutral_path: Path,
    output_dir: Path,
    layer: int = ANALYSIS_LAYER,
    batch_size: int = 8,
):
    """Extract and save emotion vectors for a single checkpoint."""
    logger.info("=" * 60)
    logger.info("Processing checkpoint: %s (revision=%s, stage=%s)", repo, revision, stage)
    logger.info("=" * 60)

    model, tokenizer = load_model_and_tokenizer(repo, revision)

    # 1. Raw emotion vectors
    emotion_vectors, grand_mean = compute_raw_emotion_vectors(
        model, tokenizer, stories_dir, layer=layer, batch_size=batch_size
    )

    # 2. Neutral PCs for denoising
    neutral_pcs = compute_neutral_pcs(
        model, tokenizer, neutral_path, layer=layer, batch_size=batch_size
    )

    # 3. Denoise
    denoised_vectors = denoise_emotion_vectors(emotion_vectors, neutral_pcs)

    # 4. Save
    checkpoint_dir = output_dir / stage
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    np.savez(
        checkpoint_dir / "emotion_vectors.npz",
        **{e: v for e, v in denoised_vectors.items()},
    )
    np.savez(
        checkpoint_dir / "raw_emotion_vectors.npz",
        **{e: v for e, v in emotion_vectors.items()},
    )
    np.save(checkpoint_dir / "grand_mean.npy", grand_mean)
    np.save(checkpoint_dir / "neutral_pcs.npy", neutral_pcs)

    # Save metadata
    meta = {
        "repo": repo,
        "revision": revision,
        "stage": stage,
        "layer": layer,
        "n_emotions": len(denoised_vectors),
        "emotions": sorted(denoised_vectors.keys()),
        "neutral_n_pcs": neutral_pcs.shape[0],
        "hidden_dim": grand_mean.shape[0],
    }
    (checkpoint_dir / "metadata.json").write_text(json.dumps(meta, indent=2))

    logger.info("Saved results to %s", checkpoint_dir)

    # Free GPU memory
    del model
    torch.cuda.empty_cache()

    return denoised_vectors


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Extract emotion vectors from OLMo checkpoints."
    )
    parser.add_argument("--checkpoint", type=str, help="Single HF repo to process")
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--stage", type=str, default="custom")
    parser.add_argument(
        "--checkpoints-file", type=str,
        help="JSON file with list of checkpoints (overrides --checkpoint)",
    )
    parser.add_argument("--stories-dir", type=str, default="stories")
    parser.add_argument("--neutral-path", type=str, default="neutral_transcripts/transcripts.json")
    parser.add_argument("--output-dir", type=str, default="results/emotion_vectors")
    parser.add_argument("--layer", type=int, default=ANALYSIS_LAYER)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    root = Path(__file__).parent
    stories_dir = root / args.stories_dir
    neutral_path = root / args.neutral_path
    output_dir = root / args.output_dir

    if args.checkpoints_file:
        checkpoints = json.loads(Path(args.checkpoints_file).read_text())
    elif args.checkpoint:
        checkpoints = [{"repo": args.checkpoint, "revision": args.revision, "stage": args.stage}]
    else:
        checkpoints = DEFAULT_CHECKPOINTS
        logger.info("Using default checkpoint list (%d checkpoints)", len(checkpoints))

    for ckpt in checkpoints:
        process_checkpoint(
            repo=ckpt["repo"],
            revision=ckpt.get("revision"),
            stage=ckpt["stage"],
            stories_dir=stories_dir,
            neutral_path=neutral_path,
            output_dir=output_dir,
            layer=args.layer,
            batch_size=args.batch_size,
        )

    logger.info("Done! All checkpoints processed.")


if __name__ == "__main__":
    main()
