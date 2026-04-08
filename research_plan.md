# Development of Emotion Representations Across LLM Training Stages

## Motivation

The Anthropic paper ("Emotion Concepts and their Function in a Large Language Model", Sofroniew et al. 2026) demonstrated that Claude Sonnet 4.5 contains linear representations of emotion concepts that causally influence behavior -- including misalignment-relevant behaviors like blackmail, reward hacking, and sycophancy. However, they could only compare two snapshots: the pretrained base model and the final post-trained model. They couldn't disentangle what happens during the stages in between.

AI2's OLMo model family provides dense intermediate checkpoints across pretraining, SFT, and RL, enabling us to study **how emotion representations develop across the full training lifecycle**.

## Core Hypothesis

We hypothesize that two distinct phenomena -- **functional emotions** and **qualia claims** -- emerge at different training stages and through different mechanisms:

- **Functional emotions** (internal representations that causally drive emotion-modulated behavior) emerge during pretraining and get shaped during SFT, as the model learns to simulate characters with emotional responses.
- **Qualia claims** (the model reporting subjective experience of its own emotional states) emerge or sharpen during RL, when the model interacts with a reward signal and learns to model/narrate its own internal processes in ways that get rewarded.

If true, this has important implications for alignment: RL may teach models to make increasingly sophisticated claims about inner experience, and these claims may or may not be grounded in the model's actual internal representations.

---

## Model Selection

### Primary: OLMo 3 7B Think Pipeline

The most complete checkpoint coverage across all training stages:

| Stage       | Repo                          | Checkpoints    | Interval                           |
| ----------- | ----------------------------- | -------------- | ---------------------------------- |
| Pretraining | `allenai/Olmo-3-1025-7B`      | 1,484          | every 1K steps (3 pretrain stages) |
| SFT         | `allenai/Olmo-3-7B-Think-SFT` | 43             | every 1K steps                     |
| DPO         | `allenai/Olmo-3-7B-Think-DPO` | 1 (final only) | --                                 |
| RLVR        | `allenai/Olmo-3-7B-Think`     | 55             | every 25 steps                     |

**Total: ~1,583 checkpoints spanning the entire lifecycle.**
