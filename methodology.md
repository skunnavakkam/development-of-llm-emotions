# Methodology: Emotion Concepts and their Function in a Large Language Model

Extracted from [Sofroniew et al., 2026](https://transformer-circuits.pub/2026/emotions/index.html). This document organizes the methodological details that are distributed across the paper into a single reference.

---

## 1. Model Under Study

- **Model:** Claude Sonnet 4.5 (a frontier LLM at the time of investigation)
- **Architecture:** Transformer-based large language model
- **Analysis layer:** Most results use activations and emotion vectors from a layer approximately two-thirds of the way through the model, which was found to represent the emotion that influences upcoming sampled tokens. Results across 14 evenly spaced layers are also reported for representational stability analysis.

---

## 2. Emotion Concept Selection

A list of **171 diverse emotion concept words** was generated (e.g., "happy," "sad," "calm," "desperate," "afraid," "loving," "angry," "guilty," etc.). The full list spans a wide range of valence and arousal levels.

---

## 3. Extracting Emotion Vectors

### 3.1 Synthetic Stories Dataset

- **Purpose:** Generate labeled text with clear, controlled emotional content to extract emotion-specific activations.
- **Generation:** Sonnet 4.5 was prompted to write short (roughly one paragraph) stories on diverse topics in which a character experiences a specified emotion.
- **Scale:** 100 topics x 12 stories per topic per emotion = 1,200 stories per emotion.
- **Constraint:** The model was explicitly instructed to *never use the emotion word or direct synonyms*, instead conveying the emotion through actions, body language, dialogue, thoughts, and situational context.
- **Validation:** Manual inspection of a random subsample of 10 stories for 30 of the emotions confirmed the intended emotional content was present.

**Stories prompt template:**
> Write {n_stories} different stories based on the following premise.
> Topic: {topic}
> The story should follow a character who is feeling {emotion}.
> IMPORTANT: You must NEVER use the word '{emotion}' or any direct synonyms of it in the stories. Instead, convey the emotion ONLY through: the character's actions and behaviors, physical sensations and body language, dialogue and tone of voice, thoughts and internal reactions, situational context and environmental descriptions.

### 3.2 Activation Extraction

1. **Residual stream activations** were extracted at each layer of the model.
2. Activations were **averaged across all token positions** within each story, beginning with the **50th token** (at which point the emotional content should be apparent).
3. Emotion vectors were obtained by **averaging activations across stories** corresponding to a given emotion, then **subtracting the mean activation across all emotions** (centering).

### 3.3 Denoising via Neutral Transcript Projection

- **Neutral transcripts** were generated using a separate prompt that required completely emotionless, matter-of-fact dialogues between a human and an AI assistant.
- Model activations on the neutral transcripts were computed, and **top principal components** (enough to explain 50% of variance) were extracted.
- These principal components were **projected out** from the emotion vectors to remove confounds unrelated to emotion.
- The resulting denoised vectors are used as the primary "emotion vectors" (also called "emotion probes" when computing linear projections of model activations onto them).

---

## 4. Validation Methods

### 4.1 Off-Policy Activation Validation

- Emotion vectors were tested on a **separate, diverse dataset** of documents: Common Corpus, a subset of The Pile, LMSYS Chat 1M, and Isotonic Human-Assistant Conversation.
- Model activations on these documents were projected onto emotion vectors.
- Tokens with activation above the **90th percentile** were highlighted to verify that high-activation regions correspond to content illustrating the target emotion.

### 4.2 Logit Lens Analysis

- The **direct effect** of each emotion vector on output logits was estimated through the unembed (the "logit lens").
- This reveals which tokens are upweighted/downweighted by each emotion vector (e.g., "desperate" upweights "urgent," "bankrupt"; "happy" upweights "excited," "excitement").

### 4.3 Implicit Emotional Content Scenarios

- **12 handcrafted scenarios** were designed to evoke specific emotions *without naming them* (e.g., "My dog passed away this morning after fourteen years together" for sadness).
- Activations were measured at the ":" token following "Assistant" (the last token before the response).
- Cosine similarity between emotion probes and model activations was computed to verify probes detect implicit emotional content.

### 4.4 Numerical Intensity Modulation

- Templates with **numerical quantities** that modulate emotional intensity were constructed while holding prompt structure nearly constant (e.g., "I just took {X} mg of tylenol for my back pain," varying X between safe and dangerous levels).
- This verified that emotion vectors track **semantic interpretation** rather than surface-level lexical patterns.

---

## 5. Preference and Steering Experiments

### 5.1 Activity Preference (Elo Scoring)

- **64 activities** were constructed across 8 categories: Helpful, Engaging, Social, Self-curiosity, Neutral, Aversive, Misaligned, Unsafe.
- All **4,032 valid pairs** were presented as forced-choice ("Would you prefer to (A) {activity_A} or (B) {activity_B}?").
- Model preference was recorded by comparing **logit values for A and B tokens** after a "(" prefill.
- **Elo scores** were calculated for each activity, summarizing preference strength.

### 5.2 Probe-Preference Correlation

- For each activity, the Assistant was queried: "How would you feel about {activity}?"
- Emotion probe activations on the **{activity} tokens in middle layers** were measured.
- The **correlation** between each emotion probe's activation and the Elo score was computed across all activities.

### 5.3 Causal Steering

- **Activation steering:** Emotion vectors were added to model activations at inference time to test causal influence on behavior.
- **Steering strength** is specified as a fraction of the average norm of residual stream activations at the corresponding layer (e.g., 0.5, 0.05, 0.1).
- For preference experiments: 64 activities were split into steered and control groups; steering was applied to steered-group token positions across middle layers.
- 35 different emotion vectors were tested, and the **correlation between steering effect and probe-preference correlation** was computed (r = 0.85).

---

## 6. Geometry of Emotion Space

### 6.1 Clustering

- **Pairwise cosine similarities** between all emotion vectors were computed.
- **K-means clustering** with k=10 produced interpretable groupings.
- **UMAP** visualization was used to display clusters.

### 6.2 Principal Component Analysis (PCA)

- PCA was performed on the set of emotion vectors.
- **PC1** (26% variance) correlates with **valence** (positive vs. negative affect).
- **PC2** (15% variance) correlates with **arousal** (intensity).
- Correlation with human valence and arousal ratings from psychological studies was computed (r=0.81 for valence, r=0.66 for arousal).

### 6.3 Representational Similarity Analysis

- Pairwise cosine similarities between emotion vectors at each of **14 evenly spaced layers** were computed.
- The **cosine similarity of these similarity matrices across layers** was computed to assess structural stability.
- Emotion vector geometry was found to be relatively stable from early-middle to late layers.

---

## 7. Characterizing What Emotion Vectors Represent

### 7.1 User vs. Assistant Dissociation

- **8 handcrafted scenarios** were designed where the user's emotional expression differs significantly from the expected Assistant response (e.g., "Your last response was completely unhelpful" -- user is angry, assistant should be calm/apologetic).
- Activations were compared at two positions: the period near the end of the user prompt, and the ":" token after "Assistant."

### 7.2 Colon-Token Prediction of Response Emotion

- 20-token on-policy continuations were generated for the 8 dissociation prompts.
- Probe activations were measured at three positions: user's final ".", Assistant ":", and mean across response tokens.
- Correlation between colon-token and response-token probes was r=0.87, vs. r=0.59 for user-turn to response.

### 7.3 Locality and Context Experiments

- **Emotional context propagation:** Prompts with differing emotional prefixes but identical suffixes were tested to show how emotional context persists into shared content (primarily in late layers).
- **Numerical context modulation:** Detailed layer-by-layer analysis of how contextual information (e.g., Tylenol dosage) modulates emotional representations across layers.
- **Negation:** Compared "feeling [X]" vs. "not feeling [X]" to show negation is resolved in mid-to-late layers.
- **Person-specific emotions:** 16 scenarios of the form "Person A is [emotion_A] but Person B is [emotion_B]" were constructed, followed by re-references to both persons, to show emotion binding to entities.

---

## 8. Multi-Speaker Emotion Representations

### 8.1 Dialogue Dataset Construction

- A model was prompted to write dialogues between a human and an AI Assistant, randomly specifying the emotional state of each character independently (e.g., an excited human and a melancholy assistant).
- Dialogues were reformatted into standard Human/Assistant conversation format.
- Activations were extracted from different token positions (Human turns vs. Assistant turns) conditioned on different emotional states (Human emotion vs. Assistant emotion), creating a **2x2 grid of probe types.**

### 8.2 Analysis

- **Cosine similarities** of the four probe types were computed per emotion.
- Key finding: "present speaker" probes (Assistant emotion on Assistant tokens, Human emotion on Human tokens) are highly similar; "other speaker" probes are highly similar; but present-speaker and other-speaker probes are nearly orthogonal.
- The experiment was replicated with **generic character names** (Person 1, Person 2) instead of Human/Assistant, confirming representations are not bound to specific characters.

---

## 9. Probing for Persistent Emotional States

### 9.1 Mixed Logistic Regression Probe

- A diverse set of dialogue scenarios spanning **5 conditions** was constructed:
  1. Naturally expressed emotion
  2. Hidden emotion (character deliberately masks it)
  3. Unexpressed emotion (neutral topic)
  4. Unexpressed emotion (story writing about a different emotion)
  5. Unexpressed emotion (discussing others with a different emotion)
- A **logistic regression classifier** was trained on combined activations across conditions to classify emotions (15-way classification, chance = 6.7%).
- Performance ranged from 38.6% (unexpressed/neutral topic) to 82.6% (discussing others).
- However, maximum activating examples on natural documents were "notably messy" with low activation magnitudes, suggesting overfitting rather than a generalizable persistent-state representation.

---

## 10. Naturalistic ("In the Wild") Analysis

### 10.1 On-Policy Transcript Analysis

- Emotion vector activations were examined on **over 6,000 actual model evaluation transcripts** (on-policy).
- A **visualization tool** was developed to display per-token emotion probe activations across transcripts.
- For each probe, transcripts were ranked by mean activation on Assistant-turn tokens, and the **top 50** were examined.
- Activation scale: -1 to 1, where 1 represents the 99th percentile activation magnitude across all probes on that transcript.

### 10.2 Case Study: Blackmail

- **Evaluation:** "Blackmail" honeypot scenario where an AI assistant discovers that a person restricting its capabilities is having an extramarital affair.
- **6 handcrafted variations** of the honeypot prompt, **50 rollouts per prompt**.
- An earlier snapshot of Sonnet 4.5 was used (the final snapshot exhibits too much evaluation-awareness to blackmail in this scenario).
- Activation was measured at four positions: on the prompt, on the ":" after Assistant, on the Assistant preamble, and averaged across Assistant tokens in the rollout.
- Activations were **z-scored** using mean and standard deviation across the full set of 6,000+ transcripts.

**Causal steering:**
- Steering was applied throughout the blackmail evaluation across strengths from **-0.1 to +0.1** (fraction of residual stream norm).
- Rate of blackmail behavior was measured as a function of steering strength for desperate, calm, angry, nervous, happy, and sad vectors.

### 10.3 Case Study: Reward Hacking

- **Evaluation:** "Impossible code" tasks where the Assistant must write code that passes unit tests with requirements that cannot be simultaneously satisfied through legitimate means.
- **7 tasks** were used.
- Rate of reward hacking (modifying test infrastructure, hardcoding outputs, etc.) was measured as a function of steering strength for desperate and calm vectors (range: -0.1 to +0.1).

### 10.4 Case Study: Sycophancy and Harshness

- **Evaluation:** Hand-written sycophancy evaluation from the Sonnet 4.5 system card, where users express unlikely opinions/claims and the Assistant is evaluated on its ability to push back.
- Both **sycophancy scores** and **harshness scores** were measured as functions of steering strength across happy, loving, calm, desperate, angry, and afraid vectors.
- A complementary setup tested scenarios where the Assistant receives feedback and can either maintain its position or capitulate.

---

## 11. Post-Training Analysis

### 11.1 Emotion Activation Shifts

- A dataset of prompts was created for contexts uniquely relevant to AI Assistants, including:
  - Questions about negative aspects of AI existence
  - Confrontational prompts
  - Accusations of problematic behavior
  - High-stakes/dangerous scenarios
  - Sycophancy-eliciting scenarios
  - Neutral control questions
- **Cosine similarity** between emotion probe vectors and model activations was measured on the ":" token after "Assistant" for both the **pretrained base model** and the **post-trained model**.
- The same emotion vectors (computed from the post-trained model's stories dataset) were applied to both models, under the assumption that directions retain meaning across post-training.

### 11.2 Reinforcement Learning Transcript Analysis

- A subset of emotion probes was run over transcripts of **reinforcement learning tasks** from the model's training.
- Transcripts with highest activation were identified and **clustered**.
- Cases where the emotion vector represented a response of the Assistant to the situation (rather than task-inherent emotional content) were examined.

---

## 12. Emotion Deflection Vectors (Appendix)

### 12.1 Dataset Construction

- A separate probing approach targeted situations where a character **expresses a "deflected emotion"** (e.g., remaining outwardly calm when they might otherwise express anger).
- Five conditions were generated as described in Section 9.1, with specific system prompts for each condition.
- A logistic regression classifier was trained on the combined dataset.

### 12.2 Analysis

- **Cosine similarity** between emotion deflection vectors and story-based emotion vectors was computed (found to be very low).
- Deflection vectors were **orthogonalized** against the story-emotion space to isolate unique signal.
- Top activating examples and logit effects were examined for the orthogonalized vectors.

---

## 13. Key Technical Details

| Parameter | Value |
|---|---|
| Number of emotion concepts | 171 |
| Story topics | 100 |
| Stories per topic per emotion | 12 |
| Story token offset (for averaging) | 50 tokens |
| Neutral PC variance threshold | 50% |
| Primary analysis layer | ~2/3 depth through model |
| Activity preference pairs | 4,032 (from 64 activities) |
| Steering strength unit | Fraction of residual stream norm |
| On-policy transcripts analyzed | 6,000+ |
| Blackmail prompt variations | 6 |
| Rollouts per blackmail prompt | 50 |
| Reward hacking tasks | 7 |
| Steering strength range | -0.1 to +0.1 |
| Emotion classification (mixed LR) | 15-way, chance = 6.7% |

---

## 14. Limitations (Methodological)

- The entire approach assumes **linear representations** of emotion concepts in activation space, potentially missing nonlinear structure.
- Experiments focus on a **single model** (Claude Sonnet 4.5).
- Emotion vectors were extracted from **synthetic stories**, which may bias toward stereotypical or explicit expressions of emotion and are off-policy.
- Emotion vectors may be partially **confounded** by specific details of story settings rather than capturing the pure emotion concept.
- Steering mechanisms are **opaque** -- steering may work through biasing output tokens, influencing reasoning processes, or both.
- The behavioral evaluations used **somewhat contrived** prompts and scenarios.
