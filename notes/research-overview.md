# Research Overview: Closing the Accuracy-Faithfulness Gap in LLM Explanations

---

## Core Problem

State-of-the-art models achieve **78% answer accuracy** but only **43% explanation sufficiency**. Models arrive at correct answers for reasons not reflected in their generated rationales (post-hoc rationalization). This undermines trust, safety, and auditability.

**Key distinction:** Plausibility (human-convincingness) != Faithfulness (causal fidelity).

## Faithfulness Metrics

| Metric | What it measures | Desired Signal |
|---|---|---|
| **Sufficiency** | Is the rationale alone enough for the prediction? | Near 0 (low confidence drop) |
| **Comprehensiveness** | Do highlighted tokens causally matter? | Large positive (high confidence drop) |
| **AOPC (Deletion)** | Global impact of removing important tokens | Higher = better |
| **Insertion/Deletion Curves** | Fidelity dynamics across perturbation steps | Steep curves |
| **Simulatability** | Can a surrogate replicate the model's decision from the rationale? | High accuracy |

## Canonical Baselines

| Work | Year | Why use it |
|---|---|---|
| **ERASER** benchmark | 2020 | Core evaluation backbone (Sufficiency, Comprehensiveness, AOPC) |
| **Rationalizing Neural Predictions** | 2016 | Classic discrete rationale architecture (Generator-Encoder + REINFORCE) |
| **FRESH** (Faithful Rationalize by Construction) | 2020 | 3-stage pipeline; faithful by design; lower variance |
| **Towards Faithfully Interpretable NLP Systems** | 2020 | Evaluation taxonomy distinguishing plausibility from faithfulness |
| **Language Models Don't Always Say What They Think** | 2023 | Demonstrates CoT is often post-hoc rationalization |
| **Measuring Faithfulness in CoT Reasoning** | 2023 | Discovers inverse scaling of faithfulness in larger models |
| **Distilling Step-by-Step!** | 2023 | Multi-task rationale distillation baseline |

## Methods That Move the Needle

| Method | Mechanism | Benefit |
|---|---|---|
| **FRESH** | Support Model -> Extractor -> Predictor | Faithful by construction |
| **Rationale Distillation** | Multi-task on teacher labels + rationales | Data efficiency, accuracy |
| **MiPS Verifier** | Step-wise correctness via Monte Carlo sampling | Process faithfulness |
| **PNS Pruning** | Causal necessity/sufficiency to remove redundant steps | Concise faithful explanations |
| **EC-finetuning** | Explanation-consistency loss | Reliability across related inputs |

## Failure Modes to Guard Against

- **Post-hoc Storytelling:** Model uses heuristics, then generates convincing justification
- **Shortcut Learning:** Exploits spurious correlations, fabricates plausible reasoning
- **Inverse Scaling:** Larger models = less faithful reasoning (answers decouple from CoT)

## Post-hoc Methods: Don't Trust Blindly

- **Attention weights** - low correlation with actual feature importance, adversarially manipulable
- **Saliency/Gradients** - can be independent of learned weights (edge detectors)
- **LIME/SHAP** - OOD perturbations cause unstable explanations

## Datasets for Evaluation

| Dataset | Task | Explanation Type |
|---|---|---|
| **ERASER** | Multi-task (NLI, QA, Sentiment) | Extractive + free-form |
| **e-SNLI** | NLI | Free-form natural language |
| **FEVER** | Fact verification | Extractive Wikipedia sentences |
| **HotpotQA** | Multi-hop QA | Extractive supporting facts |
| **SciFact** | Scientific claim verification | Extractive scientific rationales |

## Advanced Causal Evaluation

- **Causal Scrubbing** - systematic ablation to test hypotheses
- **Activation Patching** - isolate computational paths causally responsible
- **DiCE** - diverse counterfactual explanations
- **Input Reduction** - iterative removal to test robustness
- **Causal Diagnosticity** - evaluate the faithfulness metrics themselves

## Research Gaps -> Thesis Opportunities

1. **CoT unfaithfulness in LLMs** -> MiPS verifiers + PNS pruning. Target: +10-15 pts sufficiency
2. **Scalable faithfulness evaluation** -> Automate counterfactual tests + verifier scoring
3. **Faithful-by-construction for LLMs** -> Fine-tuning objective: prediction loss + faithfulness regularization
4. **Cross-domain generalization** -> Evaluate on multi-hop (HotpotQA) + scientific (SciFact)

## Experimental Plan

1. Reproduce the gap on ERASER using RoBERTa + post-hoc extraction
2. Implement FRESH pipeline as faithful-by-construction baseline
3. Establish LLM CoT baseline + run 3 intervention tests (early answering, adding mistakes, filler tokens)
4. Novel method: teacher CoTs -> PNS prune -> MiPS verify -> multitask fine-tune with faithfulness loss
5. Evaluate: 3 perturbation metrics + 2 causal tests + simulatability

## Success Criteria

- **+10-15 points** in sufficiency/comprehensiveness and AOPC
- **Accuracy parity** within +/-2 points
- **Pass 2+ mechanistic/counterfactual tests** confirming explanations causally control outputs

## Key References

1. ERASER benchmark - https://aclanthology.org/2020.acl-main.408.pdf
2. Faithful Model Explanation Survey - https://direct.mit.edu/coli/article/50/2/657/119158
3. Faithfully Interpretable NLP - https://arxiv.org/abs/2004.03685
4. Measuring Faithfulness in CoT - https://arxiv.org/abs/2307.13702
5. Rationalizing Neural Predictions - https://arxiv.org/abs/1606.04155
6. FRESH - https://aclanthology.org/2020.acl-main.409.pdf
7. Unfaithful Explanations in CoT - https://arxiv.org/abs/2305.04388
8. Distilling Step-by-Step - https://arxiv.org/abs/2305.02301
9. Attention is not Explanation - https://arxiv.org/abs/1902.10186
10. Sanity Checks for Saliency Maps - https://papers.neurips.cc/paper/8160
11. Causal Sufficiency and Necessity for CoT - https://arxiv.org/html/2506.09853v3
12. MiPS Verifier - https://aclanthology.org/2024.findings-emnlp.429.pdf
13. EC-finetuning - https://arxiv.org/abs/2401.13986
14. Causal Scrubbing - https://www.alignmentforum.org/posts/JvZhhzycHu2Yd57RN
15. DiCE - https://github.com/interpretml/DiCE
16. Causal Lens for Faithfulness Metrics - https://aclanthology.org/2025.emnlp-main.1496.pdf

## 2026 Update

_Added 2026-04-10_

### New findings since the original survey

- **Normalized AOPC (NAOPC) fixes misleading cross-model faithfulness comparisons.** Edin et al. (ACL 2025) show that raw AOPC (and by extension raw sufficiency/comprehensiveness) is sensitive to model-specific scaling, making cross-model comparisons unreliable. They propose normalizing AOPC by model-specific upper and lower bounds, which "radically changes" prior conclusions. This directly affects how we report ERASER results across architectures. ([Edin et al., ACL 2025](https://aclanthology.org/2025.acl-long.86/))

- **CC-SHAP: faithfulness tests actually measure self-consistency, not faithfulness.** Parcalabescu & Frank (ACL 2024) argue that all current "faithfulness" tests (counterfactual edits, biasing features, corrupting CoT, etc.) only measure output-level self-consistency, not true alignment with internal reasoning. They propose CC-SHAP, which compares Shapley-value input contributions for answer prediction vs. explanation generation -- a step closer to internals than surface-level tests. Chat/instruction-tuned LLMs show higher self-consistency than base models. ([Parcalabescu & Frank, ACL 2024](https://aclanthology.org/2024.acl-long.329.pdf))

- **Training LLMs on pseudo-faithful self-explanations improves faithfulness and generalizes across styles.** Doi et al. (IJCNLP-AACL 2025 SRW) construct pseudo-faithful explanations using erasure-based attribution, then continual-train instruction-tuned Llama-2 models. Training improves faithfulness by 0.09--0.29 points across attribution, redaction, and counterfactual explanation styles. Crucially, improvements generalize across explanation styles (e.g., training on attribution improves counterfactual faithfulness) and partially generalize to unseen tasks. ([Doi et al., IJCNLP-AACL 2025](https://aclanthology.org/2025.ijcnlp-srw.17/))

- **RAFT: Reasoning-Aware Fine-Tuning distils reasoning signals without inference overhead.** RAFT (under review, ICLR 2026) introduces a reasoning-discriminative loss that contrasts positive and negative reasoning traces from a teacher model. The loss L = L_SFT + beta * L_reasoning_disc guides the student to prefer valid reasoning internally, without generating reasoning at inference. RAFT outperforms SFT and CoT-FT across visual reasoning, medical VQA, and CommonsenseQA, while maintaining SFT-level token efficiency. The reasoning-discriminative loss is conceptually parallel to our sufficiency/comprehensiveness regularizers. ([RAFT, ICLR 2026 submission](https://openreview.net/pdf/41e6568d42b7dc732683b128229b592800b947a4.pdf))

- **Causal Diagnosticity benchmarks faithfulness metrics; CC-SHAP wins.** Zaman & Srivastava (EMNLP 2025) use model editing to create faithful/unfaithful explanation pairs and test how well metrics distinguish them. CC-SHAP significantly outperforms other metrics, but all metrics still have substantial room for improvement. They recommend diagnosticity-first approaches and contrastive methods that avoid OOD perturbations. ([Zaman & Srivastava, EMNLP 2025](https://arxiv.org/html/2502.18848v1))

- **Gumbel-Softmax for learnable mask selection in LLMs is maturing.** PATCH (2025) demonstrates end-to-end learnable tile-level sparsity masks for LLMs using Gumbel-Softmax, with progressive temperature annealing. While targeting pruning (not rationale extraction), the technique of learning binary masks over weight/token subsets via Gumbel-Softmax while keeping model weights frozen is directly transferable to our differentiable rationale extractor design. ([PATCH, arXiv 2025](https://arxiv.org/html/2509.23410v3))

- **Probabilities matter for faithfulness of free-text explanations.** Siegel et al. (ACL 2024 Short) show that binary counterfactual edit tests for faithfulness lose information; continuous probability-based alternatives are more diagnostic. This was empirically confirmed across multiple metrics and tasks by the Causal Diagnosticity work. ([Siegel et al., ACL 2024](https://doi.org/10.18653/v1/2024.acl-short.49))

### Implications for our loss design

Our planned loss is:
L = L_pred + lambda_s * L_suff + lambda_c * L_comp + lambda_r * L_sparsity + lambda_k * L_contiguity

- **Validated: multi-objective training-time faithfulness regularization is the right direction.** Both Doi et al. (2025) and RAFT (2026) confirm that training-time interventions improve faithfulness -- and that the improvements generalize beyond the specific training signal. Our approach of directly optimizing sufficiency and comprehensiveness during training is well-motivated.

- **Consider adding a reasoning-discriminative term.** RAFT's contrastive loss between positive and negative reasoning traces is complementary to our perturbation-based losses. A term like L_disc = -log sigma(score(x, r+) - score(x, r-)) could be added for free-text explanation settings.

- **Use Normalized AOPC (NAOPC) for evaluation.** Raw AOPC/sufficiency/comprehensiveness scores are not comparable across models. We must normalize by model-specific bounds when comparing our method against baselines. Code available at github.com/JoakimEdin/naopc.

- **Report CC-SHAP alongside perturbation metrics.** CC-SHAP provides a complementary, non-perturbation-based faithfulness signal that avoids OOD input issues inherent in token-removal metrics.

- **Gumbel-Softmax rationale extraction is feasible.** PATCH's success with learnable Gumbel-Softmax masks on LLMs (up to 8B params) validates our planned differentiable rationale extractor architecture. Temperature annealing schedule from PATCH (progressive decrease) is a tested recipe.

- **No new ERASER benchmark results found from 2025-2026.** The ERASER benchmark remains under-revisited with modern architectures, confirming our thesis novelty claim.

### New papers identified

| # | Title | Year | URL | Downloaded? |
|---|---|---|---|---|
| 17 | Normalized AOPC: Fixing Misleading Faithfulness Metrics for Feature Attributions Explainability (Edin et al.) | 2025 | https://aclanthology.org/2025.acl-long.86/ | no |
| 18 | On Measuring Faithfulness or Self-consistency of Natural Language Explanations (Parcalabescu & Frank) | 2024 | https://aclanthology.org/2024.acl-long.329.pdf | no |
| 19 | Investigating Training and Generalization in Faithful Self-Explanations of LLMs (Doi et al.) | 2025 | https://aclanthology.org/2025.ijcnlp-srw.17/ | no |
| 20 | RAFT: Reasoning-Aware Fine-Tuning (Anonymous, ICLR 2026 submission) | 2026 | https://openreview.net/pdf/41e6568d42b7dc732683b128229b592800b947a4.pdf | no |
| 21 | A Causal Lens for Evaluating Faithfulness Metrics (Zaman & Srivastava) | 2025 | https://aclanthology.org/2025.emnlp-main.1496.pdf | no |
| 22 | PATCH: Learnable Tile-Level Hybrid Sparsity for LLMs | 2025 | https://arxiv.org/html/2509.23410v3 | no |
| 23 | The Probabilities Also Matter: A More Faithful Metric for Free-Text Explanations (Siegel et al.) | 2024 | https://doi.org/10.18653/v1/2024.acl-short.49 | no |
