# Initial Experiment Assessment

## What was done

Small experimental study on the ERASER benchmark comparing a standard post-hoc rationale method against a simple rationale-aware training setup. Evaluated with sufficiency and comprehensiveness. The rationale-aware approach produced more faithful explanations and reduced the gap between predictive performance and explanation quality while maintaining strong task accuracy.

## Why this is a strong start

- ERASER is the correct benchmark — standard for rationale faithfulness, not revisited with modern methods since 2020
- Post-hoc vs rationale-aware training comparison is a gap in the literature — no systematic study exists on ERASER with current architectures
- Using sufficiency/comprehensiveness (not just accuracy or plausibility) is the right evaluation lens
- The ERASER paper itself calls faithfulness measurement "ripe for additional research"

## Literature context

- The accuracy-faithfulness gap is well-documented but not closed (multiple 2024-2025 papers confirm)
- Most recent work focuses on LLM self-explanations at inference time, not training-time interventions
- No existing work applies rationale-aware training objectives across the full ERASER suite with modern transformers

## What would beneficial to the thesis

1. **Novel training objective** — introduce a faithfulness loss term (prediction loss + sufficiency regularization)
2. **Modern architectures** — use RoBERTa or DeBERTa instead of original ERASER's early BERT-era baselines
3. **Multiple ERASER datasets** — generalize across NLI, QA, Sentiment (not just one task)
4. **Causal validation** — add intervention tests (early answering, input reduction) beyond sufficiency/comprehensiveness
5. **Accuracy parity** — show faithfulness gain doesn't cost >2pt accuracy

## New papers to track (2024-2025)

| Paper | Year | Key finding |
|---|---|---|
| Faithfulness vs. Plausibility (arxiv 2402.04614) | 2024 | RLHF optimizes plausibility, can hurt faithfulness |
| Are self-explanations from LLMs faithful? (ACL Findings 2024) | 2024 | Faithfulness is explanation-, model-, and task-dependent |
| FaithLM (arxiv 2402.04678) | 2024 | Model-agnostic inference-time faithfulness framework |
| Walk the Talk? (ICLR 2025 Spotlight) | 2025 | Concept-level counterfactual faithfulness metric; LLM explanations hide bias |
| Towards Transparent Reasoning (arxiv 2510.24236) | 2025 | Accuracy gains can mask less transparent reasoning; prompting is strongest inference-time lever |

## Conclusion

The initial experiment validates the core premise. The thesis contribution should be the **training method that closes the gap**, not just measuring it.
