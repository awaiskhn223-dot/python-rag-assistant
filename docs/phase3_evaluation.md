# Phase 3 — Evaluation Report

## Scores (20 answerable rows)
| Metric | Score |
|---|---|
| Faithfulness | 0.936 |
| Context Precision | 0.954 |
| Context Recall | 1.000 |

## Refusal Accuracy (5 unanswerable)
5/5 (100%)

## Known Limitations
- 2 soft hallucinations (g6, g16) — LLM added detail beyond chunks
- Answer Relevancy skipped — Groq n=1 limit
- 20 of 45 answerable rows evaluated (token limits)