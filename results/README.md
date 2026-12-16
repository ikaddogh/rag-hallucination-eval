# Results folder

Final result files from the Colab experiments are **not generated in this sandbox**; copy them here from
`GenAI_Project/` on Google Drive and commit them so the numbers in the report can be audited:

| File | Produced by |
|------|-------------|
| `final_question_set.json` | question-set construction (25 questions) |
| `baseline_answers.json`, `rag_answers.json`, `rag_improved_answers.json` | `rag-eval run` |
| `nli_results.json` | NLI hallucination check |
| `manual_review.json` | manual validation of 30 judgments |
| `correctness_scores.json` | blind correctness labels (human annotator) |
| `corpus_manifest.json` | arXiv IDs and titles of the 14 papers |

`corpus.json` (full paper text) is deliberately excluded by `.gitignore` because the papers are copyrighted.
