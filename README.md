# RAG-Based Question Answering over Scientific Papers with Hallucination Evaluation

Individual project for **IE 7374 Generative AI** (Northeastern University) by Isaac Kwarteng-Addo.

The project asks whether retrieval and prompting reduce hallucination when an open-weight language model
answers questions about recent arXiv papers. It compares three configurations over a self-collected corpus
of 14 papers and 25 questions (11 factual, 5 synthesis, 9 unanswerable "trick" questions):

| Configuration | Description |
|---|---|
| 1. Baseline | Mistral-7B-Instruct-v0.2 (4-bit), no retrieval |
| 2. RAG | Top-4 passages retrieved with MiniLM embeddings and FAISS, inserted as numbered context |
| 3. RAG + Prompting | As (2), plus instructions to quote the passage, cite its number, and abstain when evidence is missing |

Because the model runs locally with open weights, questions and documents never leave the user's machine
(or Colab session) once the models are downloaded; this is a design property, not something the experiments measure.

## Pipeline

```
arXiv API -> PDF text -> 1000-char chunks (200 overlap) -> MiniLM embeddings -> FAISS index
question -> top-4 passages -> prompt (one of three templates) -> Mistral-7B (4-bit, greedy) -> answer
answer -> abstention regex | NLI check (roberta-large-mnli) | citation check | blind correctness labels
```

## Repository layout

```
configs/default.yaml        all tunable settings (chunking, k, models, thresholds, seeds)
src/rag_eval/               library code
  collect.py                arXiv search/download and manifest handling
  chunking.py, retrieval.py cleaning, chunking, embedder interface, FAISS index
  prompts.py, llm.py        the three prompt templates; local Mistral wrapper
  pipeline.py               run a configuration over the question set
  evaluation/               abstention, nli, citations, correctness, error_analysis
  questions.py              question-set helpers (JSON extraction, overlap and quality filters)
  cli.py                    `rag-eval` command-line entry point
tests/                      pytest suite (39 tests; fake embedder and fake LLM, no GPU or downloads)
notebooks/                  original exploration notebook (outputs cleared) and a Colab runner
results/                    result JSON files (see results/README.md)
report/                     final report (ICML format, LaTeX source)
```

## Installation

Python 3.10 or newer. A CUDA GPU (a free Colab T4 is enough) is needed to generate answers with the 4-bit model.

```bash
git clone https://github.com/<YOUR-USER>/rag-hallucination-eval.git
cd rag-hallucination-eval
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
```

On Colab use `requirements-colab.txt` instead (PyTorch is preinstalled); see `notebooks/02_colab_runner.ipynb`.
Dependency versions are pinned in `requirements.txt` to the releases available on 2026-12-16. The original
experiments used whatever versions Colab provided then (not recorded), so small numerical differences are possible.

## Usage

```bash
rag-eval collect --ids-file results/corpus_manifest.json   # rebuild the corpus (or omit --ids-file to search arXiv)
rag-eval run                                               # answers for all three configurations
rag-eval run --configs rag rag_prompting                   # or a subset
rag-eval evaluate                                          # abstention, NLI and citation summaries
rag-eval ask "What does ZeroLeak do about leakage in OpenSSL?"   # live side-by-side demo
```

Use `--config path.yaml` for another configuration and `--log-level DEBUG` for more output.

Run the tests (no GPU, no model downloads):

```bash
pip install -r requirements-dev.txt && pytest
```

## Data

* Papers come from the public arXiv API; only IDs and titles are committed (`results/corpus_manifest.json`).
  Full text is excluded by `.gitignore` because the papers remain the property of their authors.
* `results/final_question_set.json` holds the 25 questions. Factual and synthesis questions were drafted by Mistral and
  reviewed by the author; trick questions were drafted with Claude and checked against the corpus by the author.

## Results (summary)

16 answerable questions, 9 trick questions. Correctness was labelled blind by a single annotator against
Mistral-drafted reference answers that were checked against the source text, so treat differences as indicative.

| Configuration | Trick questions abstained | Answerable wrongly refused | Correct / partial / wrong | Weighted correctness |
|---|---|---|---|---|
| Baseline | 9/9 (one is a fabricated expansion that matched a refusal phrase) | 4/16 | 4 / 5 / 7 | 40.6% |
| RAG | 9/9 | 0/16 | 11 / 4 / 1 | 81.3% |
| RAG + Prompting | 8/9 | 0/16 | 13 / 1 / 2 | 84.4% |

The automatic NLI hallucination check agreed with manual judgement on only 13 of 30 cases (43%), so it is reported
as a noisy screening signal rather than a ground truth. Full tables and analysis are in `report/`.

## Runtime

On a Colab T4, generating 25 answers per configuration takes a few minutes; evaluation (NLI) takes several minutes
on GPU and noticeably longer on CPU. Building the index over about 1,000 chunks takes under a minute.

## Limitations

Small question set, one annotator, one open-weight model, no head-to-head run against a hosted assistant.
The model-dependent code paths (Mistral loading, arXiv download, sentence-transformers) are not covered by the unit
tests, which use stand-ins; they were exercised in Colab during the original experiments.

## How to cite

> Kwarteng-Addo, I. (2026). *RAG-Based Question Answering over Scientific Papers with Hallucination Evaluation.*
> IE 7374 Generative AI course project, Northeastern University.

## Generative AI disclosure

Claude (Anthropic) assisted with code structure, debugging, drafting of unanswerable ("trick") questions and drafts of
report text, which the author reviewed and revised. Mistral-7B-Instruct-v0.2 is the system under study and also drafted
candidate questions and reference answers that the author reviewed. See the report's Generative AI statement.

## License

Code: MIT (see `LICENSE`). Third-party models and papers keep their own licenses.
