# Detecting AI-generated reviews in China–Africa cross-border e-commerce

Code and documentation for the Phase 1 detector in my MBA thesis, *Detecting AI-Generated Reviews and Their Impact on Consumer Trust and Purchase Intention: Evidence from China–Africa Cross-Border E-Commerce* (North China University of Technology, Beijing).

The repository holds a CPU scoring toolkit (ONNX, INT8), a triage script, a Streamlit demo, and the scripts used to test how well a benchmark-trained detector carries over to reviews from AliExpress, Jumia and Kilimall.

This is a research prototype, not a production system. Read [docs/LIMITATIONS_AND_ETHICS.md](docs/LIMITATIONS_AND_ETHICS.md) before using any number below.

## Main results

| Test | Accuracy | AI reviews detected | Real reviews passed |
|---|---|---|---|
| Benchmark (Salminen et al., 2022 corpus), DistilBERT | 98.47% (AUC 0.999) | n/a | n/a |
| 150 matched platform pairs, benchmark-trained model | 50.3% | 9.3% | 91.3% |
| Same pairs, after fine-tuning on local pairs (5-fold cross-validation) | 80.0% (AUC 0.861) | 84.7% | 75.3% |

By platform after adaptation: AliExpress 73.6%, Jumia 80.9%, Kilimall 87.5% accuracy. About one in four genuine reviews was wrongly flagged at the default threshold. All AI reviews in the platform test come from one language model, and the human labels are presumed. Full figures are in [results/metrics.json](results/metrics.json) and [results/figures](results/figures).

![Baseline and adapted performance](results/figures/fig_bars.png)

## What is in the repository

| Path | Contents |
|---|---|
| `review_detector/` | `AIReviewDetector` class: ONNX Runtime + `tokenizers`, no PyTorch needed |
| `scripts/export_onnx.py` | Converts a fine-tuned Hugging Face model to ONNX and INT8 |
| `scripts/benchmark.py` | Speed and size of FP32 against INT8 |
| `scripts/evaluate_china_africa.py` | Confusion matrix and report on a labelled CSV |
| `scripts/retrain_cv.py` | Five-fold cross-validated adaptation test, folds formed by review pair |
| `scripts/train_final.py` | Trains and saves the final adapted model |
| `scripts/score_reviews.py` | Batch triage into publish, human review and priority check |
| `app/demo_app.py` | Streamlit demo: score one review, screen a batch, word-level explanation, feedback file |
| `data/ai_reviews_sample.csv` | The 150 AI-generated reviews used in the platform test |
| `docs/` | Model card, methodology, limitations and ethics, abstract |
| `tests/` | Plumbing tests with a synthetic model |

## Quick start

```bash
git clone <this repository>
cd ai-review-detector-china-africa
pip install -e ".[demo,test]"   # tested with tokenizers 0.23; 1.0 changed the API, so it is pinned below 1.0
python tests/test_plumbing.py
```

The trained weights are not in the repository. To build them you need the Salminen et al. fake-review dataset, which I do not redistribute (see [data/README.md](data/README.md)), and a fine-tuned DistilBERT checkpoint:

```bash
pip install -e ".[train]"
python scripts/export_onnx.py --hf-dir <checkpoint> --out model_dir --ai-index 1 --max-length 256
python scripts/benchmark.py model_dir reviews.csv
streamlit run app/demo_app.py -- --baseline-dir model_dir
```

`--ai-index` must be the output position that means AI-generated, as encoded in training. Check it on a few known examples before trusting any output.

## Measured on a CPU laptop (INT8)

About 112 reviews per second (9 ms per review), 67 MB model, same label as the full-precision model on 99.7% of 1,000 test reviews.

## Intended use

Ranking reviews for a human moderator. It should not delete or penalise reviews automatically, because roughly a quarter of genuine reviews were flagged in the platform test.

## Citation

See [CITATION.cff](CITATION.cff). The thesis is not yet public; a link will be added if and when it is.

## Licence

Code: MIT. The AI-generated sample reviews in `data/` are released under the same licence. The Salminen et al. dataset and the platform reviews belong to their original owners and are not included.

## Surface-style control (added 27 Dec 2026)

A possible confound is that the fine-tuned model separates the classes by punctuation and similar cues instead of wording. In the test set, emoji occur in 15 of 150 genuine reviews and 1 of 150 AI reviews, non-ASCII characters in 22 and 1, and sentence-final punctuation in 45 and 97. The control below uses the same five pair-grouped folds.

| Model | Accuracy | AUC |
|---|---|---|
| Fine-tuned DistilBERT, raw text | 80.0% | 0.861 |
| Fine-tuned DistilBERT, style stripped | 73.3% | 0.808 |
| Logistic regression, 13 surface features | 78.7% | 0.809 |
| Logistic regression, punctuation and emoji counts only | 63.3% | 0.704 |
| Surface features plus the fine-tuned score | 85.3% | 0.897 |

"Style stripped" means lowercase text with no punctuation, digits, emoji or non-ASCII characters, in both training and test data (`--normalize-style`). On the 48 pairs matched on ending punctuation and initial capital, with no emoji, non-ASCII characters or exclamation marks, the fine-tuned model scored 76.0% (AUC 0.806) and the surface model's AUC fell to 0.562.

About seven points of the raw accuracy depended on surface style. The remainder may still reflect the habits of the single generator that wrote the AI reviews, so it is not evidence of general AI-text detection.

Reproduce: `python scripts/stylometric_baseline.py cv_predictions.csv` and `python scripts/retrain_cv.py ... --normalize-style`.
