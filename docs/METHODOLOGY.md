# Methodology

## Phase 1a: benchmark models

Data: the Salminen et al. (2022) fake-review corpus, 40,432 raw rows. After 12 duplicates were removed, 40,420 reviews remained (20,215 original, 20,205 computer-generated). The split was 80/10/10, stratified, with seed 42.

Five classifiers were compared: logistic regression, random forest, linear SVM, DistilBERT and RoBERTa. Transformer fine-tuning used learning rate 2e-5, three epochs, batch size 16 and a maximum length of 256 tokens.

| Model | Accuracy |
|---|---|
| Random forest | 90.57% |
| Logistic regression | 93.37% |
| Linear SVM | 94.53% |
| RoBERTa | 98.02% (AUC 0.9988) |
| DistilBERT | 98.47% (AUC 0.9989) |

The published RoBERTa result on the same corpus is 96.64%, and human judges reached about 55% (both from Salminen et al., 2022).

## Phase 1b: platform test set

Real reviews were copied by hand in December 2026 from product pages on AliExpress, Jumia and Kilimall. No scraper or bot was used. From 400 collected reviews, 32 exact duplicates, reviews under five words and reviews dominated by emoji or non-English text were removed (319 left). A sample of 150 was drawn to balance star ratings within each platform, with at most seven reviews per product (AliExpress 55, Jumia 55, Kilimall 40). Three reviews that read as machine-written were replaced.

Each real review was paired with one AI-generated review matched on platform, product category, star rating and approximate length (mean 19.5 against 20.5 words). The AI reviews were written with Claude Sonnet 5.5 on 17 December 2026, prompted to imitate an ordinary shopper. Jumia reviews in the collected data join a short title and a body with a comma, and the AI reviews for that platform copy the format. The 150 AI reviews are in `data/ai_reviews_sample.csv`. The real reviews are not published.

## Phase 1c: adaptation by cross-validation

The 150 pairs were split into five groups of 30 pairs. In each round the benchmark-trained DistilBERT was fine-tuned on 120 pairs (240 reviews, each repeated three times) plus 1,000 reviews drawn from the original corpus (500 per class) to limit forgetting, then scored on the 30 held-out pairs. Settings: learning rate 2e-5, three epochs, batch size 16, maximum length 256, weight decay 0.01, linear schedule with 6% warm-up. Every review was scored by a model that had seen neither it nor its partner. See `scripts/retrain_cv.py`.

| Metric (threshold 0.5) | Baseline | Adapted |
|---|---|---|
| Accuracy | 50.3% | 80.0% |
| AI reviews detected | 9.3% (14/150) | 84.7% (127/150) |
| Real reviews passed | 91.3% (137/150) | 75.3% (113/150) |
| AUC | not computed | 0.861 |

Bootstrap 95% intervals (resampling pairs): accuracy 76.0% to 84.3%, AI detected 78.7% to 90.0%, false positive rate 18.0% to 32.0%, AUC 0.821 to 0.900. Fold accuracy ranged from 73.3% to 85.0%.

Thresholds: at 0.99, 74.0% of AI reviews were detected and 14.0% of real reviews flagged. At 0.999, 56.7% and 10.0%.

## Deployment path

`scripts/export_onnx.py` converts the checkpoint to ONNX and INT8. On a CPU laptop the INT8 model scored about 112 reviews per second and gave the same label as the full-precision model on 99.7% of 1,000 reviews. `scripts/train_final.py` trains one model on all 150 pairs for the demo. Its accuracy cannot be measured on the same pairs, so use `scripts/retrain_cv.py` for any accuracy claim and fresh reviews from a different AI generator for an independent test.
