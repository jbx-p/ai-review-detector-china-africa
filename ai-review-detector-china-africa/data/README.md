# Data

| File | Contents | Redistributed here |
|---|---|---|
| `ai_reviews_sample.csv` | 150 AI-generated reviews (id, platform, rating, text, source tool) written for the platform test | Yes |
| Salminen et al. (2022) fake-review corpus | 40,432 raw rows, English | No. Obtain it from the authors' original release and check its licence |
| Real platform reviews (AliExpress, Jumia, Kilimall) | 150 reviews used in the test | No. Copied by hand from public pages; the texts belong to the reviewers and platforms |
| Survey responses | Phase 2 of the thesis | No |

To rebuild the platform test, collect your own reviews by hand, save them as a CSV with columns `text,label` (`human` or `ai`), humans first and the matching AI reviews in the same order, and run `scripts/retrain_cv.py`.
