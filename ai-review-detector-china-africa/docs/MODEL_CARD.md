# Model card: DistilBERT review screener (research prototype)

| Item | Detail |
|---|---|
| Model | DistilBERT sequence classifier, two classes (original, computer-generated) |
| Training data | Salminen et al. (2022) fake-review corpus (40,420 reviews, English, Amazon-style product reviews); the adapted version adds 150 matched platform pairs |
| Input | English review text, truncated at 256 tokens |
| Output | P(AI-generated) from 0 to 1; decision thresholds set by the user |
| Runtime | ONNX Runtime on CPU, INT8 (about 67 MB, about 9 ms per review) |
| Intended use | Triage for human moderators; research |
| Not for | Automatic removal, authorship proof, non-English text |

## Performance

See `results/metrics.json` and `docs/METHODOLOGY.md`. Short version: 98.47% on the benchmark, 50.3% on matched platform reviews before adaptation, 80.0% after (cross-validated, one AI generator, presumed human labels).

## Caveats

Scores are not calibrated probabilities. Short reviews (under five words), emoji-heavy and non-English text are unreliable, and the demo warns about them. AI text from other generators, or heavily edited by hand, may pass undetected. Accuracy should be re-measured on local reviews before any real use. The demo's feedback buttons collect corrections for later retraining.
