# Limitations and ethics

## Limitations

- **One AI generator.** All 150 AI reviews in the platform test were written by one language model with one prompt. The adapted classifier may partly recognise that style and not AI text in general. Cross-validation by pair stops leakage between partners but not this style effect.
- **Presumed human labels.** The real reviews were posted mostly in 2026, when AI-written reviews already circulated. Authorship cannot be confirmed from outside the platforms, so some "human" reviews may be AI-written.
- **Selection.** Three real reviews that appeared machine-written were replaced. This may have lowered the measured false positive rate.
- **Small sample.** 150 pairs, English only, mainly clothing, shoes and bags. Fold accuracy ranged from 73% to 85%.
- **False flags.** About one in four genuine reviews was flagged at the default threshold. A stricter threshold reduces this but misses more AI reviews.
- **No other languages.** French, Swahili and Chinese reviews were not tested. The DistilBERT model is English only.
- **Benchmark age.** The Salminen corpus contains AI text from an earlier generation of language models (stated in Salminen et al., 2022; check the paper for the exact generators).

## Intended and out-of-scope use

Intended: ranking reviews for a human moderator, research and teaching.

Out of scope: automatic deletion or penalties, evidence of authorship in disputes, other languages, and review categories far from clothing, shoes and bags.

## Data and ethics

- Real platform reviews were collected manually and are not redistributed, to respect platform terms and the reviewers.
- The Salminen et al. dataset is not redistributed; obtain it from its original source.
- No survey data or respondent information is in this repository.
- The demo can save reviews you type and your labels to a local `feedback.csv`. Do not enter personal data. The file is excluded by `.gitignore`.
- A detector that wrongly flags genuine customers can harm them and the platform. Keep a person in the decision.

## Surface style

The AI reviews were cleaner than the genuine reviews on surface cues (punctuation, emoji, capitalisation, non-ASCII characters). A surface-feature baseline reached 78.7% accuracy against 80.0% for the fine-tuned model, and removing surface style lowered the fine-tuned model to 73.3%. The results describe how well one generator's output separates from these genuine reviews. They need validation with other generators and style-matched samples.
