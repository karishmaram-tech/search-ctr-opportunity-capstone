# Search CTR Opportunity: Predicting Under-Captured Clicks

**Author:** Karishma Ram
**Paper:** https://karishmaram-tech.github.io/search-ctr-opportunity-capstone/
**Lane:** CTR / Engagement Opportunity Scoring (ML capstone)

## Question

Can a model identify, one month ahead, which search-visible pages will capture fewer clicks than their ranking position suggests, and can it do so better than assuming last month's under-capture simply continues (a persistence baseline)?

## Approach

- **Data:** FlyRank ML Internship warehouse (daily page performance and content dimension tables), aggregated with DuckDB to one row per page per month, February 2025 to June 2026.
- **Label:** a page is positive if its next-month click ratio (actual clicks divided by clicks expected from a monthly position-only CTR curve) is in the bottom quartile of eligible pages (at least 1,000 impressions in both months).
- **Model:** gradient boosting (scikit-learn) on percentile-ranked traffic features, engagement features and static content features.
- **Validation:** rolling-origin folds (December 2025 to May 2026); each fold trains only on pairs whose label month is on or before the fold month. Metrics: AUC, average precision, precision in the top 5%.
- **Output:** a reason-coded, anonymised review list with an observed click-gap range per page.

## Headline results

- Persistence is a strong baseline (AUC 0.78 to 0.84).
- The model beat it on AUC in 5 of 6 folds (mean +0.011) and on average precision in 5 of 6 folds (mean +0.028).
- Top-of-list precision improved in the five later folds but failed in the first fold (2025-12). This is reported in the paper.

All findings are observed associations, directional and decision-support only. No causal claims.

## Repository layout

```
work/         capstone notebook and weekly assignment notebooks
docs/         the research paper (GitHub Pages)
submission/   paper_url.txt (one line: the deployed paper URL)
```

## Reproduce

1. Request access to the dataset on Hugging Face and create a read token.
2. Set it as an environment variable: `HF_TOKEN` (never commit it).
3. `pip install duckdb pandas scikit-learn matplotlib jupyter`
4. Run `work/capstone.ipynb` top to bottom. Aggregation reads the data over `hf://` and writes local monthly files, which are git-ignored.

Random seed: 0.

## Public-safe note

No client names, domains, URLs, queries, credentials or raw exports are included. Identifiers in the paper are anonymised.

## Data credit

Built on the [FlyRank ML Internship dataset](https://flyrank.ai).
