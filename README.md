# Reliable Music Recommender

This project extends a small content-based music recommender with a **reliability
and testing system**. It does not only produce recommendations; it also measures
whether those recommendations remain relevant, diverse, deterministic, and safe
on unusual inputs.

## What is new?

The original project ranked songs with a hand-written scoring formula. This
version keeps that explainable approach and adds:

- configurable scoring weights;
- automated evaluation scenarios with expected relevant songs;
- Precision@K, genre/mood match rate, diversity, and catalog coverage metrics;
- behavioral checks for invalid inputs, empty catalogs, ties, and determinism;
- regression tests that catch accidental ranking changes;
- normalized confidence scores, labels, and low-confidence warnings;
- comparison against a naive first-K recommendation baseline;
- a command-line evaluation report suitable for a demo or project submission.

## Project structure

```text
.
├── data/songs.csv             # Small demonstration catalog
├── src/
│   ├── recommender.py         # Ranking and explanations
│   ├── evaluation.py          # Metrics and reliability checks
│   └── main.py                # CLI demo and evaluation report
└── tests/
    ├── test_recommender.py    # Unit and edge-case tests
    └── test_evaluation.py     # Metric and regression tests
```

## Setup and run

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.main
pytest
```

No model API or secret key is required.

## How recommendation works

Each song receives points for matching the requested genre and mood, plus
Gaussian similarity scores for energy, acousticness, and tempo. The formula is
deliberately transparent: every recommendation includes a score breakdown.

The default maximum score is 6.0:

| Signal | Maximum points |
|---|---:|
| Genre | 2.0 |
| Mood | 1.0 |
| Energy | 1.5 |
| Acousticness | 1.0 |
| Tempo | 0.5 |

## What the reliability report measures

- **Precision@K:** percentage of returned songs marked relevant for a scenario.
- **Genre/mood match rate:** how often results match explicit categorical tastes.
- **Genre diversity:** number of unique genres divided by list length.
- **Catalog coverage:** percentage of the catalog recommended across all scenarios.
- **Behavioral checks:** invariants such as correct result count, descending scores,
  unique results, deterministic output, and valid score ranges.
- **Regression checks:** known profiles must keep their expected first result.
- **Confidence:** earned points divided by the points available for the supplied
  preferences, labeled low, medium, or high.
- **Baseline lift:** improvement in Precision@K over returning the first K catalog
  rows without ranking them.

### Confidence interpretation

Confidence is normalized using only fields the user provides. For example, if a
user provides only genre and mood, the denominator is 3.0 rather than the full
6.0. This prevents missing optional preferences from lowering confidence.

| Confidence | Label | Behavior |
|---|---|---|
| 80–100% | High | Strong feature match |
| 50–79% | Medium | Useful but imperfect match |
| Below 50% | Low | Display a warning when even the best result is weak |

The confidence value is a feature-match score, **not** a statistically calibrated
probability that a listener will like a song.

This is an offline evaluation with a deliberately small, human-labeled dataset.
Its metrics demonstrate engineering reliability, but they do not prove that real
listeners will enjoy the results. A production system should supplement this
with a larger catalog, user feedback, and online A/B testing.
