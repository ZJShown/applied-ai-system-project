# Reliable and Explainable Music Recommender

## Title and Summary

The **Reliable and Explainable Music Recommender** retrieves songs from a small
catalog, ranks them against a listener's preferences, explains each match, and
reports a normalized confidence score. It matters because recommendation systems
should not only produce plausible results—they should also expose weak matches
and provide evidence that their behavior has been tested.

This project adds a **Reliability or Testing System** to the original recommender.
The evaluation layer measures relevance, diversity, catalog coverage,
determinism, confidence validity, regression behavior, and improvement over a
naive baseline.

### Original Modules 1–3 project

This project extends **`ai110-module3show-musicrecommendersimulation-starter`**.
The original project represented songs and listener preferences as structured
data, scored songs using genre, mood, energy, acousticness, and tempo, and
returned an explainable Top-K ranking. Its main goal was to demonstrate how a
small content-based recommender works and encourage reflection on scoring rules,
bias, and edge cases.

## Architecture Overview

The live recommendation path begins with a user taste profile and the CSV song
catalog. The catalog loader acts as a structured-data retriever, and the
recommender scores and ranks songs before producing explanations and confidence
labels. This is local structured retrieval—not LLM-based RAG.

The testing path sends those ranked results to the reliability evaluator. Human
reviewers define relevant song IDs and expected top results, automated tests
check important invariants, and the evaluator compares the recommender with a
naive first-K baseline. Humans can then review the metrics and adjust labels or
weights.

```mermaid
flowchart LR
    User([User]) -->|taste profile| Input[Profile Input]
    Catalog[(songs.csv)] --> Loader[Catalog Loader / Retriever]
    Input --> Ranker[Explainable Recommender]
    Loader --> Ranker
    Ranker -->|feature matching and ranking| Confidence[Confidence + Explanation]
    Confidence --> Output([Top-K Recommendations])
    Output --> User

    Human([Human Reviewer]) -->|defines relevance labels<br/>and expected results| Scenarios[Evaluation Scenarios]
    Scenarios --> Evaluator[Reliability Evaluator / Tester]
    Ranker -->|ranked results| Evaluator
    Baseline[Naive First-K Baseline] --> Evaluator
    Tests[Automated pytest Suite] -->|unit, edge-case,<br/>behavioral and regression checks| Evaluator
    Evaluator --> Metrics["Precision@K, confidence validity,<br/>diversity, coverage, baseline lift"]
    Metrics -->|review results and adjust<br/>weights or labels| Human

    classDef human fill:#fff3cd,stroke:#9a6700,color:#3d2b00;
    classDef data fill:#e8f1ff,stroke:#3568a8,color:#102a43;
    classDef test fill:#f3e8ff,stroke:#7c3aed,color:#2e1065;
    class User,Human human;
    class Catalog,Input,Output data;
    class Scenarios,Evaluator,Baseline,Tests,Metrics test;
```

The standalone Mermaid source is available at
[`diagrams/architecture.mmd`](diagrams/architecture.mmd).

## Project Organization

```text
.
├── data/
│   └── songs.csv                 # Demonstration catalog of 18 songs
├── diagrams/
│   └── architecture.mmd          # Mermaid architecture diagram
├── src/
│   ├── recommender.py            # Loading, scoring, ranking, confidence
│   ├── evaluation.py             # Scenarios, metrics, and reliability checks
│   └── main.py                   # Recommendation demo and evaluation report
├── tests/
│   ├── test_recommender.py       # Unit, confidence, and edge-case tests
│   ├── test_recommender_boundaries.py # Input and configuration boundaries
│   ├── test_evaluation.py        # Metric, repeatability, and regression tests
│   └── test_evaluation_edge_cases.py  # Empty-state and exact metric tests
└── requirements.txt
```

## How the System Works

Each requested signal contributes to a song's score. Genre and mood use exact,
case-insensitive matching; energy, acousticness, and tempo use Gaussian
similarity so values closer to the listener's target receive more points.

| Signal | Maximum points |
|---|---:|
| Genre | 2.0 |
| Mood | 1.0 |
| Energy | 1.5 |
| Acousticness | 1.0 |
| Tempo | 0.5 |

Confidence is calculated as:

```text
confidence = earned points / points available for supplied preferences
```

Using only supplied preferences prevents an omitted field from unfairly lowering
confidence. The output labels 80–100% as **high**, 50–79% as **medium**, and
anything below 50% as **low**. If the best result is low-confidence, the system
warns that the catalog has no strong match.

Confidence is an explainable feature-match score, not a statistically calibrated
probability that a person will enjoy the song.

## Setup Instructions

Python 3.10 or newer is recommended. No API key or external model service is
required. Clone it onto your local computer.

1. Open a terminal and enter the project directory:

   ```bash
   cd applied-ai-system-project
   ```

2. Create a virtual environment:

   ```bash
   python -m venv .venv
   ```

3. Activate it on macOS or Linux:

   ```bash
   source .venv/bin/activate
   ```

   On Windows PowerShell, use:

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

4. Install the test dependency:

   ```bash
   python -m pip install -r requirements.txt
   ```

5. Run the recommendation demo and reliability report:

   ```bash
   python -m src.main
   ```

6. Run the automated test suite:

   ```bash
   python -m pytest -q
   ```

### Adding Songs and Recommendation Cases

You can extend the catalog or add evaluation profiles without changing the core
ranking algorithm.

#### Add a new song

Open `data/songs.csv` and add a row with a unique ID. Keep `energy`, `valence`,
`danceability`, and `acousticness` between `0.0` and `1.0`, and use a positive
number for `tempo_bpm`.

```csv
id,title,artist,genre,mood,energy,tempo_bpm,valence,danceability,acousticness
19,Ocean Signals,Blue Current,ambient,peaceful,0.25,58,0.70,0.35,0.94
```

Do not repeat the header when adding the row to the existing file. The loader
validates numeric ranges and rejects duplicate song IDs. After saving the CSV,
run:

```bash
python -m src.main
python -m pytest -q
```

The catalog-loading test currently expects 18 songs, so update that expected
count in `tests/test_recommender.py` after intentionally adding songs. Also
review the regression results because a strong new match may correctly change a
profile's top recommendation.

#### Add a new listener profile and evaluation case

Open `src/evaluation.py`, find `default_scenarios()`, and add another
`EvaluationScenario` to the returned tuple:

```python
EvaluationScenario(
    name="Peaceful ambient study",
    profile=UserProfile(
        genre="ambient",
        mood="peaceful",
        energy=0.25,
        acousticness=0.90,
        tempo_bpm=60,
    ),
    relevant_song_ids=frozenset({6, 12, 19}),
    expected_top_song_id=19,
),
```

`relevant_song_ids` is the human-reviewed set used to calculate Precision@K.
`expected_top_song_id` creates a regression check for the first result; set it
to `None` while exploring a new profile, then review the output before choosing
an expected ID.

Run the application to see the new scenario in the reliability report:

```bash
python -m src.main
```

Then run the tests to check ranking invariants, confidence bounds, determinism,
and regressions:

```bash
python -m pytest -q
```

If a regression fails after adding a song, inspect the score explanation before
changing the expected result. A failure may reveal a bug, or it may show that the
new song is genuinely a better match.

## Sample Interactions

The following outputs were generated by the current implementation. Inputs are
shown as `UserProfile` values; each example displays the first three results.

### Example 1: High-energy happy pop

**Input**

```python
UserProfile(genre="pop", mood="happy", energy=0.82, tempo_bpm=120)
```

**Output**

```text
1. Sunrise City — score=4.996, confidence=100% (high)
2. Gym Hero — score=3.653, confidence=73% (medium)
3. Rooftop Lights — score=2.917, confidence=58% (medium)
```

The first result matches both requested labels and is nearly exact on energy and
tempo.

### Example 2: Chill acoustic focus

**Input**

```python
UserProfile(
    genre="lofi",
    mood="chill",
    energy=0.38,
    acousticness=0.82,
    tempo_bpm=76,
)
```

**Output**

```text
1. Library Rain — score=5.946, confidence=99% (high)
2. Midnight Coding — score=5.826, confidence=97% (high)
3. Focus Flow — score=4.955, confidence=83% (high)
```

This profile has several strong catalog matches, so no warning is displayed.

### Example 3: Unknown genre and mood

**Input**

```python
UserProfile(
    genre="unknown",
    mood="unknown",
    energy=0.55,
    acousticness=0.50,
    tempo_bpm=100,
)
```

**Output**

```text
1. Late Night Drive — score=2.500, confidence=42% (low)
2. Dust Road Home — score=2.380, confidence=40% (low)
3. Midnight Coding — score=1.961, confidence=33% (low)

Warning: Low-confidence recommendations: the catalog has no strong match for
these preferences.
```

Instead of hiding the missing categorical matches, the system falls back to
audio features and clearly identifies the result as uncertain.

## Design Decisions

- **Transparent scoring instead of a black-box model:** Every result can be
  traced to individual features. The trade-off is that hand-selected weights may
  miss complex or personal listening patterns.
- **Local CSV retrieval:** The project is reproducible, fast, and requires no
  credentials. The trade-off is a small catalog with limited genres and moods.
- **Gaussian numeric similarity:** Closeness to a target matters more than simply
  preferring high values. Sigma choices still encode human assumptions about how
  quickly similarity should decrease.
- **Deterministic ranking:** Song IDs break ties, making tests repeatable. This
  reduces novelty compared with a system that intentionally randomizes results.
- **Normalized heuristic confidence:** Confidence is easy to explain and handles
  missing optional preferences fairly. It should not be interpreted as a learned
  or calibrated probability.
- **Human-labeled evaluation scenarios:** Relevance judgments make Precision@K
  possible without collecting user behavior. Those labels are subjective and
  may reflect the evaluator's own musical assumptions.
- **First-K baseline:** This gives the ranking metrics a concrete comparison. It
  is deliberately simple and does not represent a strong production baseline.

## Testing Summary

The project currently has **50 passing automated tests**. Testing covers ranking,
configurable weights, explanations, case-insensitive matching, confidence bounds,
missing preferences, low-confidence warnings, invalid values, empty catalogs,
duplicate IDs, deterministic ties, Precision@K, diversity, repeatability, and
regression scenarios. Additional boundary tests verify valid inclusive endpoints,
reject malformed user and song values, validate scoring configuration, exercise
empty metric inputs, and confirm that failed regression expectations are reported.

The current offline report produces:

| Metric | Result |
|---|---:|
| Mean Precision@5 | 80.0% |
| Naive baseline Precision@5 | 28.0% |
| Precision lift | +52.0 percentage points |
| Mean genre diversity | 84.0% |
| Catalog coverage | 94.4% |
| Behavioral pass rate | 100.0% |
| Regression pass rate | 100.0% |

What worked well was deterministic feature scoring: it produced repeatable
rankings, clear explanations, and a large improvement over the naive baseline.
The confidence checks also correctly identified unknown genre and mood labels as
a weak-match situation.

What did not work initially was relying on a shallow ranking test. In the
original starter, `recommend()` could return CSV order and still pass because the
expected song happened to be first. Stronger tests now place the best song later
in the input and verify that ranking actually changes the order. An initial
regression label also expected `Midnight Coding` for the chill profile, but the
implemented formula correctly favored `Library Rain` because it was closer on
acousticness and tempo; reviewing that failure improved the human label.

The main limitation is that 18 synthetic songs and five human-labeled scenarios
cannot establish real listener satisfaction. The results show software and
evaluation reliability within this dataset, not real-world recommendation
quality. A production version would need a larger catalog, multiple human
raters, historical interactions, calibrated confidence, and online A/B tests.

## Reflection

This project showed that building an AI-style ranking system is only part of the
problem. Defining what “good” means, constructing representative and adversarial
tests, inspecting failures, and communicating uncertainty are equally important.
It also demonstrated that evaluation data contains human judgment: a passing
metric is meaningful only when its labels, assumptions, and limitations are made
visible.
