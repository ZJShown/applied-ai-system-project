"""Offline metrics and behavioral checks for recommender reliability."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import Sequence

from .recommender import Recommendation, Recommender, UserProfile, recommendation_ids


@dataclass(frozen=True)
class EvaluationScenario:
    name: str
    profile: UserProfile
    relevant_song_ids: frozenset[int]
    expected_top_song_id: int | None = None


@dataclass(frozen=True)
class ScenarioResult:
    name: str
    precision_at_k: float
    baseline_precision_at_k: float
    genre_match_rate: float | None
    mood_match_rate: float | None
    genre_diversity: float
    checks_passed: int
    checks_total: int
    top_song_id: int | None
    regression_passed: bool | None


@dataclass(frozen=True)
class EvaluationReport:
    scenarios: tuple[ScenarioResult, ...]
    mean_precision_at_k: float
    mean_baseline_precision_at_k: float
    precision_lift: float
    mean_genre_diversity: float
    catalog_coverage: float
    behavioral_pass_rate: float
    regression_pass_rate: float


def precision_at_k(results: Sequence[Recommendation], relevant_ids: set[int] | frozenset[int]) -> float:
    if not results:
        return 0.0
    hits = sum(result.song.id in relevant_ids for result in results)
    return hits / len(results)


def categorical_match_rate(
    results: Sequence[Recommendation], attribute: str, expected: str | None
) -> float | None:
    if expected is None:
        return None
    if not results:
        return 0.0
    matches = sum(
        getattr(result.song, attribute).casefold() == expected.casefold()
        for result in results
    )
    return matches / len(results)


def genre_diversity(results: Sequence[Recommendation]) -> float:
    if not results:
        return 0.0
    return len({result.song.genre.casefold() for result in results}) / len(results)


def _behavioral_checks(
    recommender: Recommender,
    profile: UserProfile,
    results: Sequence[Recommendation],
    k: int,
) -> tuple[int, int]:
    repeated = recommender.recommend(profile, k)
    checks = (
        len(results) == min(k, len(recommender.songs)),
        all(results[i].score >= results[i + 1].score for i in range(len(results) - 1)),
        len(recommendation_ids(results)) == len(set(recommendation_ids(results))),
        recommendation_ids(results) == recommendation_ids(repeated),
        all(0.0 <= item.score <= recommender.config.maximum_score for item in results),
        all(0.0 <= item.confidence <= 1.0 for item in results),
    )
    return sum(checks), len(checks)


def evaluate(
    recommender: Recommender,
    scenarios: Sequence[EvaluationScenario],
    k: int = 5,
) -> EvaluationReport:
    if not scenarios:
        raise ValueError("at least one evaluation scenario is required")
    if k <= 0:
        raise ValueError("k must be positive")

    scenario_results: list[ScenarioResult] = []
    recommended_ids: set[int] = set()
    regressions: list[bool] = []
    baseline_precisions: list[float] = []

    for scenario in scenarios:
        results = recommender.recommend(scenario.profile, k)
        # A deliberately naive baseline returns catalog rows without ranking.
        baseline_results = [
            recommender.score(scenario.profile, song)
            for song in recommender.songs[: min(k, len(recommender.songs))]
        ]
        baseline_precision = precision_at_k(
            baseline_results, scenario.relevant_song_ids
        )
        baseline_precisions.append(baseline_precision)
        recommended_ids.update(recommendation_ids(results))
        passed, total = _behavioral_checks(recommender, scenario.profile, results, k)
        top_id = results[0].song.id if results else None
        regression = (
            top_id == scenario.expected_top_song_id
            if scenario.expected_top_song_id is not None
            else None
        )
        if regression is not None:
            regressions.append(regression)

        scenario_results.append(
            ScenarioResult(
                name=scenario.name,
                precision_at_k=precision_at_k(results, scenario.relevant_song_ids),
                baseline_precision_at_k=baseline_precision,
                genre_match_rate=categorical_match_rate(
                    results, "genre", scenario.profile.genre
                ),
                mood_match_rate=categorical_match_rate(
                    results, "mood", scenario.profile.mood
                ),
                genre_diversity=genre_diversity(results),
                checks_passed=passed,
                checks_total=total,
                top_song_id=top_id,
                regression_passed=regression,
            )
        )

    checks_passed = sum(result.checks_passed for result in scenario_results)
    checks_total = sum(result.checks_total for result in scenario_results)
    mean_precision = mean(result.precision_at_k for result in scenario_results)
    mean_baseline_precision = mean(baseline_precisions)
    return EvaluationReport(
        scenarios=tuple(scenario_results),
        mean_precision_at_k=mean_precision,
        mean_baseline_precision_at_k=mean_baseline_precision,
        precision_lift=mean_precision - mean_baseline_precision,
        mean_genre_diversity=mean(result.genre_diversity for result in scenario_results),
        catalog_coverage=(
            len(recommended_ids) / len(recommender.songs) if recommender.songs else 0.0
        ),
        behavioral_pass_rate=checks_passed / checks_total,
        regression_pass_rate=mean(regressions) if regressions else 1.0,
    )


def default_scenarios() -> tuple[EvaluationScenario, ...]:
    """Human-labeled offline cases for the bundled 18-song catalog."""
    return (
        EvaluationScenario(
            "High-energy happy pop",
            UserProfile(genre="pop", mood="happy", energy=0.82, tempo_bpm=120),
            frozenset({1, 5, 10, 17}),
            expected_top_song_id=1,
        ),
        EvaluationScenario(
            "Chill acoustic focus",
            UserProfile(
                genre="lofi", mood="chill", energy=0.38,
                acousticness=0.82, tempo_bpm=76,
            ),
            frozenset({2, 4, 6, 7, 9, 16}),
            expected_top_song_id=4,
        ),
        EvaluationScenario(
            "Intense workout",
            UserProfile(
                mood="intense", energy=0.93, acousticness=0.05, tempo_bpm=145
            ),
            frozenset({3, 5, 15, 17}),
            expected_top_song_id=3,
        ),
        EvaluationScenario(
            "Peaceful acoustic listening",
            UserProfile(
                mood="peaceful", energy=0.22, acousticness=0.95, tempo_bpm=55
            ),
            frozenset({4, 6, 12, 16}),
            expected_top_song_id=12,
        ),
        EvaluationScenario(
            "Unknown labels fall back to audio features",
            UserProfile(
                genre="unknown", mood="unknown", energy=0.55,
                acousticness=0.50, tempo_bpm=100,
            ),
            frozenset({8, 10, 13, 14}),
        ),
    )
