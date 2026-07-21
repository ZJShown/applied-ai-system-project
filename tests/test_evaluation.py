from pathlib import Path

import pytest

from src.evaluation import (
    default_scenarios,
    evaluate,
    genre_diversity,
    precision_at_k,
)
from src.recommender import Recommender, UserProfile, load_songs


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def recommender():
    return Recommender(load_songs(ROOT / "data" / "songs.csv"))


def test_precision_at_k_counts_relevant_recommendations(recommender):
    results = recommender.recommend(UserProfile(genre="pop"), 2)
    assert precision_at_k(results, {1}) == pytest.approx(0.5)


def test_diversity_is_bounded(recommender):
    diversity = genre_diversity(recommender.recommend(UserProfile(), 5))
    assert 0.0 <= diversity <= 1.0


def test_default_evaluation_passes_all_behavioral_checks(recommender):
    report = evaluate(recommender, default_scenarios(), k=5)
    assert report.behavioral_pass_rate == 1.0


def test_default_regression_scenarios_keep_expected_top_songs(recommender):
    report = evaluate(recommender, default_scenarios(), k=5)
    assert report.regression_pass_rate == 1.0


def test_report_metrics_are_valid_percentages(recommender):
    report = evaluate(recommender, default_scenarios(), k=5)
    metrics = (
        report.mean_precision_at_k,
        report.mean_baseline_precision_at_k,
        report.mean_genre_diversity,
        report.catalog_coverage,
        report.behavioral_pass_rate,
        report.regression_pass_rate,
    )
    assert all(0.0 <= metric <= 1.0 for metric in metrics)


def test_recommender_beats_naive_first_k_baseline(recommender):
    report = evaluate(recommender, default_scenarios(), k=5)
    assert report.mean_precision_at_k > report.mean_baseline_precision_at_k
    assert report.precision_lift == pytest.approx(
        report.mean_precision_at_k - report.mean_baseline_precision_at_k
    )


def test_evaluation_is_repeatable(recommender):
    first = evaluate(recommender, default_scenarios(), k=5)
    second = evaluate(recommender, default_scenarios(), k=5)
    assert first == second


def test_evaluation_rejects_missing_scenarios(recommender):
    with pytest.raises(ValueError, match="scenario"):
        evaluate(recommender, [], k=5)
