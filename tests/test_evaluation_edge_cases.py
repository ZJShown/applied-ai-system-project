"""Exact metric and edge-case tests for the reliability evaluator."""

import pytest

from src.evaluation import (
    EvaluationScenario,
    categorical_match_rate,
    evaluate,
    genre_diversity,
    precision_at_k,
)
from src.recommender import Recommender, Song, UserProfile


def make_song(song_id=1, genre="pop", mood="happy"):
    return Song(
        id=song_id,
        title=f"Song {song_id}",
        artist="Test Artist",
        genre=genre,
        mood=mood,
        energy=0.5,
        tempo_bpm=120,
        valence=0.5,
        danceability=0.5,
        acousticness=0.5,
    )


def test_precision_at_k_is_zero_for_empty_results():
    assert precision_at_k([], {1, 2}) == 0.0


def test_precision_at_k_is_one_when_every_result_is_relevant():
    recommender = Recommender([make_song(1), make_song(2)])
    results = recommender.recommend(UserProfile(), 2)
    assert precision_at_k(results, {1, 2}) == 1.0


def test_genre_diversity_is_zero_for_empty_results():
    assert genre_diversity([]) == 0.0


def test_genre_diversity_treats_genre_case_as_equivalent():
    recommender = Recommender([
        make_song(1, genre="Pop"),
        make_song(2, genre="pop"),
    ])
    assert genre_diversity(recommender.recommend(UserProfile(), 2)) == 0.5


def test_categorical_match_rate_is_none_without_requested_category():
    recommender = Recommender([make_song()])
    results = recommender.recommend(UserProfile(), 1)
    assert categorical_match_rate(results, "genre", None) is None


def test_categorical_match_rate_is_zero_for_empty_results():
    assert categorical_match_rate([], "genre", "pop") == 0.0


def test_evaluation_rejects_nonpositive_k():
    recommender = Recommender([make_song()])
    scenario = EvaluationScenario("case", UserProfile(), frozenset({1}))
    with pytest.raises(ValueError, match="positive"):
        evaluate(recommender, [scenario], k=0)


def test_scenarios_without_regression_expectations_are_not_penalized():
    recommender = Recommender([make_song()])
    scenario = EvaluationScenario("exploratory", UserProfile(), frozenset({1}))
    report = evaluate(recommender, [scenario], k=1)
    assert report.regression_pass_rate == 1.0
    assert report.scenarios[0].regression_passed is None


def test_empty_catalog_produces_safe_zero_metrics():
    scenario = EvaluationScenario("empty", UserProfile(genre="pop"), frozenset())
    report = evaluate(Recommender([]), [scenario], k=5)
    assert report.mean_precision_at_k == 0.0
    assert report.catalog_coverage == 0.0
    assert report.behavioral_pass_rate == 1.0
    assert report.scenarios[0].top_song_id is None


def test_incorrect_expected_top_song_is_reported_as_regression_failure():
    recommender = Recommender([make_song(1)])
    scenario = EvaluationScenario(
        "bad expectation",
        UserProfile(genre="pop"),
        frozenset({1}),
        expected_top_song_id=999,
    )
    report = evaluate(recommender, [scenario], k=1)
    assert report.regression_pass_rate == 0.0
    assert report.scenarios[0].regression_passed is False
