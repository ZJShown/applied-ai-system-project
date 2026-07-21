from pathlib import Path

import pytest

from src.recommender import (
    Recommender,
    ScoringConfig,
    Song,
    UserProfile,
    confidence_warning,
    load_songs,
)


ROOT = Path(__file__).resolve().parents[1]


def song(song_id, genre, mood, energy, acousticness=0.2, tempo=120):
    return Song(
        song_id, f"Song {song_id}", "Artist", genre, mood, energy, tempo,
        0.5, 0.5, acousticness,
    )


def test_recommend_actually_sorts_instead_of_returning_csv_order():
    recommender = Recommender([
        song(1, "rock", "sad", 0.2),
        song(2, "pop", "happy", 0.8),
    ])
    results = recommender.recommend(UserProfile("pop", "happy", 0.8), k=2)
    assert [result.song.id for result in results] == [2, 1]


def test_exact_numeric_match_scores_more_than_distant_song():
    recommender = Recommender([
        song(1, "pop", "happy", 0.8),
        song(2, "pop", "happy", 0.1),
    ])
    results = recommender.recommend(UserProfile(energy=0.8), k=2)
    assert results[0].song.id == 1
    assert results[0].score == pytest.approx(1.5)


def test_case_insensitive_categorical_matching():
    recommender = Recommender([song(1, "Pop", "Happy", 0.8)])
    result = recommender.recommend(UserProfile(genre="pop", mood="happy"), 1)[0]
    assert result.score == pytest.approx(3.0)


def test_explanation_contains_each_requested_signal():
    recommender = Recommender([song(1, "pop", "happy", 0.8)])
    result = recommender.recommend(UserProfile("pop", "happy", 0.8), 1)[0]
    assert "genre match" in result.explanation
    assert "mood match" in result.explanation
    assert "energy" in result.explanation


def test_ties_are_broken_by_song_id_not_input_order():
    recommender = Recommender([
        song(20, "rock", "sad", 0.2),
        song(10, "jazz", "calm", 0.2),
    ])
    results = recommender.recommend(UserProfile(), 2)
    assert [result.song.id for result in results] == [10, 20]


def test_empty_catalog_returns_empty_results():
    assert Recommender([]).recommend(UserProfile(), 5) == []


def test_k_larger_than_catalog_is_safe():
    recommender = Recommender([song(1, "pop", "happy", 0.8)])
    assert len(recommender.recommend(UserProfile(), 100)) == 1


def test_negative_k_is_rejected():
    with pytest.raises(ValueError, match="k"):
        Recommender([]).recommend(UserProfile(), -1)


@pytest.mark.parametrize("energy", [-0.01, 1.01])
def test_invalid_user_energy_is_rejected(energy):
    with pytest.raises(ValueError, match="energy"):
        UserProfile(energy=energy)


def test_duplicate_song_ids_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        Recommender([song(1, "pop", "happy", 0.8), song(1, "rock", "sad", 0.2)])


def test_scoring_weights_are_configurable():
    songs = [
        song(1, "pop", "sad", 0.2),
        song(2, "rock", "happy", 0.8),
    ]
    # Isolate the two categorical signals so this test measures only the
    # configured genre/mood weights.
    profile = UserProfile(genre="pop", mood="happy")
    genre_first = Recommender(songs).recommend(profile, 2)
    mood_first = Recommender(
        songs,
        ScoringConfig(genre_weight=0.1, mood_weight=3.0, energy_weight=1.5),
    ).recommend(profile, 2)
    assert genre_first[0].song.id == 1
    assert mood_first[0].song.id == 2


def test_bundled_catalog_loads_all_songs():
    songs = load_songs(ROOT / "data" / "songs.csv")
    assert len(songs) == 18
    assert len({item.id for item in songs}) == 18


def test_exact_match_has_high_confidence():
    recommender = Recommender([song(1, "pop", "happy", 0.8, 0.2, 120)])
    result = recommender.recommend(
        UserProfile("pop", "happy", 0.8, 0.2, 120), 1
    )[0]
    assert result.confidence == pytest.approx(1.0)
    assert result.confidence_label == "high"


def test_poor_match_has_low_confidence_and_warning():
    recommender = Recommender([song(1, "rock", "sad", 0.2)])
    results = recommender.recommend(UserProfile(genre="pop", mood="happy"), 1)
    assert results[0].confidence == 0.0
    assert results[0].confidence_label == "low"
    assert "Low-confidence" in confidence_warning(results)


def test_missing_preferences_do_not_reduce_confidence():
    recommender = Recommender([song(1, "rock", "sad", 0.8)])
    result = recommender.recommend(UserProfile(energy=0.8), 1)[0]
    assert result.score == pytest.approx(1.5)
    assert result.available_score == pytest.approx(1.5)
    assert result.confidence == pytest.approx(1.0)


def test_no_preferences_produce_insufficient_signal_warning():
    recommender = Recommender([song(1, "pop", "happy", 0.8)])
    results = recommender.recommend(UserProfile(), 1)
    assert results[0].confidence == 0.0
    assert "provide at least one" in confidence_warning(results)


def test_empty_catalog_produces_clear_confidence_warning():
    assert "catalog is empty" in confidence_warning([])
