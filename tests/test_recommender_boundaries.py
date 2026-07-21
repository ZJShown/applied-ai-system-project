"""Boundary and validation tests for recommendation inputs and configuration."""

import pytest

from src.recommender import (
    Recommender,
    ScoringConfig,
    Song,
    UserProfile,
    confidence_warning,
)


def make_song(**overrides):
    values = {
        "id": 1,
        "title": "Boundary Song",
        "artist": "Test Artist",
        "genre": "pop",
        "mood": "happy",
        "energy": 0.5,
        "tempo_bpm": 120,
        "valence": 0.5,
        "danceability": 0.5,
        "acousticness": 0.5,
    }
    values.update(overrides)
    return Song(**values)


def test_song_accepts_inclusive_normalized_boundaries():
    result = make_song(energy=0.0, valence=1.0, danceability=0.0, acousticness=1.0)
    assert result.energy == 0.0
    assert result.valence == 1.0


def test_song_rejects_negative_energy():
    with pytest.raises(ValueError, match="energy"):
        make_song(energy=-0.001)


def test_song_rejects_valence_above_one():
    with pytest.raises(ValueError, match="valence"):
        make_song(valence=1.001)


def test_song_rejects_negative_danceability():
    with pytest.raises(ValueError, match="danceability"):
        make_song(danceability=-0.001)


def test_song_rejects_acousticness_above_one():
    with pytest.raises(ValueError, match="acousticness"):
        make_song(acousticness=1.001)


def test_song_rejects_nonpositive_tempo():
    with pytest.raises(ValueError, match="tempo"):
        make_song(tempo_bpm=0)


def test_user_profile_accepts_inclusive_normalized_boundaries():
    profile = UserProfile(energy=0.0, acousticness=1.0, tempo_bpm=1)
    assert profile.energy == 0.0
    assert profile.acousticness == 1.0


def test_user_profile_rejects_negative_acousticness():
    with pytest.raises(ValueError, match="acousticness"):
        UserProfile(acousticness=-0.001)


def test_user_profile_rejects_acousticness_above_one():
    with pytest.raises(ValueError, match="acousticness"):
        UserProfile(acousticness=1.001)


def test_user_profile_rejects_nonpositive_tempo():
    with pytest.raises(ValueError, match="tempo"):
        UserProfile(tempo_bpm=0)


def test_scoring_config_rejects_negative_weight():
    with pytest.raises(ValueError, match="cannot be negative"):
        ScoringConfig(genre_weight=-0.1)


def test_scoring_config_rejects_zero_sigma():
    with pytest.raises(ValueError, match="greater than zero"):
        ScoringConfig(energy_sigma=0)


def test_recommend_with_zero_k_returns_no_results():
    recommender = Recommender([make_song()])
    assert recommender.recommend(UserProfile(genre="pop"), k=0) == []


def test_confidence_warning_rejects_threshold_outside_percentage_range():
    with pytest.raises(ValueError, match="between 0 and 1"):
        confidence_warning([], threshold=-0.01)
    with pytest.raises(ValueError, match="between 0 and 1"):
        confidence_warning([], threshold=1.01)

