"""Explainable, deterministic content-based music recommendation."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class Song:
    id: int
    title: str
    artist: str
    genre: str
    mood: str
    energy: float
    tempo_bpm: float
    valence: float
    danceability: float
    acousticness: float

    def __post_init__(self) -> None:
        for name in ("energy", "valence", "danceability", "acousticness"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.tempo_bpm <= 0:
            raise ValueError("tempo_bpm must be positive")


@dataclass(frozen=True)
class UserProfile:
    genre: str | None = None
    mood: str | None = None
    energy: float | None = None
    acousticness: float | None = None
    tempo_bpm: float | None = None

    def __post_init__(self) -> None:
        for name in ("energy", "acousticness"):
            value = getattr(self, name)
            if value is not None and not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.tempo_bpm is not None and self.tempo_bpm <= 0:
            raise ValueError("tempo_bpm must be positive")


@dataclass(frozen=True)
class ScoringConfig:
    genre_weight: float = 2.0
    mood_weight: float = 1.0
    energy_weight: float = 1.5
    acousticness_weight: float = 1.0
    tempo_weight: float = 0.5
    energy_sigma: float = 0.20
    acousticness_sigma: float = 0.20
    tempo_sigma: float = 15.0

    def __post_init__(self) -> None:
        values = vars(self)
        if any(value < 0 for value in values.values()):
            raise ValueError("weights and sigmas cannot be negative")
        if min(self.energy_sigma, self.acousticness_sigma, self.tempo_sigma) == 0:
            raise ValueError("sigmas must be greater than zero")

    @property
    def maximum_score(self) -> float:
        return (
            self.genre_weight
            + self.mood_weight
            + self.energy_weight
            + self.acousticness_weight
            + self.tempo_weight
        )


@dataclass(frozen=True)
class ScoreComponent:
    signal: str
    points: float
    maximum: float
    detail: str


@dataclass(frozen=True)
class Recommendation:
    song: Song
    score: float
    components: tuple[ScoreComponent, ...]

    @property
    def explanation(self) -> str:
        return " | ".join(component.detail for component in self.components)

    @property
    def available_score(self) -> float:
        """Maximum score for only the preferences the user supplied."""
        return sum(component.maximum for component in self.components)

    @property
    def confidence(self) -> float:
        """Normalized match confidence in the inclusive range 0.0–1.0.

        This is a transparent heuristic derived from feature matching, not a
        calibrated probability that a listener will enjoy the song.
        """
        if self.available_score == 0:
            return 0.0
        return min(1.0, max(0.0, self.score / self.available_score))

    @property
    def confidence_label(self) -> str:
        if self.confidence >= 0.80:
            return "high"
        if self.confidence >= 0.50:
            return "medium"
        return "low"


def _gaussian(value: float, target: float, sigma: float) -> float:
    return math.exp(-((value - target) ** 2) / (2 * sigma**2))


class Recommender:
    """Rank songs against a profile using a configurable, inspectable formula."""

    def __init__(
        self, songs: Sequence[Song], config: ScoringConfig | None = None
    ) -> None:
        ids = [song.id for song in songs]
        if len(ids) != len(set(ids)):
            raise ValueError("song ids must be unique")
        self.songs = tuple(songs)
        self.config = config or ScoringConfig()

    def score(self, user: UserProfile, song: Song) -> Recommendation:
        c = self.config
        parts: list[ScoreComponent] = []

        if user.genre is not None:
            matched = song.genre.casefold() == user.genre.casefold()
            points = c.genre_weight if matched else 0.0
            parts.append(
                ScoreComponent(
                    "genre", points, c.genre_weight,
                    f"genre {'match' if matched else 'mismatch'}: {song.genre}",
                )
            )
        if user.mood is not None:
            matched = song.mood.casefold() == user.mood.casefold()
            points = c.mood_weight if matched else 0.0
            parts.append(
                ScoreComponent(
                    "mood", points, c.mood_weight,
                    f"mood {'match' if matched else 'mismatch'}: {song.mood}",
                )
            )

        numeric_signals = (
            ("energy", user.energy, song.energy, c.energy_weight, c.energy_sigma),
            (
                "acousticness", user.acousticness, song.acousticness,
                c.acousticness_weight, c.acousticness_sigma,
            ),
            ("tempo", user.tempo_bpm, song.tempo_bpm, c.tempo_weight, c.tempo_sigma),
        )
        for signal, target, value, weight, sigma in numeric_signals:
            if target is not None:
                points = weight * _gaussian(value, target, sigma)
                parts.append(
                    ScoreComponent(
                        signal, points, weight,
                        f"{signal} {value:g} vs target {target:g}: +{points:.3f}",
                    )
                )

        return Recommendation(song, sum(part.points for part in parts), tuple(parts))

    def recommend(self, user: UserProfile, k: int = 5) -> list[Recommendation]:
        if k < 0:
            raise ValueError("k cannot be negative")
        scored = [self.score(user, song) for song in self.songs]
        # Song id is an explicit tie-breaker, so results never depend on CSV order.
        scored.sort(key=lambda result: (-result.score, result.song.id))
        return scored[: min(k, len(scored))]


def load_songs(csv_path: str | Path) -> list[Song]:
    """Load and validate a song catalog from CSV."""
    songs: list[Song] = []
    with Path(csv_path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            songs.append(
                Song(
                    id=int(row["id"]),
                    title=row["title"],
                    artist=row["artist"],
                    genre=row["genre"],
                    mood=row["mood"],
                    energy=float(row["energy"]),
                    tempo_bpm=float(row["tempo_bpm"]),
                    valence=float(row["valence"]),
                    danceability=float(row["danceability"]),
                    acousticness=float(row["acousticness"]),
                )
            )
    return songs


def recommendation_ids(results: Iterable[Recommendation]) -> list[int]:
    """Small helper used by tests and evaluation reports."""
    return [result.song.id for result in results]


def confidence_warning(
    results: Sequence[Recommendation], threshold: float = 0.50
) -> str | None:
    """Explain when the recommender lacks enough signal for a strong match."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("confidence threshold must be between 0 and 1")
    if not results:
        return "No recommendations are available because the catalog is empty."
    if results[0].available_score == 0:
        return "Confidence unavailable: provide at least one music preference."
    if results[0].confidence < threshold:
        return (
            "Low-confidence recommendations: the catalog has no strong match "
            "for these preferences."
        )
    return None
