"""Run a recommendation demo and print the reliability report."""

from __future__ import annotations

from pathlib import Path

from .evaluation import default_scenarios, evaluate
from .recommender import Recommender, confidence_warning, load_songs


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    recommender = Recommender(load_songs(ROOT / "data" / "songs.csv"))
    scenarios = default_scenarios()

    print(f"Loaded {len(recommender.songs)} songs.\n")
    demo = scenarios[0]
    print(f"Recommendations: {demo.name}")
    print("-" * 72)
    demo_results = recommender.recommend(demo.profile, k=5)
    for rank, result in enumerate(demo_results, 1):
        print(
            f"{rank}. {result.song.title} — {result.song.artist} "
            f"[{result.song.genre}/{result.song.mood}] score={result.score:.3f} "
            f"confidence={result.confidence:.0%} ({result.confidence_label})"
        )
        print(f"   {result.explanation}")
    warning = confidence_warning(demo_results)
    if warning:
        print(f"\nWarning: {warning}")

    report = evaluate(recommender, scenarios, k=5)
    print("\nReliability evaluation (K=5)")
    print("-" * 72)
    print(
        f"{'Scenario':34} {'P@5':>6} {'Base':>6} "
        f"{'Div.':>6} {'Checks':>8} {'Reg.':>6}"
    )
    for result in report.scenarios:
        regression = (
            "n/a" if result.regression_passed is None
            else "pass" if result.regression_passed else "FAIL"
        )
        print(
            f"{result.name[:34]:34} {result.precision_at_k:6.0%} "
            f"{result.baseline_precision_at_k:6.0%} "
            f"{result.genre_diversity:6.0%} "
            f"{result.checks_passed:>2}/{result.checks_total:<5} {regression:>6}"
        )

    print("-" * 72)
    print(f"Mean Precision@5:       {report.mean_precision_at_k:.1%}")
    print(f"Naive baseline P@5:     {report.mean_baseline_precision_at_k:.1%}")
    print(f"Precision lift:         {report.precision_lift:+.1%}")
    print(f"Mean genre diversity:   {report.mean_genre_diversity:.1%}")
    print(f"Catalog coverage:       {report.catalog_coverage:.1%}")
    print(f"Behavioral pass rate:   {report.behavioral_pass_rate:.1%}")
    print(f"Regression pass rate:   {report.regression_pass_rate:.1%}")


if __name__ == "__main__":
    main()
