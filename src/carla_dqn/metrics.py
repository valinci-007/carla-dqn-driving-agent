"""Episode results and the driving-quality metrics computed from them."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence


@dataclass
class EpisodeResult:
    reward: float
    steps: int
    duration_s: float            # simulated seconds
    distance_m: float
    collided: bool
    lane_invasions: int
    mean_loss: Optional[float] = None


def summarize(results: Sequence[EpisodeResult]) -> Dict[str, Any]:
    """Aggregate episodes into numbers that can be compared between runs and models.

    ``collisions_per_km`` and ``lane_invasions_per_km`` are ``None`` if no distance was driven.
    """
    if not results:
        raise ValueError("No episode results to summarise")
    n = len(results)
    total_km = sum(r.distance_m for r in results) / 1000.0
    collisions = sum(r.collided for r in results)
    invasions = sum(r.lane_invasions for r in results)
    return {
        "episodes": n,
        "mean_reward": sum(r.reward for r in results) / n,
        "collision_rate": collisions / n,
        "mean_distance_m": sum(r.distance_m for r in results) * 1.0 / n,
        "mean_episode_seconds": sum(r.duration_s for r in results) / n,
        "total_km": total_km,
        "collisions_per_km": collisions / total_km if total_km > 0 else None,
        "lane_invasions_per_km": invasions / total_km if total_km > 0 else None,
    }


def format_summary(summary: Dict[str, Any]) -> List[str]:
    """Human-readable lines for logging."""

    def fmt(value: Optional[float], spec: str = ".2f") -> str:
        return "n/a" if value is None else format(value, spec)

    return [
        f"episodes:              {summary['episodes']}",
        f"mean reward:           {fmt(summary['mean_reward'], '.1f')}",
        f"collision rate:        {fmt(summary['collision_rate'] * 100, '.1f')} %",
        f"mean distance:         {fmt(summary['mean_distance_m'], '.1f')} m",
        f"mean episode length:   {fmt(summary['mean_episode_seconds'], '.1f')} s",
        f"collisions per km:     {fmt(summary['collisions_per_km'])}",
        f"lane invasions per km: {fmt(summary['lane_invasions_per_km'])}",
    ]
