"""Red / yellow / green, defined on the model's probability of churn within the horizon.

The VP asked for colours; the colours are a presentation of the probability, not a separate judgement. An account
without enough data to score is "insufficient", never green: no evidence is not good news.
"""

from __future__ import annotations

from radar.config import settings

RED, YELLOW, GREEN, INSUFFICIENT = "red", "yellow", "green", "insufficient"


def assign(p: float | None, sufficient: bool = True) -> str:
    if not sufficient or p is None:
        return INSUFFICIENT
    if p >= settings.red_threshold:
        return RED
    if p >= settings.yellow_threshold:
        return YELLOW
    return GREEN
