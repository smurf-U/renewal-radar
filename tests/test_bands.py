from __future__ import annotations

import pytest

from radar.bands import GREEN, INSUFFICIENT, RED, YELLOW, assign


@pytest.mark.parametrize("p, band", [(0.0, GREEN), (0.099, GREEN), (0.10, YELLOW), (0.249, YELLOW), (0.25, RED),
                                     (0.9, RED)])
def test_bands_follow_probability_thresholds(p, band):
    assert assign(p) == band


def test_no_evidence_is_never_green():
    assert assign(0.01, sufficient=False) == INSUFFICIENT
    assert assign(None) == INSUFFICIENT
