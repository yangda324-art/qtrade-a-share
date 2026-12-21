import numpy as np
import pytest

from scripts.run_etf_half_day_attribution import decompose


def test_components_match_pooled_observations_and_keep_flats_in_benchmark() -> None:
    morning = np.array([[1, -1, 0, 1], [-1, -1, 1, 0]])
    afternoon = np.array([[8, 2, 6, 0], [-3, 1, 2, 8]])
    result = decompose(morning, afternoon, ["a", "a", "b", "b"])

    # Pool means 4 and 2; class means (5, 3) and (-1, 5).
    for key, (up, down) in {
        "observed": (10 / 3, 0),
        "date": (10 / 3, 8 / 3),
        "class_minus_date": (1, -5 / 3),
        "within_class": (-1, -1),
    }.items():
        assert result[key]["bull"]["value"] == pytest.approx(up)
        assert result[key]["bear"]["value"] == pytest.approx(down)
        assert result[key]["spread"]["value"] == pytest.approx(up - down)


def test_date_only_effect_and_missing_directions_in_resamples() -> None:
    morning = np.array([[1, 1], [-1, -1]] + [[0, 0]] * 18)
    result = decompose(morning, morning * 3, ["a", "b"])
    assert result["date"]["spread"]["value"] == 6
    assert result["within_class"]["spread"]["value"] == 0
    assert result["class_minus_date"]["spread"]["value"] == 0
    assert result["date"]["spread"]["ci95"] is None


def test_reject_missing_data_or_direction() -> None:
    morning = np.array([[1], [-1]])
    with pytest.raises(ValueError):
        decompose(morning, np.array([[1], [np.nan]]), ["a"])
    with pytest.raises(ValueError):
        decompose(abs(morning), morning, ["a"])
