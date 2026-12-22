import math

from rossby_inr.bandwidth import bandwidths, long_rossby_speed_km_day, sigma_space, sigma_time


def test_min_form_is_double_envelope():
    c = {"form": "min", "alpha": 0.1, "beta": 0.06}
    assert sigma_space(40.0, 10.0, 0.1, 0.06) == 0.1 / 40.0  # physics-limited
    assert sigma_space(40.0, 100.0, 0.1, 0.06) == 0.06 / 100.0  # sampling-limited
    sx, st = bandwidths(c, 40.0, 100.0, 20.0, 10.0)
    assert st == sigma_time(sx, 20.0, 10.0, 0.06) == min(sx * 20.0, 0.006)


def test_geo_form_and_kappa_scaling():
    c = {"form": "geo", "C": 0.1}
    sx, st = bandwidths(c, 25.0, 100.0, 10.0, 4.0)
    assert math.isclose(sx, 0.1 / 50.0)
    assert math.isclose(st, 0.1 / math.sqrt(2.5 * 4.0))
    sx2, st2 = bandwidths(c, 25.0, 100.0, 10.0, 4.0, kappa=0.5)
    assert math.isclose(sx2, 0.5 * sx) and math.isclose(st2, 0.5 * st)


def test_long_rossby_speed():
    # ~2 cm/s (1.6 km/day) at 37N for Rd = 32 km, the order of Chelton et al. (2011)
    c = long_rossby_speed_km_day(37.0, 32.0)
    assert 1.0 < c < 3.0
