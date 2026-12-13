import numpy as np
import pytest

from src.core.asr.speech_regions import local_gain, speech_regions


def test_overlapping_windows_union_and_padding():
    p = np.zeros((2, 10, 3), dtype=np.float32)
    p[0, 3:8, 1] = 0.9
    p[1, 0:5, 2] = 0.8
    regions = speech_regions(p, np.array([0., .5]), .1, 1.5)
    assert len(regions) == 1
    assert regions[0] == pytest.approx((.1, 1.2))


def test_silence_and_short_burst():
    p = np.zeros((1, 20, 3), dtype=np.float32)
    p[0, 3, 0] = 1
    assert speech_regions(p, np.array([0.]), .1, 2) == []


def test_bounds_and_empty_audio():
    p = np.ones((1, 20, 3), dtype=np.float32)
    assert speech_regions(p, np.array([0.]), .1, 1.25) == [(0., 1.25)]
    assert speech_regions(p, np.array([0.]), .1, 0) == []


def test_disjoint_regions_not_merged_across_long_pause():
    p = np.zeros((1, 30, 3), dtype=np.float32)
    p[0, 1:5, 0] = 1
    p[0, 20:25, 1] = 1
    r = speech_regions(p, np.array([0.]), .1, 3)
    assert len(r) == 2
    assert r[0] == pytest.approx((0, .7))
    assert r[1] == pytest.approx((1.8, 2.7))


def test_invalid_input():
    with pytest.raises(ValueError):
        speech_regions(np.zeros((1, 3)), np.array([0]), .1, 1)
    with pytest.raises(ValueError):
        speech_regions(np.ones((1, 3, 2)), np.array([0]), 0, 1)
    with pytest.raises(ValueError):
        speech_regions(np.ones((1, 3, 2)), np.array([0]), .1, 1, threshold=2)


def test_gain_does_not_change_input_and_caps_amplification():
    x = np.full(100, .001, dtype=np.float32)
    out = local_gain(x)
    assert out.dtype == np.float32
    assert out == pytest.approx(np.full(100, .03))
    assert x == pytest.approx(np.full(100, .001))


def test_peak_limit_and_silence():
    x = np.zeros(10000, dtype=np.float32)
    x[0] = 0.9
    out = local_gain(x)
    assert np.max(np.abs(out)) <= .950001
    assert np.all(local_gain(np.zeros(100, dtype=np.float32)) == 0)


def test_gain_rejects_nonfinite_and_nonmono():
    with pytest.raises(ValueError):
        local_gain(np.array([np.nan]))
    with pytest.raises(ValueError):
        local_gain(np.zeros((3, 2), dtype=np.float32))
