import numpy as np
import pytest

from src.core.asr.energy_regions import augment_speech_regions


def test_silence_is_not_added():
    x = np.zeros(16000 * 3, np.float32)
    assert augment_speech_regions(x, []) == ([], [])


def test_quiet_omitted_region_is_restored():
    x = np.zeros(16000 * 6, np.float32)
    x[16000:32000] = .2
    x[64000:80000] = .01
    original = [(0.8, 2.2)]
    merged, added = augment_speech_regions(x, original)
    assert len(added) == 1
    assert added[0] == pytest.approx((3.8, 5.2))
    assert merged[0] == original[0]
    assert merged[1] == pytest.approx(added[0])
    assert original == [(0.8, 2.2)]


def test_does_not_duplicate_existing_coverage():
    x = np.ones(16000 * 2, np.float32)
    assert augment_speech_regions(x, [(0., 2.)]) == ([(0., 2.)], [])


def test_added_coverage_is_unique_and_bounded():
    x = np.zeros(16000, np.float32)
    x[1600:4800] = .1
    x[6400:9600] = .1
    merged, added = augment_speech_regions(x, [])
    assert len(merged) == len(added) == 1
    assert added[0] == pytest.approx((0., .8))


def test_short_impulse_not_added():
    x = np.zeros(16000, np.float32)
    x[3000:3010] = .5
    assert augment_speech_regions(x, []) == ([], [])


def test_invalid_regions_and_threshold():
    x = np.zeros(16000, np.float32)
    for regions in ([(.5, .2)], [(0., 2.)], [(0., .6), (.5, .8)]):
        with pytest.raises(ValueError):
            augment_speech_regions(x, regions)
    with pytest.raises(ValueError):
        augment_speech_regions(x, [], relative_rms=0)
