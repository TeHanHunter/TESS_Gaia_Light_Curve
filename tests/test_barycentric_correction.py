"""Spacecraft ephemeris coverage, checked against astropy's independent Earth position."""

import astropy.units as u
import numpy as np
import pandas as pd
import pytest
from astropy.coordinates import SkyCoord, get_body_barycentric
from astropy.time import Time
from astropy.utils.masked import Masked

from tglc.barycentric_correction import apply_barycentric_correction


@pytest.mark.parametrize('sector, start', [(1, 1325.5), (45, 2525.6), (46, 2551.6), (47, 2579.9), (98, 4020.)])
def test_correction_follows_earth(sector, start):
    time = np.append(start + np.arange(0., 25., 2.5), np.nan)
    coord = SkyCoord(130., 20., unit='deg')
    seconds = (apply_barycentric_correction(sector, time, coord) - time) * 86400
    earth = get_body_barycentric('earth', Time(time[:-1] + 2457000, format='jd', scale='tdb')).xyz
    expected = (coord.cartesian.xyz @ earth).to_value(u.lightsecond)
    np.testing.assert_allclose(seconds[:-1], expected, atol=2.)  # TESS stays within 1.5 light-seconds
    assert np.isnan(seconds[-1])


def test_times_outside_the_ephemeris_are_rejected():
    with pytest.raises(ValueError, match='outside the coverage'):
        apply_barycentric_correction(101, np.array([4105., 4106.]), SkyCoord(130., 20., unit='deg'))


def test_series_mask_method_is_not_a_timestamp_mask():
    tjd = pd.Series([3208.350463260291, np.nan, 3208.352778074038])
    coord = SkyCoord(356.485772436, -13.4999191877, unit='deg')
    corrected = apply_barycentric_correction(70, tjd, coord)
    assert not np.ma.isMaskedArray(corrected)
    np.testing.assert_array_equal(corrected, apply_barycentric_correction(70, tjd.to_numpy(), coord))


@pytest.mark.parametrize('masked_value', [2566.0, 0.0])
@pytest.mark.parametrize('masked_array', [np.ma.array, Masked])
def test_masked_timestamps_are_excluded_from_range_check_and_preserved(masked_value, masked_array):
    coord = SkyCoord(130., 20., unit='deg')
    tjd = masked_array(np.array([2551.6, masked_value, 2570.0]), mask=[False, True, False])
    corrected = apply_barycentric_correction(46, tjd, coord)
    assert np.ma.isMaskedArray(corrected)
    np.testing.assert_array_equal(np.ma.getmaskarray(corrected), [False, True, False])
    expected = apply_barycentric_correction(46, np.array([2551.6, 2570.0]), coord)
    np.testing.assert_allclose(corrected.compressed(), expected)

    coords = SkyCoord([(130., 20.), (140., -10.)], unit='deg')
    corrected_multi = apply_barycentric_correction(46, tjd, coords)
    assert np.ma.isMaskedArray(corrected_multi)
    np.testing.assert_array_equal(
        np.ma.getmaskarray(corrected_multi),
        [[False, True, False], [False, True, False]],
    )
    expected_multi = apply_barycentric_correction(46, np.array([2551.6, 2570.0]), coords)
    np.testing.assert_allclose(corrected_multi[:, [0, 2]].data, expected_multi)


def test_all_masked_timestamps_are_rejected():
    tjd = np.ma.array([2551.6, 2566.0], mask=[True, True])
    with pytest.raises(ValueError, match='without a finite value'):
        apply_barycentric_correction(46, tjd, SkyCoord(130., 20., unit='deg'))
