"""Spacecraft ephemeris coverage, checked against astropy's independent Earth position."""

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord, get_body_barycentric
from astropy.time import Time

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
