"""Offline entry-point checks with archive and fitting boundaries replaced.

Compile the real entry functions to avoid Astroquery's import-time remote client
initialization. These tests cover orchestration, not remote services or science
extraction; the numerical and output tests cover those local stages separately.
"""

import ast
from contextlib import nullcontext
from glob import glob
import itertools
import json
import os
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace
from unittest.mock import Mock
import warnings

from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.wcs import WCS
import astropy.units as u
import matplotlib
import numpy as np
import pytest
import requests
import seaborn as sns
from wotan import flatten

import tglc


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@pytest.fixture
def api():
    source_path = Path(tglc.__file__).parent / "quick_lc.py"
    parsed = ast.parse(source_path.read_text())
    names = {
        "_output_directory", "_parse_tic_id", "tglc_lc", "get_tglc_lc",
        "plot_lc", "plot_epsf", "plot_contamination",
        "_phase_centered", "phasebin_centered", "plot_pf_lc",
    }
    functions = [node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name in names]
    for node in functions:
        node.decorator_list = []
    namespace = dict(
        os=os, np=np, Path=Path, json=json, glob=glob, fits=fits, plt=plt,
        warnings=warnings, requests=requests, SkyCoord=SkyCoord, u=u, units=u,
        pickle=pickle, itertools=itertools, sns=sns, flatten=flatten, sys=sys,
        _dot_wait=lambda *args, **kwargs: nullcontext(),
    )
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source_path), "exec"), namespace)

    def query_object(target, *, catalog, **kwargs):
        if catalog.lower() == "gaia":
            return Table({"ra": [20.0], "dec": [30.0]})
        return Table({"ID": [123], "GAIA": [456]})

    catalog = SimpleNamespace(query_object=Mock(side_effect=query_object))
    gaia = SimpleNamespace(
        MAIN_GAIA_TABLE="gaiadr3.gaia_source",
        launch_job=Mock(return_value=SimpleNamespace(
            get_results=lambda: Table({"dr2_source_id": [456], "DESIGNATION": ["Gaia DR3 789"]})
        )),
    )
    sectors = Table({"sector": [1, 2]})

    def cutout(**kwargs):
        selected = kwargs["sector"]
        source = SimpleNamespace(
            sector=int(selected) if np.isscalar(selected) else 1,
            sector_table=sectors,
        )
        source.select_sector = lambda *, sector: setattr(source, "sector", int(sector))
        return source

    def extract(source, **kwargs):
        return [Path(kwargs["local_directory"]) / "lc" / kwargs["ffi"] / f"sector-{source.sector}.fits"]

    namespace.update(
        Catalogs=catalog, Gaia=gaia,
        Tesscut=SimpleNamespace(get_sectors=Mock(return_value=sectors)),
        ffi_cut=Mock(side_effect=cutout), epsf=Mock(side_effect=extract),
    )
    return namespace


@pytest.mark.parametrize("target", [123, np.int64(123), "123", "TIC 123", "tic123", " TIC 00123 "])
def test_tic_forms_resolve_the_same_identity_and_return_paths(api, tmp_path, target):
    directory = tmp_path / "result"
    result = api["tglc_lc"](target=target, local_directory=directory, sector=1, ffi="spoc")
    assert result == [directory / "lc" / "SPOC" / "sector-1.fits"]
    assert [call.args[0] for call in api["Catalogs"].query_object.call_args_list] == ["TIC 123", "TIC 123"]
    assert api["ffi_cut"].call_args.kwargs["target"] == "TIC 123"
    assert api["epsf"].call_args.kwargs["name"] == "Gaia DR3 789"
    assert (directory / "logs").is_dir()
    assert not (tmp_path / "resultlogs").exists()


@pytest.mark.parametrize("selection, expected", [
    ({"sector": np.int64(1)}, [1]),
    ({"first_sector_only": True}, [1]),
    ({"last_sector_only": True}, [2]),
    ({"sector": None}, [1, 2]),
    ({"sector": [1, 2]}, [1, 2]),
])
def test_all_sector_paths_forward_masking_and_collect_outputs(api, tmp_path, selection, expected):
    result = api["tglc_lc"](
        target=123, local_directory=str(tmp_path), get_all_lc=True,
        saturation_limit=75000.0, saturation_dilation=2, **selection,
    )
    assert [path.name for path in result] == [f"sector-{sector}.fits" for sector in expected]
    for call in api["epsf"].call_args_list:
        assert call.kwargs["saturation_limit"] == 75000.0
        assert call.kwargs["saturation_dilation"] == 2
        assert call.kwargs["name"] is None


@pytest.mark.parametrize("target", [0, -1, True, "TIC wrong", "TIC 0"])
def test_invalid_tic_fails_before_remote_queries(api, tmp_path, target):
    with pytest.raises((ValueError, TypeError), match="TIC"):
        api["tglc_lc"](target=target, local_directory=tmp_path, sector=1)
    api["Catalogs"].query_object.assert_not_called()


def test_no_observed_sectors_has_actionable_error(api, tmp_path):
    api["Tesscut"].get_sectors.return_value = Table({"sector": []})
    with pytest.raises(RuntimeError, match="No TESS sectors"):
        api["tglc_lc"](target=123, local_directory=tmp_path)
    api["ffi_cut"].assert_not_called()


@pytest.mark.parametrize("designations", [[], ["Gaia DR3 789", "Gaia DR3 790"]])
def test_missing_or_ambiguous_dr3_match_cannot_choose_an_arbitrary_target(api, tmp_path, designations):
    api["Gaia"].launch_job.return_value.get_results = lambda: Table({
        "dr2_source_id": [456] * len(designations), "DESIGNATION": designations,
    })
    with pytest.raises(RuntimeError, match="no unique Gaia DR3 match"):
        api["tglc_lc"](target=123, local_directory=tmp_path, sector=1)
    api["ffi_cut"].assert_not_called()


def test_batch_api_passes_supported_plot_product_and_returns_paths(api, tmp_path):
    outputs = [tmp_path / "output.fits"]
    api["tglc_lc"] = Mock(return_value=outputs)
    # Keep the actual plot function; no files means it should simply finish.
    assert api["get_tglc_lc"](tics=[123], directory=tmp_path, ffi="SPOC") == outputs
    assert (tmp_path / "TIC 123" / "plots" / "SPOC").is_dir()


def _write_light_curve(path, product):
    path.parent.mkdir(parents=True, exist_ok=True)
    primary = fits.PrimaryHDU()
    primary.header.update(TICID=123, SECTOR=1, FFIVER=product)
    table = fits.BinTableHDU.from_columns([
        fits.Column(name="time", array=[1000.0, 1001.0], format="D"),
        fits.Column(name="cal_aper_flux", array=[1.0, 0.99], format="E"),
        fits.Column(name="TESS_flags", array=[0, 0], format="J"),
        fits.Column(name="TGLC_flags", array=[0, 0], format="J"),
    ])
    fits.HDUList([primary, table]).writeto(path)


def test_plot_lc_discovers_product_subdirectories(api, tmp_path):
    _write_light_curve(tmp_path / "lc" / "SPOC" / "nested" / "spoc.fits", "SPOC")
    _write_light_curve(tmp_path / "lc" / "TICA" / "tica.fits", "TICA")
    api["plot_lc"](local_directory=tmp_path, ffi="spoc")
    assert len(list((tmp_path / "plots" / "SPOC").glob("*.png"))) == 1
    assert not (tmp_path / "plots" / "TICA").exists()
    api["plot_lc"](local_directory=tmp_path)
    assert len(list((tmp_path / "plots").glob("*.png"))) == 2


def test_plot_epsf_reads_metadata_instead_of_assuming_grid_size(api, tmp_path):
    directory = tmp_path / "epsf" / "SPOC"
    directory.mkdir(parents=True)
    np.savez(directory / "fit.npz", e_psf=np.ones((2, 16 ** 2 + 3)),
             metadata=json.dumps({"psf_size": 5, "factor": 3}))
    api["plot_epsf"](local_directory=tmp_path)
    assert (tmp_path / "plots" / "fit.png").is_file()


class _ContaminationSource:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def select_sector(self, sector=1):
        pass


def test_plot_contamination_proper_motion_arrow_divides_by_cos_dec(api, tmp_path, monkeypatch):
    from matplotlib.axes import Axes

    dec = 60.0
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [100.0, dec]
    wcs.wcs.crpix = [15.0, 15.0]
    wcs.wcs.cdelt = [-21.0 / 3600.0, 21.0 / 3600.0]
    coords = wcs.all_pix2world(np.array([[14.2, 14.3], [16.5, 14.8]]), 0)
    time = 3000.0 + np.arange(12) * 0.05
    source = _ContaminationSource(
        sector=56,
        wcs=wcs,
        time=time,
        flux=np.ones((len(time), 30, 30), dtype=float),
        gaia=Table({
            "DESIGNATION": ["Gaia DR3 1000", "Gaia DR3 1001"],
            "ra": coords[:, 0],
            "dec": coords[:, 1],
            "pmra": [40.0, 0.0],
            "pmdec": [0.0, 0.0],
            "sector_56_x": [14.2, 16.5],
            "sector_56_y": [14.3, 14.8],
        }),
        tic=Table({"TIC": [1, 2], "dr3_source_id": [1000, 1001]}),
    )
    lc_path = tmp_path / "lc" / "SPOC" / "hlsp_tglc_tess_ffi_gaiaid-1000-s0056-cam1-ccd1_tess_v2_llc.fits"
    lc_path.parent.mkdir(parents=True)
    primary = fits.PrimaryHDU(np.ones((len(time), 5, 5), dtype=np.float32))
    primary.header.update(TICID=1, SECTOR=56, FFIVER="SPOC")
    table = fits.BinTableHDU.from_columns([
        fits.Column(name="time", array=time, format="D"),
        fits.Column(name="cal_aper_flux", array=np.ones(len(time)), format="E"),
        fits.Column(name="TESS_flags", array=np.zeros(len(time), dtype=np.int32), format="J"),
        fits.Column(name="TGLC_flags", array=np.zeros(len(time), dtype=np.int32), format="J"),
    ])
    fits.HDUList([primary, table]).writeto(lc_path)
    source_path = tmp_path / "source" / "source_SPOC_TIC 1_sector_56.pkl"
    source_path.parent.mkdir(parents=True)
    with open(source_path, "wb") as handle:
        pickle.dump(source, handle)

    arrows = []
    original_arrow = Axes.arrow

    def capture_arrow(self, x, y, dx, dy, **kwargs):
        arrows.append((x, y, dx, dy))
        return original_arrow(self, x, y, dx, dy, **kwargs)

    monkeypatch.setattr(Axes, "arrow", capture_arrow)
    api["plot_contamination"](local_directory=tmp_path, gaia_dr3=1000, pm_years=3000, detrend=False)

    drawn_dx = next(dx for x, _, dx, _ in arrows if abs(x - 14.2) < 1e-6)
    interval = (np.median(time) - 388.5) / 365.25 + 3000
    sky = SkyCoord(coords[0, 0] * u.deg, coords[0, 1] * u.deg, obstime=Time(2016.0, format="jyear"))
    moved = sky.directional_offset_by(90.0 * u.deg, 40e-3 * interval * u.arcsec)
    expected_dx = wcs.all_world2pix([[moved.ra.deg, moved.dec.deg]], 0)[0, 0] - 14.2
    np.testing.assert_allclose(drawn_dx, expected_dx, rtol=1e-2)


@pytest.mark.parametrize("kind, expected_err, is_flux_rate", [
    ("cal_aper_flux", 0.01, False),
    ("CAL_PSF_FLUX", 0.05, False),
    ("aperture_flux", 10.0 / 0.8, True),
    ("APERTURE_FLUX", 10.0 / 0.8, True),
    ("psf_flux", 20.0, True),
    ("aperture_flux_raw", 10.0, True),
    ("PSF_FLUX_RAW", 20.0, True),
])
def test_plot_pf_lc_uses_matching_error_header_and_axis_scale(api, tmp_path, monkeypatch, kind, expected_err, is_flux_rate):
    n = 40
    time = np.linspace(0.0, 1.0, n, endpoint=False)
    flux_rate = 775.0 + np.linspace(-5.0, 5.0, n)
    primary = fits.PrimaryHDU()
    primary.header.update(TICID="1", SECTOR=74, FFIVER="SPOC")
    table = fits.BinTableHDU.from_columns([
        fits.Column(name="time", array=time, format="D"),
        fits.Column(name="cal_aper_flux", array=np.ones(n), format="E"),
        fits.Column(name="cal_psf_flux", array=np.ones(n), format="E"),
        fits.Column(name="aperture_flux", array=flux_rate, format="E"),
        fits.Column(name="psf_flux", array=flux_rate, format="E"),
        fits.Column(name="aperture_flux_raw", array=flux_rate, format="E"),
        fits.Column(name="psf_flux_raw", array=flux_rate, format="E"),
        fits.Column(name="TESS_flags", array=np.zeros(n, dtype=np.int32), format="J"),
        fits.Column(name="TGLC_flags", array=np.zeros(n, dtype=np.int32), format="J"),
    ])
    table.header.update(CAPE_ERR=0.01, CPSF_ERR=0.05, APER_ERR=10.0, PSF_ERR=20.0, PORTION=0.8)
    fits.HDUList([primary, table]).writeto(tmp_path / "lc.fits")

    captured = {}
    orig_phasebin = api["phasebin_centered"]

    def spy_phasebin(**kwargs):
        captured.update(kwargs)
        return orig_phasebin(**kwargs)

    orig_savefig = plt.savefig

    def spy_savefig(*args, **kwargs):
        ax = plt.gca()
        captured["ylim"] = ax.get_ylim()
        captured["ylabel"] = ax.get_ylabel()
        return orig_savefig(*args, **kwargs)

    api["phasebin_centered"] = spy_phasebin
    monkeypatch.setattr(plt, "savefig", spy_savefig)
    api["plot_pf_lc"](local_directory=tmp_path, period=1.0, mid_transit_tbjd=0.0, kind=kind, nbins=10)
    np.testing.assert_allclose(captured["meas_err"], expected_err)
    ymin, ymax = captured["ylim"]
    if is_flux_rate:
        phase = api["_phase_centered"](time, 1.0, 0.0)
        in_window = flux_rate[(phase >= -0.05) & (phase <= 0.05)]
        assert ymin > 2.0
        assert ymin <= in_window.min() and ymax >= in_window.max()
        assert "e-/s" in captured["ylabel"]
    else:
        assert (ymin, ymax) == (0.0, 2.0)
        assert captured["ylabel"] == "Normalized flux"


def test_plot_lc_keeps_distinct_files_when_ticid_is_blank(api, tmp_path):
    for gaia_id in (42, 43):
        path = tmp_path / "lc" / "SPOC" / f"gaia_{gaia_id}.fits"
        path.parent.mkdir(parents=True, exist_ok=True)
        primary = fits.PrimaryHDU()
        primary.header.update(TICID="", GAIADR3=gaia_id, SECTOR=1, FFIVER="SPOC")
        table = fits.BinTableHDU.from_columns([
            fits.Column(name="time", array=[1000.0, 1001.0], format="D"),
            fits.Column(name="cal_aper_flux", array=[1.0, 0.99], format="E"),
            fits.Column(name="TESS_flags", array=[0, 0], format="J"),
            fits.Column(name="TGLC_flags", array=[0, 0], format="J"),
        ])
        fits.HDUList([primary, table]).writeto(path)
    api["plot_lc"](local_directory=tmp_path, ffi="SPOC")
    plots = sorted(p.name for p in (tmp_path / "plots" / "SPOC").glob("*.png"))
    assert plots == [
        "TIC_unknown_GaiaDR3_42_sector_0001_SPOC_cal_aper_flux.png",
        "TIC_unknown_GaiaDR3_43_sector_0001_SPOC_cal_aper_flux.png",
    ]


@pytest.mark.parametrize("flag", [8, 0])
def test_plot_pf_lc_skips_sector_with_invalid_portion(api, tmp_path, monkeypatch, flag):
    for sector, portion, flux, quality in [(1, 0.8, 775., 0), (2, "NaN", np.nan, flag)]:
        primary = fits.PrimaryHDU()
        primary.header.update(TICID=123, SECTOR=sector, FFIVER="SPOC")
        table = fits.BinTableHDU.from_columns([
            fits.Column(name="time", array=[1000., 1001.], format="D"),
            fits.Column(name="aperture_flux", array=[flux, flux], format="E"),
            fits.Column(name="TESS_flags", array=[0, 0], format="J"),
            fits.Column(name="TGLC_flags", array=[quality, quality], format="J"),
        ])
        table.header.update(APER_ERR=8., PORTION=portion)
        fits.HDUList([primary, table]).writeto(tmp_path / f"s{sector}.fits")

    bin_flux = Mock(wraps=api["phasebin_centered"])
    api["phasebin_centered"] = bin_flux
    monkeypatch.setattr(plt, "savefig", Mock())
    api["plot_pf_lc"](local_directory=tmp_path, period=1., mid_transit_tbjd=1000.,
                      kind="aperture_flux", nbins=10)
    np.testing.assert_array_equal(bin_flux.call_args.kwargs["meas"], [775., 775.])
    np.testing.assert_allclose(bin_flux.call_args.kwargs["meas_err"], [10., 10.])
