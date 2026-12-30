import os
import pickle

import matplotlib
import numpy as np
import pytest
from astropy.io import fits
from matplotlib.axes import Axes

from tglc.processing import save_epsf_cache

matplotlib.use('Agg')


def _setup_ffi(tmp_path):
    (tmp_path / 'ffi').mkdir(exist_ok=True)
    (tmp_path / 'log').mkdir(exist_ok=True)
    image = fits.ImageHDU(np.ones((2078, 2136), np.float32))
    fits.HDUList([fits.PrimaryHDU(), image]).writeto(
        tmp_path / 'ffi' / 'tess-s0001-1-1-0120-s_ffic.fits', overwrite=True
    )


def test_plot_epsf_reads_current_cache_layout(tmp_path):
    from tglc.run import plot_epsf

    _setup_ffi(tmp_path)
    for i in range(196):
        path = tmp_path / 'epsf' / 'SPOC' / '1-1' / f'epsf_{i // 14:02d}_{i % 14:02d}_sector_1_{"a" * 16}.npz'
        save_epsf_cache(path, np.ones((2, 535)), 'a' * 64, {'psf_size': 11, 'factor': 2})
    plot_epsf(sector=1, camccd='1-1', local_directory=f'{tmp_path}/')
    assert (tmp_path / 'log' / 'epsf_sector_1_1-1.png').is_file()


def test_plot_epsf_reads_grid_size_from_metadata(tmp_path, monkeypatch):
    from tglc.run import plot_epsf

    _setup_ffi(tmp_path)
    for i in range(196):
        path = tmp_path / 'epsf' / 'SPOC' / '1-1' / f'epsf_{i // 14:02d}_{i % 14:02d}_sector_1_{"b" * 16}.npz'
        save_epsf_cache(path, np.ones((2, 127)), 'b' * 64, {'psf_size': 5, 'factor': 2})

    shapes = []
    original_imshow = Axes.imshow

    def capture_imshow(self, data, *args, **kwargs):
        shapes.append(np.asarray(data).shape)
        return original_imshow(self, data, *args, **kwargs)

    monkeypatch.setattr(Axes, 'imshow', capture_imshow)
    plot_epsf(sector=1, camccd='1-1', local_directory=f'{tmp_path}/')
    assert (tmp_path / 'log' / 'epsf_sector_1_1-1.png').is_file()
    assert shapes[:196] == [(11, 11)] * 196


def test_plot_epsf_flags_ambiguous_caches_and_accepts_explicit_paths(tmp_path, monkeypatch):
    from tglc.run import plot_epsf

    _setup_ffi(tmp_path)
    selected_paths = []
    for i in range(196):
        older = tmp_path / 'epsf' / 'SPOC' / '1-1' / f'epsf_{i // 14:02d}_{i % 14:02d}_sector_1_{"a" * 16}.npz'
        save_epsf_cache(older, np.full((2, 535), 2.0), 'a' * 64, {'psf_size': 11, 'factor': 2})
        os.utime(older, (1_000_000, 1_000_000))
        selected_paths.append(older)

    # A newer 11x11 cache for cut (0, 0) must not silently replace the older reused 23x23 cache.
    newer = tmp_path / 'epsf' / 'SPOC' / '1-1' / f'epsf_00_00_sector_1_{"b" * 16}.npz'
    save_epsf_cache(newer, np.full((2, 127), 5.0), 'b' * 64, {'psf_size': 5, 'factor': 2})
    os.utime(newer, (2_000_000, 2_000_000))

    with pytest.raises(ValueError, match='Multiple ePSF caches'):
        plot_epsf(sector=1, camccd='1-1', local_directory=f'{tmp_path}/')

    plotted = []
    original_imshow = Axes.imshow

    def capture_imshow(self, data, *args, **kwargs):
        plotted.append((np.asarray(data).shape, float(np.asarray(data)[0, 0])))
        return original_imshow(self, data, *args, **kwargs)

    monkeypatch.setattr(Axes, 'imshow', capture_imshow)
    plot_epsf(sector=1, camccd='1-1', local_directory=f'{tmp_path}/', cache_paths=selected_paths)
    assert plotted[0] == ((23, 23), 2.0)

    plotted.clear()
    explicit_map = {(i // 14, i % 14): path for i, path in enumerate(selected_paths)}
    explicit_map[(0, 0)] = newer
    plot_epsf(sector=1, camccd='1-1', local_directory=f'{tmp_path}/', cache_paths=explicit_map)
    assert plotted[0] == ((11, 11), 5.0)


def test_lc_per_cut_returns_exact_epsf_cache_path(tmp_path, monkeypatch):
    import tglc.run as run_module

    source_dir = tmp_path / 'source' / '1-1'
    source_dir.mkdir(parents=True)
    with open(source_dir / 'source_00_00.pkl', 'wb') as handle:
        pickle.dump({'sector': 1}, handle)

    expected = tmp_path / 'epsf' / 'SPOC' / '1-1' / f'epsf_00_00_sector_1_{"a" * 16}.npz'

    def fake_epsf(source, **kwargs):
        assert kwargs['return_epsf_path'] is True
        return [], expected

    monkeypatch.setattr(run_module, 'epsf', fake_epsf)
    monkeypatch.setattr(pickle, 'load', lambda handle: type('S', (), {'sector': 1})())
    assert run_module.lc_per_cut(0, camccd='1-1', local_directory=f'{tmp_path}/') == expected
