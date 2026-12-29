import matplotlib
import numpy as np
from astropy.io import fits

from tglc.processing import save_epsf_cache

matplotlib.use('Agg')


def test_plot_epsf_reads_current_cache_layout(tmp_path):
    from tglc.run import plot_epsf

    (tmp_path / 'ffi').mkdir()
    (tmp_path / 'log').mkdir()
    image = fits.ImageHDU(np.ones((2078, 2136), np.float32))
    fits.HDUList([fits.PrimaryHDU(), image]).writeto(tmp_path / 'ffi' / 'tess-s0001-1-1-0120-s_ffic.fits')
    for i in range(196):
        path = tmp_path / 'epsf' / 'SPOC' / '1-1' / f'epsf_{i // 14:02d}_{i % 14:02d}_sector_1_{"a" * 16}.npz'
        save_epsf_cache(path, np.ones((2, 535)), 'a' * 64, {'psf_size': 11, 'factor': 2})
    plot_epsf(sector=1, camccd='1-1', local_directory=f'{tmp_path}/')
    assert (tmp_path / 'log' / 'epsf_sector_1_1-1.png').is_file()
