"""Full-frame image ingestion with a truncated download."""

import os
from types import SimpleNamespace

import numpy as np
from astropy.io import fits

import tglc.ffi as module


def test_redownloaded_image_keeps_metadata_aligned(tmp_path, monkeypatch):
    (tmp_path / 'ffi').mkdir()
    contents = {}
    for k in range(4):
        primary = fits.PrimaryHDU()
        primary.header.update(FFIINDEX=1000 + k, TSTART=k * .02, TSTOP=k * .02 + .02)
        image = fits.ImageHDU(np.full((2078, 2136), 100. + k, np.float32))
        image.header.update(DQUALITY=4 * (k == 2), TSTART=k * .02, TSTOP=k * .02 + .02,
                            CTYPE1='RA---TAN', CTYPE2='DEC--TAN')
        path = tmp_path / 'ffi' / f'tess{k:03d}-s0001-1-1-0120-s_ffic.fits'
        fits.HDUList([primary, image]).writeto(path)
        contents[path.name] = path.read_bytes()
        if k == 1:
            path.write_bytes(contents[path.name][:9_000_000])
    monkeypatch.setattr(module.requests, 'get',
                        lambda url: SimpleNamespace(content=contents[os.path.basename(url)]))
    captured = {}

    def capture(**kwargs):
        captured.update(kwargs)
        raise RuntimeError('stop before the catalog queries')

    monkeypatch.setattr(module, 'Source', capture)
    try:
        module.ffi(local_directory=f'{tmp_path}/')
    except RuntimeError:
        pass
    np.testing.assert_array_equal(captured['flux'][:, 0, 0], [100, 101, 102, 103])
    np.testing.assert_array_equal(captured['cadence'], [1000, 1001, 1002, 1003])
    np.testing.assert_array_equal(captured['quality'], [0, 0, 4, 0])
