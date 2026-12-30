# export OPENBLAS_NUM_THREADS=1
# export MKL_NUM_THREADS=1
# export NUMEXPR_NUM_THREADS=1
# export OMP_NUM_THREADS=1
# https://dev.to/kapilgorve/set-environment-variable-in-windows-and-wsl-linux-in-terminal-3mg4

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import json
import pickle
from collections.abc import Mapping
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import multiprocessing

from astropy.io import fits
from tglc.target_lightcurve import epsf
from multiprocessing import Pool
from functools import partial
from glob import glob


def lc_per_cut(i, camccd='', local_directory=''):
    cut_x = i // 14
    cut_y = i % 14
    with open(f'{local_directory}source/{camccd}/source_{cut_x:02d}_{cut_y:02d}.pkl', 'rb') as input_:
        source = pickle.load(input_)
    _, epsf_path = epsf(source, psf_size=11, factor=2, cut_x=cut_x, cut_y=cut_y, sector=source.sector, power=1.4,
                        local_directory=local_directory, limit_mag=16, save_aper=False, no_progress_bar=True,
                        return_epsf_path=True)
    return epsf_path
    # residual =
    # np.save(f'/home/tehan/cosmos/MKI/Roland/{cut_x:02d}_{cut_y:02d}.npy', residual)
    # fig = plt.figure(constrained_layout=False, figsize=(8, 8))
    # gs = fig.add_gridspec(2, 2)
    # gs.update(wspace=0.4, hspace=0.2)
    # wcs = source.wcs
    # ax0 = fig.add_subplot(gs[0:2, 0:2], projection=wcs)
    # ax0.imshow(residual, origin='bottom')
    # ax0.coords['pos.eq.ra'].set_axislabel('Right Ascension')
    # ax0.coords['pos.eq.ra'].set_axislabel_position('l')
    # ax0.coords['pos.eq.ra'].set_ticklabel(rotation=90)
    # ax0.coords['pos.eq.dec'].set_axislabel('Declination')
    # ax0.coords['pos.eq.dec'].set_axislabel_position('b')
    # ax0.coords.grid(color='k', ls='dotted')
    # ax0.tick_params(axis='x', labelbottom=True)
    # ax0.tick_params(axis='y', labelleft=True)
    # ax0.set_title(f'Sector 42 Camera 1 CCD 1, cut {cut_x:02d}_{cut_y:02d}, cadence {source.cadence[2817]}, time {source.time[2817]}')
    # plt.savefig(f'/home/tehan/cosmos/MKI/Roland/figs/{cut_x:02d}_{cut_y:02d}.png')

def lc_per_ccd(camccd='1-1', local_directory=''):
    os.makedirs(f'{local_directory}epsf/{camccd}/', exist_ok=True)
    with Pool() as p:
        return p.map(partial(lc_per_cut, camccd=camccd, local_directory=local_directory), range(196))


def _resolve_epsf_cache(cut_x, cut_y, i, sector, camccd, local_directory, cache_paths):
    if cache_paths is not None:
        if isinstance(cache_paths, Mapping):
            if (cut_x, cut_y) in cache_paths:
                return Path(cache_paths[(cut_x, cut_y)])
            if i in cache_paths:
                return Path(cache_paths[i])
            raise KeyError(f'Missing ePSF cache path for cut ({cut_x:02d}, {cut_y:02d})')
        return Path(cache_paths[i])
    pattern = str(Path(local_directory) / 'epsf' / 'SPOC' / camccd /
                  f'epsf_{cut_x:02d}_{cut_y:02d}_sector_{sector}_*.npz')
    caches = sorted(glob(pattern))
    if not caches:
        raise FileNotFoundError(f'No ePSF cache matching {pattern}')
    if len(caches) > 1:
        raise ValueError(
            f'Multiple ePSF caches match {pattern}: {caches}. '
            'Pass cache_paths to select the caches from a specific run.'
        )
    return Path(caches[0])


def plot_epsf(sector=1, camccd='', local_directory='', cache_paths=None):
    if cache_paths is not None and not isinstance(cache_paths, Mapping):
        cache_paths = list(cache_paths)
        if len(cache_paths) != 196:
            raise ValueError(f'Expected 196 ePSF cache paths, got {len(cache_paths)}')
    resolved_paths = [
        _resolve_epsf_cache(i // 14, i % 14, i, sector, camccd, local_directory, cache_paths)
        for i in range(196)
    ]
    fig = plt.figure(constrained_layout=False, figsize=(20, 9))
    gs = fig.add_gridspec(14, 30)
    gs.update(wspace=0.05, hspace=0.05)
    for i, cache_path in enumerate(resolved_paths):
        cut_x = i // 14
        cut_y = i % 14
        with np.load(cache_path, allow_pickle=False) as cache:
            metadata = json.loads(str(cache['metadata'].item()))
            width = metadata['psf_size'] * metadata['factor'] + 1
            psf = cache['e_psf']
        cmap = 'bone'
        if np.isnan(psf).any():
            cmap = 'inferno'
        ax = fig.add_subplot(gs[13 - cut_y, cut_x])
        ax.imshow(psf[0, :width ** 2].reshape(width, width), cmap=cmap, origin='lower')
        ax.set_yticklabels([])
        ax.set_xticklabels([])
        ax.tick_params(axis='x', bottom=False)
        ax.tick_params(axis='y', left=False)
    input_files = glob(f'{local_directory}ffi/*{camccd}-????-?_ffic.fits')
    with fits.open(input_files[0], mode='denywrite') as hdul:
        flux = hdul[1].data[0:2048, 44:2092]
        ax_1 = fig.add_subplot(gs[:, 16:])
        ax_1.imshow(np.log10(flux), origin='lower')
    fig.text(0.25, 0.08, 'CUT X (0-13)', ha='center')
    fig.text(0.09, 0.5, 'CUT Y (0-13)', va='center', rotation='vertical')
    fig.suptitle(f'ePSF for sector:{sector} camera-ccd:{camccd}', x=0.5, y=0.92, size=20)
    plt.savefig(f'{local_directory}log/epsf_sector_{sector}_{camccd}.png', bbox_inches='tight', dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    print("Number of cpu : ", multiprocessing.cpu_count())
    sector = 1
    local_directory = f'/home/tehan/data/sector{sector:04d}/'
    for i in range(16):
        name = f'{1 + i // 4}-{1 + i % 4}'
        cache_paths = lc_per_ccd(camccd=name, local_directory=local_directory)
        plot_epsf(sector=sector, camccd=name, local_directory=local_directory, cache_paths=cache_paths)
    # name = f'1-3'
    # lc_per_cut(169, camccd=name, local_directory=local_directory)