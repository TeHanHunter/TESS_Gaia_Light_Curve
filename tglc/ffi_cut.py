import warnings
import os
import sys
import pickle
import numpy as np
import astropy.units as u
import requests
import time
import contextlib
import threading
import json
from pathlib import Path

from os.path import exists
from astroquery.gaia import Gaia
from astroquery.mast import Tesscut
from astroquery.mast import Catalogs
from astroquery.utils.tap.core import TapPlus
from astropy.coordinates import SkyCoord
from astropy.table import Table, hstack, vstack, Column
from astropy.wcs import WCS
from tglc.ffi import tic_advanced_search_position_rows, convert_gaia_id
from tglc.astrometry import (
    MODEL_CATALOG_HALO, SOURCE_SCHEMA_VERSION, in_model_catalog,
    persistent_bad_pixels, propagate_catalog_positions,
)

try:
    from tesscube import TESSCube
except ImportError:
    TESSCube = None

Gaia.ROW_LIMIT = -1
Gaia.MAIN_GAIA_TABLE = "gaiadr3.gaia_source"
CUTOUT_CACHE_REVISION = 2  # invalidates pre-fix cutout caches (unvalidated FFI_TYPE, truncated TIC)


def _normalize_tic_target(target):
    """Give equivalent TIC identifiers one query name and source-cache key."""
    if isinstance(target, (bool, np.bool_)):
        raise TypeError('A TIC identifier must be a positive integer, not a boolean.')
    if isinstance(target, (int, np.integer)):
        tic_id = int(target)
    elif isinstance(target, str):
        value = target.strip()
        if value.upper().startswith('TIC'):
            value = value[3:].strip()
            if not value.isdecimal():
                raise ValueError('Use a positive TIC identifier, for example "TIC 16005254".')
        elif not value.isdecimal():
            return target
        tic_id = int(value)
    else:
        return target
    if tic_id <= 0:
        raise ValueError('A TIC identifier must be a positive integer.')
    return f'TIC {tic_id}'


def _validated_cadence_numbers(values, length):
    """Validate identifiers, retaining -1 as unknown rather than inventing IDs."""
    numbers = np.ma.asarray(values, dtype=float).filled(np.nan)
    if numbers.ndim != 1 or len(numbers) != length:
        raise ValueError('Cadence identifiers must have one value per image')
    if np.any(np.isfinite(numbers) & ((numbers < -1) | (numbers != np.floor(numbers)))):
        raise ValueError('Cadence identifiers must be nonnegative integers or -1 for unknown')
    if np.any(np.isfinite(numbers) & (numbers > np.iinfo(np.int32).max)):
        raise ValueError('Cadence identifiers must fit the FITS 32-bit cadence column')
    result = np.full(length, -1, dtype=np.int64)
    valid = np.isfinite(numbers) & (numbers >= 0)
    result[valid] = numbers[valid].astype(np.int64)
    if len(np.unique(result[valid])) != np.count_nonzero(valid):
        raise ValueError('Repeated cadence identifiers do not uniquely identify images')
    return result


def _cutout_cadence_numbers(hdu, supplied=None):
    """Read actual FITS cadence identifiers, excluding TESScut zero placeholders.

    Some TESScut products contain a CADENCENO column filled entirely with zero.
    Repeated values are placeholders, not usable mission cadence identifiers.
    Missing identifiers stay -1; array row numbers are never substituted.
    """
    length = len(hdu.data)
    explicit = None if supplied is None else _validated_cadence_numbers(supplied, length)
    names = {name.upper(): name for name in hdu.columns.names}
    for name in ('FFIINDEX', 'CADENCENO', 'CADENCE'):
        if name not in names:
            continue
        values = np.asarray(hdu.data[names[name]], dtype=float).copy()
        null = hdu.columns[names[name]].null
        if null is not None:
            values[values == null] = np.nan
        try:
            numbers = _validated_cadence_numbers(values, length)
        except ValueError:
            continue
        # A sole zero still carries no evidence of a genuine identifier: this
        # occurs when a zero-filled TESScut table is subset to one row.
        if not np.any(numbers > 0):
            continue
        if explicit is not None and not np.array_equal(explicit, numbers):
            raise ValueError('Explicit cadence identifiers disagree with the FITS cadence column')
        return numbers, name
    if explicit is not None:
        return explicit, 'supplied'
    return np.full(length, -1, dtype=np.int64), 'unavailable'


@contextlib.contextmanager
def _dot_wait(message, interval=0.6, done_format=None):
    stop_event = threading.Event()
    start = time.time()
    is_tty = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()

    def _run():
        dots = 0
        while not stop_event.is_set():
            dots = (dots % 3) + 1
            print(f"\r{message} {'.' * dots}", end="", flush=True)
            time.sleep(interval)

    if is_tty:
        thread = threading.Thread(target=_run, daemon=True)
        thread.start()
    else:
        print(f"{message} ...", flush=True)
        thread = None
    try:
        yield
    finally:
        stop_event.set()
        if thread is not None:
            thread.join()
        if done_format is None:
            done_format = "{message} ... done in {elapsed:.1f}s."
        done_line = done_format.format(message=message, elapsed=time.time() - start)
        prefix = "\r" if is_tty else ""
        print(f"{prefix}{done_line}   ")


class Source_cut(object):
    def __init__(self, name, size=50, sector=None, cadence=None, limit_mag=None, transient=None, ffi='SPOC',
                 mast_timeout=3600, gaia_tap_server="https://gea.esac.esa.int/tap-server/tap"):
        """
        Source_cut object that includes all data from TESS and Gaia DR3
        :param name: str or int, required
        Target identifier (e.g. "NGC 7654" or "M31"),
        or coordinate in the format of ra dec (e.g. '351.40691 61.646657')
        :param size: int, optional
        The side length in pixel  of TESScut image
        :param cadence: list, required
        list of cadences of TESS FFI
        """
        super(Source_cut, self).__init__()
        name = _normalize_tic_target(name)
        self._provided_cadence = None if cadence is None or len(cadence) == 0 else cadence
        self._provided_cadence_sector = None
        if cadence is None:
            cadence = []
        if size < 25:
            warnings.warn('FFI cut size too small, try at least 25*25')
        self.name = name
        self.size = size
        self.sector = 0
        self.wcs = []
        self.time = []
        self.flux = []
        self.flux_err = []
        self.gaia = []
        self.cadence = cadence
        self.quality = []
        self.mask = []
        self.transient = transient
        self.ffi = ffi.upper()
        if self.ffi not in {'SPOC', 'TICA'}:
            raise ValueError('ffi must be either SPOC or TICA')
        ffi = self.ffi
        self.source_schema_version = SOURCE_SCHEMA_VERSION
        Tesscut._service_api_connection.TIMEOUT = mast_timeout
        print(f'MAST Tesscut timeout set to {mast_timeout}s.')

        target = None
        is_tic = isinstance(self.name, str) and self.name.startswith('TIC ')
        try:
            target = Catalogs.query_object(self.name, radius=21 * 0.707 / 3600, catalog="Gaia", version=2)
        except requests.exceptions.RequestException as e:
            warnings.warn(f'MAST name lookup failed for "{self.name}": {e}')

        if target is None or len(target) == 0:
            try:
                target = Catalogs.query_object(self.name, radius=5 * 21 * 0.707 / 3600, catalog="Gaia", version=2)
            except requests.exceptions.RequestException as e:
                warnings.warn(f'MAST name lookup failed for "{self.name}": {e}')

        if target is None or len(target) == 0:
            if is_tic:
                raise RuntimeError(
                    f'MAST name lookup failed for TIC target "{self.name}". Please retry when MAST is available.'
                )
            raise RuntimeError(
                f'Unable to resolve target "{self.name}". MAST name lookup appears unavailable.'
            )

        ra = target[0]['ra']
        dec = target[0]['dec']
        target_designation = target[0].get('designation', None)
        coord = SkyCoord(ra=ra, dec=dec, unit=(u.degree, u.degree), frame='icrs')
        radius = u.Quantity((self.size + 2 * MODEL_CATALOG_HALO) * 21 / np.sqrt(2) / 3600, u.deg)
        if target_designation:
            print(f'Target Gaia: {target_designation}')
        catalogdata = None
        try:
            with _dot_wait('Querying Gaia DR3 cone search'):
                catalogdata = Gaia.cone_search_async(
                    coord,
                    radius=radius,
                    columns=['DESIGNATION', 'phot_g_mean_mag', 'phot_bp_mean_mag',
                             'phot_rp_mean_mag', 'ra', 'dec', 'pmra', 'pmdec', 'ref_epoch']
                ).get_results()
            print(f'Found {len(catalogdata)} Gaia DR3 objects.')
        except Exception as exc:
            warnings.warn(
                f'Primary Gaia DR3 cone search failed ({exc}). Retrying via mirror {gaia_tap_server}.'
            )
            try:
                cone_columns = ', '.join(['DESIGNATION', 'phot_g_mean_mag', 'phot_bp_mean_mag',
                                          'phot_rp_mean_mag', 'ra', 'dec', 'pmra', 'pmdec', 'ref_epoch'])
                row_limit = f"TOP {Gaia.ROW_LIMIT}" if Gaia.ROW_LIMIT > 0 else ""
                cone_query = (
                    f"SELECT {row_limit} {cone_columns}, "
                    f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra}, {dec})) AS dist "
                    f"FROM {Gaia.MAIN_GAIA_TABLE} "
                    f"WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), "
                    f"CIRCLE('ICRS', {ra}, {dec}, {radius.value})) ORDER BY dist ASC"
                )
                with _dot_wait(f'Querying Gaia via mirror TAP'):
                    catalogdata = TapPlus(url=gaia_tap_server).launch_job_async(cone_query).get_results()
                if 'designation' in catalogdata.colnames and 'DESIGNATION' not in catalogdata.colnames:
                    catalogdata.rename_column('designation', 'DESIGNATION')
                print(f'Found {len(catalogdata)} Gaia DR3 objects from mirror TAP.')
            except Exception as exc2:
                raise RuntimeError(
                    'Gaia DR3 cone search failed on both TAP services. Retry when a '
                    'DR3 service is available; a DR2 catalog cannot be used as DR3.'
                ) from exc2
        with _dot_wait('Querying TIC around target'):
            catalogdata_tic = tic_advanced_search_position_rows(
                ra=ra,
                dec=dec,
                radius=(self.size + 2) * 21 * 0.707 / 3600,
                limit_mag=limit_mag
            )
            if limit_mag is not None:
                # The magnitude cut must not remove the identity of the target itself.
                nearby = tic_advanced_search_position_rows(ra=ra, dec=dec, radius=2 * 21 / 3600, limit_mag=None)
                if len(nearby):
                    if len(catalogdata_tic):
                        nearby = nearby[~np.isin(nearby['ID'], catalogdata_tic['ID'])]
                        if len(nearby):
                            catalogdata_tic = vstack([catalogdata_tic, nearby])
                    else:
                        catalogdata_tic = nearby
        print(f'Found {len(catalogdata_tic)} TIC objects.')
        with _dot_wait('Crossmatching TIC -> Gaia DR3 (this may take a while)'):
            self.tic = convert_gaia_id(catalogdata_tic, gaia_tap_server=gaia_tap_server)
        sector_table = Tesscut.get_sectors(coordinates=coord)
        if len(sector_table) == 0:
            warnings.warn('TESS has not observed this position yet :(')
        wait_note = 'later sectors with 200s cadence can take ~20 minutes'
        if sector is None:
            wait_message = f'Requesting Tesscut cutouts (all sectors). Waiting on MAST response ({wait_note})'
            with _dot_wait(wait_message):
                hdulist = Tesscut.get_cutouts(coordinates=coord, size=self.size, product=ffi)
        elif sector == 'first':
            wait_message = f'Requesting Tesscut cutouts (first sector). Waiting on MAST response ({wait_note})'
            with _dot_wait(wait_message):
                hdulist = Tesscut.get_cutouts(
                    coordinates=coord, size=self.size, product=ffi, sector=sector_table['sector'][0]
                )
            sector = sector_table['sector'][0]
        elif sector == 'last':
            wait_message = f'Requesting Tesscut cutouts (last sector). Waiting on MAST response ({wait_note})'
            with _dot_wait(wait_message):
                hdulist = Tesscut.get_cutouts(
                    coordinates=coord, size=self.size, product=ffi, sector=sector_table['sector'][-1]
                )
            sector = sector_table['sector'][-1]
        else:
            wait_message = f'Requesting Tesscut cutouts (sector {sector}). Waiting on MAST response ({wait_note})'
            with _dot_wait(wait_message):
                hdulist = Tesscut.get_cutouts(coordinates=coord, size=self.size, product=ffi, sector=sector)
        self.catalogdata = catalogdata
        self.sector_table = sector_table
        self.camera = int(sector_table[0]['camera'])
        self.ccd = int(sector_table[0]['ccd'])
        self.hdulist = hdulist
        sector_list = []
        for i in range(len(hdulist)):
            sector_list.append(hdulist[i][0].header['SECTOR'])
        self.sector_list = sector_list
        if sector is None:
            self.select_sector(sector=sector_table['sector'][0])
        else:
            self.select_sector(sector=sector)

    def select_sector(self, sector=1):
        """
        select sector to use if target is in multi-sectors
        :param sector: int, required
        TESS sector number
        """
        if sector not in self.sector_table['sector']:
            print(f'Sector {sector} does not cover this region. Please refer to sector table.')
            return

        index = self.sector_list.index(sector)
        hdu = self.hdulist[index]
        requested = str(self.ffi).strip().upper()
        raw_type = hdu[0].header.get('FFI_TYPE')
        delivered = '' if raw_type is None else str(raw_type).strip().upper()
        if not delivered:
            if requested == 'TICA':
                raise ValueError(
                    'Requested TICA cutouts, but the cutout header has no FFI_TYPE metadata '
                    'to verify the product. Refusing to apply the TICA flux conversion; '
                    'use ffi="SPOC" for legacy cutouts.'
                )
        elif delivered != requested:
            # TESScut stopped serving TICA in August 2025 and returns SPOC pixels
            # (electrons/second, barycentric times) without an error.
            raise ValueError(
                f'Requested {requested} cutouts, but TESScut returned {delivered} data. Use ffi="{delivered}".'
            )
        if self.sector == sector:
            print(f'Already in sector {sector}.')
            return
        self.camera = int(hdu[0].header['CAMERA'])
        self.ccd = int(hdu[0].header['CCD'])
        wcs = WCS(hdu[2].header)
        data_time = hdu[1].data['TIME']
        supplied = getattr(self, '_provided_cadence', None)
        supplied_sector = getattr(self, '_provided_cadence_sector', None)
        if supplied is not None and supplied_sector not in (None, sector):
            raise ValueError('An explicit cadence array applies to one sector; create a separate source for another sector')
        data_cadence, cadence_origin = _cutout_cadence_numbers(hdu[1], supplied=supplied)
        if supplied is not None:
            self._provided_cadence_sector = sector
        self.sector = sector
        if self.ffi == 'SPOC':
            data_flux = hdu[1].data['FLUX']
            data_flux_err = hdu[1].data['FLUX_ERR']
        elif self.ffi == 'TICA':
            data_flux = hdu[1].data['FLUX'] / (200 * 0.8 * 0.99)
            data_flux_err = hdu[1].data['FLUX_ERR'] / (200 * 0.8 * 0.99)
        else:
            raise Exception(f'FFI type {self.ffi} not supported')
        data_quality = hdu[1].data['QUALITY']
        # data_time = data_time[np.where(data_quality == 0)]
        # data_flux = data_flux[np.where(data_quality == 0), :, :][0]
        # data_flux_err = data_flux_err[np.where(data_quality == 0), :, :][0]
        self.wcs = wcs
        self.time = data_time
        self.flux = data_flux
        self.flux_err = data_flux_err
        self.quality = data_quality
        self.cadence = data_cadence
        self.cadence_origin = cadence_origin
        mask = np.ones(np.shape(data_flux[0]))
        bad_pixels = persistent_bad_pixels(data_flux)
        mask = np.ma.masked_array(mask, mask=bad_pixels)
        self.mask = mask

        # Copy before transient injection and propagation; selecting another
        # sector must always start from the original reference coordinates.
        gaia_targets = self.catalogdata.copy(copy_data=True)

        # inject transients
        if self.transient is not None:
            transient_row = {
                'DESIGNATION': self.transient[0], 'phot_g_mean_mag': 20,
                'phot_bp_mean_mag': 20, 'phot_rp_mean_mag': 20,
                'ra': self.transient[1], 'dec': self.transient[2], 'pmra': 0, 'pmdec': 0,
            }
            if 'ref_epoch' in gaia_targets.colnames:
                transient_row['ref_epoch'] = 2016.0
            gaia_targets.add_row(transient_row)

        for column in ['phot_g_mean_mag', 'phot_bp_mean_mag', 'phot_rp_mean_mag', 'pmra', 'pmdec']:
            gaia_targets[column] = np.ma.asarray(gaia_targets[column], dtype=float).filled(np.nan)
        gaia_targets = propagate_catalog_positions(gaia_targets, self.time)
        num_gaia = len(gaia_targets)
        # tic_id = np.zeros(num_gaia)
        x_gaia = np.zeros(num_gaia)
        y_gaia = np.zeros(num_gaia)
        tess_mag = np.zeros(num_gaia)
        in_frame = [True] * num_gaia
        for i, designation in enumerate(gaia_targets['DESIGNATION']):
            ra = gaia_targets['ra_epoch'][i]
            dec = gaia_targets['dec_epoch'][i]
            pixel = self.wcs.all_world2pix(np.array([ra, dec]).reshape((1, 2)), 0)
            x_gaia[i] = pixel[0][0]
            y_gaia[i] = pixel[0][1]
            if np.isnan(gaia_targets['phot_g_mean_mag'][i]):
                in_frame[i] = False
            elif gaia_targets['phot_g_mean_mag'][i] >= 25:
                in_frame[i] = False
            elif in_model_catalog(x_gaia[i], y_gaia[i], self.flux.shape[1:]):
                dif = gaia_targets['phot_bp_mean_mag'][i] - gaia_targets['phot_rp_mean_mag'][i]
                tess_mag[i] = gaia_targets['phot_g_mean_mag'][
                                  i] - 0.00522555 * dif ** 3 + 0.0891337 * dif ** 2 - 0.633923 * dif + 0.0324473
                if np.isnan(tess_mag[i]):
                    tess_mag[i] = gaia_targets['phot_g_mean_mag'][i] - 0.430
            else:
                in_frame[i] = False
        if not np.any(in_frame):
            raise ValueError('No usable Gaia DR3 sources overlap this image and its PSF halo')
        tess_flux = 10 ** (- tess_mag / 2.5)
        t = Table()
        t[f'tess_mag'] = tess_mag[in_frame]
        t[f'tess_flux'] = tess_flux[in_frame]
        t[f'tess_flux_ratio'] = tess_flux[in_frame] / np.max(tess_flux[in_frame])
        t[f'sector_{self.sector}_x'] = x_gaia[in_frame]
        t[f'sector_{self.sector}_y'] = y_gaia[in_frame]
        gaia_targets = hstack([gaia_targets[in_frame], t])
        if self.transient is not None:
            gaia_targets['tess_flux'][np.where(gaia_targets['DESIGNATION'] == self.transient[0])[0][0]] = 0
        gaia_targets.sort('tess_mag')
        self.gaia = gaia_targets


class Source_cut_pseudo(object):
    def __init__(self, name, size=50, sector=0, cadence=None):
        """
        Source_cut object that includes all data from TESS and Gaia DR3
        :param name: str, required
        Target identifier (e.g. "NGC 7654" or "M31"),
        or coordinate in the format of ra dec (e.g. '351.40691 61.646657')
        :param size: int, optional
        The side length in pixel  of TESScut image
        :param cadence: list, required
        list of cadences of TESS FFI
        """
        super(Source_cut_pseudo, self).__init__()
        if cadence is None:
            cadence = []
        self.name = name
        self.size = size
        self.sector = sector
        self.camera = 0
        self.ccd = 0
        self.wcs = []
        self.time = np.arange(10)
        self.flux = 20 * np.ones((100, 50, 50)) + np.random.random(size=(100, 50, 50))
        star_flux = np.random.random(100) * 1000 + 200
        star_x = np.random.random(100) * 50 - 0.5
        star_y = np.random.random(100) * 50 - 0.5
        star_x_round = np.round(star_x)
        star_y_round = np.round(star_y)
        for j in range(100):
            for i in range(100):
                self.flux[j, int(star_y_round[i]), int(star_x_round[i])] += star_flux[i]
                try:
                    self.flux[j, int(star_y_round[i]), int(star_x_round[i]) + 1] += star_flux[i]
                except:
                    continue
        self.flux_err = []
        self.gaia = []
        self.cadence = cadence
        self.quality = []
        self.mask = np.ones(np.shape(self.flux[0]))

        # t_tic = Table()
        # t_tic[f'tic'] = tic_id[in_frame]
        t = Table()
        t[f'tess_mag'] = - star_flux
        t[f'tess_flux'] = star_flux
        t[f'tess_flux_ratio'] = star_flux / np.max(star_flux)
        t[f'sector_{self.sector}_x'] = star_x
        t[f'sector_{self.sector}_y'] = star_y
        gaia_targets = t  # TODO: sorting not sorting all columns
        gaia_targets.sort('tess_mag')
        self.gaia = gaia_targets


def ffi_cut(target='', local_directory='', size=90, sector=None, limit_mag=None, transient=None, ffi='SPOC',
            mast_timeout=3600, gaia_tap_server="https://gea.esac.esa.int/tap-server/tap"):
    """
    Function to generate Source_cut objects
    :param target: string or integer, required
    target name
    :param local_directory: string, required
    output directory
    :param size: int, required
    FFI cut side length
    :param sector: int, required
    TESS sector number
    :return: tglc.ffi_cut.Source_cut
    """
    target = _normalize_tic_target(target)
    ffi = ffi.upper()
    if ffi not in {'SPOC', 'TICA'}:
        raise ValueError('ffi must be either SPOC or TICA')
    source_config = {
        'source_schema': SOURCE_SCHEMA_VERSION, 'cutout_cache_revision': CUTOUT_CACHE_REVISION,
        'catalog': 'Gaia DR3',
        'target': str(target), 'ffi': ffi, 'size': int(size), 'sector': sector,
        'limit_mag': limit_mag, 'transient': transient,
    }
    # A JSON-normalized manifest gives lists/tuples and numpy/Python scalar
    # requests the same cache identity without ambiguous array comparisons.
    source_config = json.loads(json.dumps(source_config, default=lambda value: value.tolist()))
    if sector is None:
        source_name = f'source_{ffi}_{target}'
    elif sector == 'first':
        source_name = f'source_{ffi}_{target}_earliest_sector'
    elif sector == 'last':
        source_name = f'source_{ffi}_{target}_last_sector'
    else:
        source_name = f'source_{ffi}_{target}_sector_{sector}'
    source_path = Path(local_directory) / 'source' / f'{source_name}.pkl'
    if source_path.is_file() and source_path.stat().st_size > 0:
        try:
            with source_path.open('rb') as input_:
                source = pickle.load(input_)
            if getattr(source, '_tglc_cache_config', None) == source_config:
                print(source.sector_table)
                print('Loaded ffi_cut from directory. ')
                return source
        except (OSError, ValueError, EOFError, pickle.UnpicklingError, AttributeError, ImportError):
            pass
        warnings.warn(f'Rebuilding incompatible source cache {source_path}')
    source = Source_cut(target, size=size, sector=sector, limit_mag=limit_mag, transient=transient, ffi=ffi,
                        mast_timeout=mast_timeout, gaia_tap_server=gaia_tap_server)
    source._tglc_cache_config = source_config
    source_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = source_path.with_name(f'{source_path.name}.{os.getpid()}.tmp')
    try:
        with temporary.open('wb') as output:
            pickle.dump(source, output, pickle.HIGHEST_PROTOCOL)
        os.replace(temporary, source_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return source
