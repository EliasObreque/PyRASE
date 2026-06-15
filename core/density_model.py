"""
Created by Elias Obreque
Date: 18/05/2026
email: els.obrq@gmail.com

NRLMSISE-00 density model using native C DLL and SW-All.csv space weather data.
Native C DLL density model for compute_density in the TLE pipeline.
"""

import ctypes
import math
import os
import pathlib
from datetime import date

import numpy as np
import pandas as pd
from tqdm import tqdm

_FILE_DIR = pathlib.Path(__file__).parent
_DLL_PATH = _FILE_DIR / "density" / ("nrlmsise00.dll" if os.name == "nt" else "nrlmsise00.so")
_SW_PATH = _FILE_DIR / "density" / "SW-All.csv"

MJD_OFFSET = 2400000.5
JD_UNIX_EPOCH = 2440587.5


# ----------------------------------------
# ctypes structures (nrlmsise-00.h)
# ----------------------------------------

class _ApArray(ctypes.Structure):
    _fields_ = [("a", ctypes.c_double * 7)]


class _NrlmsiseFlags(ctypes.Structure):
    _fields_ = [
        ("switches", ctypes.c_int * 24),
        ("sw", ctypes.c_double * 24),
        ("swc", ctypes.c_double * 24),
    ]


class _NrlmsiseInput(ctypes.Structure):
    _fields_ = [
        ("year", ctypes.c_int),
        ("doy", ctypes.c_int),
        ("sec", ctypes.c_double),
        ("alt", ctypes.c_double),
        ("g_lat", ctypes.c_double),
        ("g_long", ctypes.c_double),
        ("lst", ctypes.c_double),
        ("f107A", ctypes.c_double),
        ("f107", ctypes.c_double),
        ("ap", ctypes.c_double),
        ("ap_a", ctypes.POINTER(_ApArray)),
    ]


class _NrlmsiseOutput(ctypes.Structure):
    _fields_ = [
        ("d", ctypes.c_double * 9),
        ("t", ctypes.c_double * 2),
    ]


# ----------------------------------------
# DLL singleton
# ----------------------------------------

_dll_handle = None
_gtd7d_fn = None


def _load_dll():
    global _dll_handle, _gtd7d_fn
    if _gtd7d_fn is not None:
        return _gtd7d_fn

    dll_path = str(_DLL_PATH)
    dll_dir = os.path.dirname(dll_path)
    if os.name == "nt" and dll_dir:
        os.add_dll_directory(dll_dir)

    _dll_handle = ctypes.CDLL(dll_path)

    for name in ("gtd7d", "GTD7D"):
        if hasattr(_dll_handle, name):
            _gtd7d_fn = getattr(_dll_handle, name)
            break

    if _gtd7d_fn is None:
        raise AttributeError("gtd7d not found in nrlmsise00.dll")

    _gtd7d_fn.argtypes = [
        ctypes.POINTER(_NrlmsiseInput),
        ctypes.POINTER(_NrlmsiseFlags),
        ctypes.POINTER(_NrlmsiseOutput),
    ]
    _gtd7d_fn.restype = None
    return _gtd7d_fn


# ----------------------------------------
# Space weather data singleton
# ----------------------------------------

_sw_mjd = None
_sw_f107 = None
_sw_f107a = None
_sw_ap = None


def _load_sw():
    global _sw_mjd, _sw_f107, _sw_f107a, _sw_ap
    if _sw_mjd is not None:
        return

    df = pd.read_csv(str(_SW_PATH))
    df['DATE'] = pd.to_datetime(df['DATE'])

    dates = df['DATE']
    jd0 = (367.0 * dates.dt.year
           - np.floor(7.0 * (dates.dt.year + np.floor((dates.dt.month + 9.0) / 12.0)) / 4.0)
           + np.floor(275.0 * dates.dt.month / 9.0)
           + dates.dt.day + 1721013.5)
    _sw_mjd = jd0.values.astype(np.float64) - MJD_OFFSET

    cols = df.columns.tolist()

    # F10.7 daily
    _sw_f107 = np.full(len(df), 150.0)
    for c in ['F10.7_OBS', 'F107_OBS', 'F10.7_ADJ']:
        if c in cols:
            _sw_f107 = df[c].values.astype(np.float64)
            break

    # F10.7 81-day centered average
    _sw_f107a = np.full(len(df), 150.0)
    for c in ['F10.7_OBS_CENTER81', 'F107_81A', 'F10.7_ADJ_CENTER81']:
        if c in cols:
            _sw_f107a = df[c].values.astype(np.float64)
            break

    # Ap daily average
    _sw_ap = np.full(len(df), 4.0)
    for c in ['AP_AVG', 'AP_DAILY', 'Ap']:
        if c in cols:
            _sw_ap = df[c].values.astype(np.float64)
            break


def _lookup_sw_array(mjd_array: np.ndarray):
    """Vectorized SW lookup. Returns (f107, f107a, ap) arrays."""
    _load_sw()
    idxs = np.searchsorted(_sw_mjd, mjd_array, side='right') - 1
    idxs = np.clip(idxs, 0, len(_sw_mjd) - 1)
    f107 = _sw_f107[idxs].copy()
    f107a = _sw_f107a[idxs].copy()
    ap = _sw_ap[idxs].copy()
    f107[~np.isfinite(f107)] = 150.0
    f107a[~np.isfinite(f107a)] = 150.0
    ap[~np.isfinite(ap)] = 4.0
    return f107, f107a, ap


def get_sw_at_mjd(mjd: float):
    """Single-point SW lookup. Returns (f107, f107a, ap)."""
    _load_sw()
    idx = int(np.searchsorted(_sw_mjd, mjd, side='right') - 1)
    idx = max(0, min(idx, len(_sw_mjd) - 1))
    f107 = float(_sw_f107[idx])
    f107a = float(_sw_f107a[idx])
    ap = float(_sw_ap[idx])
    if not math.isfinite(f107):
        f107 = 150.0
    if not math.isfinite(f107a):
        f107a = 150.0
    if not math.isfinite(ap):
        ap = 4.0
    return f107, f107a, ap


def get_sw_arrays():
    """Return full SW arrays for plotting. Returns (mjd, f107, f107a, ap)."""
    _load_sw()
    return _sw_mjd.copy(), _sw_f107.copy(), _sw_f107a.copy(), _sw_ap.copy()


# ----------------------------------------
# Density computation
# ----------------------------------------

def compute_density_single(mjd: float, lat_deg: float, lon_deg: float,
                           alt_km: float, f107: float, f107a: float,
                           ap: float):
    """Compute density [kg/m^3] for a single point."""
    fn = _load_dll()

    jd = mjd + MJD_OFFSET
    unix_days = jd - JD_UNIX_EPOCH
    dt = pd.to_datetime(unix_days, unit='D', origin='unix')
    doy = dt.day_of_year
    sec_in_day = dt.hour * 3600.0 + dt.minute * 60.0 + dt.second + dt.microsecond / 1e6

    lst_h = sec_in_day / 3600.0 + lon_deg / 15.0
    lst_h = math.fmod(lst_h, 24.0)
    if lst_h < 0.0:
        lst_h += 24.0

    inp = _NrlmsiseInput()
    inp.year = dt.year
    inp.doy = doy
    inp.sec = sec_in_day
    inp.alt = alt_km
    inp.g_lat = lat_deg
    inp.g_long = lon_deg
    inp.lst = lst_h
    inp.f107A = f107a
    inp.f107 = f107
    inp.ap = ap
    inp.ap_a = None

    flags = _NrlmsiseFlags()
    for i in range(24):
        flags.switches[i] = 1
    flags.switches[0] = 1

    out = _NrlmsiseOutput()
    fn(ctypes.byref(inp), ctypes.byref(flags), ctypes.byref(out))

    rho = float(out.d[5])
    temp = float(out.t[1])
    if rho <= 0.0 or not math.isfinite(rho):
        return 0.0, 0.0
    return rho, temp


def compute_density_df(df: pd.DataFrame) -> np.ndarray:
    """
    Compute density array [kg/m^3] for a pipeline DataFrame.
    Expects columns: 'MJD', 'lat [deg]', 'lon [deg]', 'alt [km]'.
    Automatically reads F10.7 and Ap from SW-All.csv.
    """
    mjd = df['MJD'].values.astype(np.float64)
    lat = df['lat [deg]'].values.astype(np.float64)
    lon = df['lon [deg]'].values.astype(np.float64)
    alt = df['alt [km]'].values.astype(np.float64)
    n = len(df)

    # Vectorized SW lookup
    f107_arr, f107a_arr, ap_arr = _lookup_sw_array(mjd)

    # Vectorized time conversion
    jd_arr = mjd + MJD_OFFSET
    unix_days = jd_arr - JD_UNIX_EPOCH
    dt_index = pd.to_datetime(unix_days, unit='D', origin='unix')
    years = dt_index.year.values.astype(np.int32)
    doys = dt_index.day_of_year.values.astype(np.int32)
    secs_in_day = (dt_index.hour.values * 3600.0
                   + dt_index.minute.values * 60.0
                   + dt_index.second.values
                   + dt_index.microsecond.values / 1e6)
    lst_arr = np.mod(secs_in_day / 3600.0 + lon / 15.0, 24.0)

    # Mask for valid altitudes
    valid = np.isfinite(alt) & (alt >= 90.0)

    # Pre-load DLL and allocate reusable ctypes objects
    fn = _load_dll()
    inp = _NrlmsiseInput()
    flags = _NrlmsiseFlags()
    for i in range(24):
        flags.switches[i] = 1
    flags.switches[0] = 1
    out = _NrlmsiseOutput()
    inp.ap_a = None

    density = np.full(n, np.nan)

    for i in tqdm(range(n), desc="Density (DLL)", colour="green"):
        if not valid[i]:
            continue

        inp.year = int(years[i])
        inp.doy = int(doys[i])
        inp.sec = float(secs_in_day[i])
        inp.alt = float(alt[i])
        inp.g_lat = float(lat[i])
        inp.g_long = float(lon[i])
        inp.lst = float(lst_arr[i])
        inp.f107A = float(f107a_arr[i])
        inp.f107 = float(f107_arr[i])
        inp.ap = float(ap_arr[i])

        fn(ctypes.byref(inp), ctypes.byref(flags), ctypes.byref(out))

        rho = float(out.d[5])
        if rho > 0.0 and math.isfinite(rho):
            density[i] = rho

    return density