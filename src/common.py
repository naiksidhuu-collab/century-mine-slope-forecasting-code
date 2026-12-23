import os, numpy as np, pandas as pd
H = {'6h': 1, '24h': 4, '72h': 12}          # horizon -> steps of 6 h
STEPS_PER_DAY = 4
NOISE_V = 1.0
KIN = ['v_6h', 'v_1d', 'v_3d', 'v_7d', 'a_1d', 'a_3d', 'inv_v', 'inv_v_slope', 'h_since_onset', 'd_total', 'age_h']
SPA = ['E', 'N', 'H', 'v_nbr']
RAIN = ['rain_1d', 'rain_3d', 'rain_7d', 'rain_14d']
SEIS = ['ev_n_1d', 'ev_n_7d', 'ev_pot_1d', 'ev_pot_7d', 'h_since_blast']
DVV = ['dvv', 'dvv_rate']
GROUPS = {'kinematic': KIN, 'spatial': SPA, 'rain': RAIN, 'seismic': SEIS, 'dvv': DVV}
ALL = KIN + SPA + RAIN + SEIS + DVV
WINDOWS = [('2014-02-01', '2014-02-23'), ('2014-02-23', '2014-03-10'), ('2014-03-10', '2014-04-01'),
           ('2014-04-01', '2014-05-01'), ('2014-05-01', '2014-06-01'), ('2014-06-01', '2014-07-01'), ('2014-07-01', '2014-08-07')]

def cv_pred(df, k):
    v = df.v_1d.fillna(df.v_3d).fillna(0.0)
    return v * k / STEPS_PER_DAY

IV_CAP = 10.0   # inverse-velocity forecasts never exceed IV_CAP x the initial velocity

def iv_core(v0, b, k, vmin=3 * NOISE_V, cap=IV_CAP, legacy=None):
    """Inverse-velocity (Fukuzono) extrapolation: 1/v(tau) = u0 + b*tau with u0 = 1/v0, b < 0 when accelerating.
    Displacement over the horizon = integral of v. Velocity is capped at cap * v0: the cap is reached at
    tau_c = u0 * (1/cap - 1) / b, where 1/(u0 + b*tau_c) = cap * v0, and velocity stays at cap * v0 after tau_c.
    Falls back to constant velocity when not accelerating or when v0 <= vmin. Returns (displacement, applied mask).
    legacy=True (or environment IV_LEGACY=1) reproduces the pre-review version: integrate to 0.99 x the predicted
    failure time, then cap * v0, total capped at cap * v0 * T; its velocity just before 0.99 x failure time can reach
    about 100 * v0. Kept only to compare old and new numbers."""
    if legacy is None: legacy = os.environ.get('IV_LEGACY') == '1'
    T = k / STEPS_PER_DAY; v0 = np.asarray(v0, float); b = np.asarray(b, float)
    out = v0 * T
    m = (v0 > vmin) & np.isfinite(b) & (b < 0)
    u0 = 1 / v0[m]; bm = b[m]
    if legacy:
        Tc = np.minimum(T, 0.99 * (-u0 / bm))
        disp = np.log((u0 + bm * Tc) / u0) / bm + np.maximum(T - Tc, 0) * cap * v0[m]
        out[m] = np.minimum(disp, cap * v0[m] * T)
        return out, m
    tc = u0 * (1 / cap - 1) / bm                         # > 0 because b < 0
    Te = np.minimum(T, tc)
    disp = np.log((u0 + bm * Te) / u0) / bm              # integral of 1/(u0 + b tau) from 0 to min(T, tau_c)
    disp += np.maximum(T - tc, 0) * cap * v0[m]          # after tau_c: velocity held at cap * v0
    out[m] = disp
    return out, m

def iv_pred(df, k, legacy=None):
    """Inverse-velocity forecast with the default settings (1-day velocity, else 3-day; 3-day slope; 3 mm/day; 10x cap)."""
    return iv_core(df.v_1d.fillna(df.v_3d).fillna(0.0).values, df.inv_v_slope.values, k, legacy=legacy)[0]


SPEED_LABELS = ['<3', '3-10', '>=10', 'unknown']
def speed_class(v_1d):
    """Speed class at the forecast origin from |v_1d| (mm/day): [0, 3), [3, 10), [10, inf); 'unknown' when v_1d is missing."""
    v = pd.Series(np.abs(np.asarray(v_1d, float)))
    c = pd.cut(v, [0, 3, 10, np.inf], right=False, labels=SPEED_LABELS[:3]).astype(object)
    return c.where(v.notna(), 'unknown').values

def mae(e): return float(np.mean(np.abs(e)))
def rmse(e): return float(np.sqrt(np.mean(np.square(e))))

def dm_test(loss_a, loss_b, times, lag):
    """Diebold-Mariano on the time series of cross-prism mean loss differential (a - b), Newey-West HAC.
    Negative statistic = model a has lower loss."""
    d = pd.Series(loss_a - loss_b).groupby(np.asarray(times)).mean().values
    n = len(d); dbar = d.mean(); dc = d - dbar
    gam = [np.sum(dc[l:] * dc[:n - l]) / n for l in range(lag + 1)]
    var = gam[0] + 2 * sum((1 - l / (lag + 1)) * gam[l] for l in range(1, lag + 1))
    stat = dbar / np.sqrt(var / n) if var > 0 else np.nan
    from scipy.stats import norm
    return float(stat), float(2 * (1 - norm.cdf(abs(stat)))) if np.isfinite(stat) else np.nan, n
