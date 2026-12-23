"""Number formatting shared by every table generator.
Interval ends of ratios that lie within 0.005 of 1 are printed to 3 decimals, so a reader can see on which side of 1 they
fall; whether an interval includes 1 is always decided from the unrounded values (side_of_1)."""
import numpy as np, pandas as pd

NEAR = 0.005

def near_1(x): return bool(pd.notna(x) and abs(float(x) - 1) < NEAR)

def end(x, nd=2):
    """One interval end of a ratio: nd decimals, or 3 when within 0.005 of 1."""
    if pd.isna(x): return ''
    return f'{x:.3f}' if near_1(x) else f'{x:.{nd}f}'

def rci(lo, hi, sep='–', nd=2):
    return f'{end(lo, nd)}{sep}{end(hi, nd)}'

def side_of_1(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return np.where(hi < 1, 'below 1', np.where(lo > 1, 'above 1', 'includes 1'))
