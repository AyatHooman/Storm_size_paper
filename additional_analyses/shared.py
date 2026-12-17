"""Shared code for the additional analyses: event samples, storm systems, regression and bootstrap.

Only reads the paper's tables. Everything is written inside this folder.
"""
import sys
import warnings
from pathlib import Path

sys.dont_write_bytecode = True          # leave no cache files in the original code folder
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from preprocessing.config import PUBLISHED_EVENTS as PAPER_EVENTS, PUBLISHED_PKL as PAPER_PKL

DATA, FIGURES, RESULTS = HERE / 'data', HERE / 'figures', HERE / 'results'
SEED = 20261217
N_BOOT = 10_000
GAP_HOURS = 24                          # events closer than this belong to one storm system
TEMPS = ('Tair', 'Tdew')
LIST = {'Tdew': 0, 'Tair': 1}           # order of the saved lists


def load(name):
    return pd.read_pickle(PAPER_EVENTS / f'{name}.pkl')


def pct(beta):
    """Log-linear slope as a percentage change per degree Celsius."""
    return 100 * (np.exp(beta) - 1)


def storm_systems(times, gap_hours=GAP_HOURS):
    """Number the storm systems: a new one starts after a gap longer than gap_hours."""
    hours = pd.DatetimeIndex(np.unique(pd.DatetimeIndex(times).values))
    number = np.r_[0, np.cumsum(np.diff(hours.values) > np.timedelta64(gap_hours, 'h'))]
    return pd.Series(number, index=hours)


def extreme(events, pmax, temperature, q=0.9):
    """The paper's selection: events above the 90% quantile regression of peak rain on temperature."""
    fit = smf.quantreg(f'{pmax} ~ {temperature}', events).fit(q=q)
    return events[events[pmax] > fit.predict(events[temperature])]


def add_sizes(ev):
    ev[['RE', 'area']] = ev[['RE', 'area']].astype('float64')      # the saved RE has 32-bit precision
    ev['RA'] = np.sqrt(ev.area / np.pi)
    ev['lnRE'], ev['lnRA'], ev['lnA'] = np.log(ev.RE), np.log(ev.RA), np.log(ev.area)
    ev['D'] = np.log(ev.RE / ev.RA)
    return ev


def common_events():
    """The paper's common events, one table per temperature list.

    T         24 h mean temperature at the gauges, as used for the point-based bars of Figure 4b
    T_object  24 h mean temperature at the gauge nearest the object centroid (object bars of Figure 4b)
    T_field   24 h mean temperature at the central station of the field that supplied RE. The paper took
              the highest value of each column over simultaneous fields, so T can come from another field.
    """
    tables, points = load('loch_wasko_list'), load('wasko_list')
    systems = storm_systems(tables[LIST['Tair']].index)     # contains every hour of the Tdew list
    by_station = {k: points[LIST[k]].drop_duplicates(['DateTime', 'station']).set_index(['DateTime', 'station']).temp
                  for k in TEMPS}
    out = {}
    for name in TEMPS:
        c = tables[LIST[name]]
        p = points[LIST[name]].reset_index(drop=True)
        own = p.loc[p.groupby('DateTime').RE.idxmax()].set_index('DateTime').reindex(c.index)
        ev = c[['RE', 'area', 'aspectratio', 'Ismax', 'Iave', 'Centroid_X', 'Centroid_Y', 'label', 'd_match',
                'pmax_gauge', 'sqrt_area']].copy()
        ev['RE_station'] = own.station.astype(int)
        ev['system'] = systems.reindex(c.index).values
        ev['month'] = c.index.month
        # The rule of the original Figure 7a: leave out RE of 1-2 km centred on stations 14 and 6.
        ev['fig7a'] = ~(c.RE.between(1, 2) & c.central_station.isin([14, 6]))
        for k in TEMPS:
            other = tables[LIST[k]]
            ev[k] = other.t_match_gauge.reindex(c.index)
            ev[f'{k}_object'] = other.t_match.reindex(c.index)
            ev[f'{k}_field'] = by_station[k].reindex(pd.MultiIndex.from_arrays([c.index, ev.RE_station])).values
        chosen = c[c.t_match_gauge.notna() & c.t_match.notna()]
        chosen = extreme(chosen, 'pmax_gauge', 't_match_gauge')
        ev['fig4b'] = ev.index.isin(chosen[chosen.d_match <= 30].index)
        out[name] = add_sizes(ev)
    return out


def ols(y, t, groups):
    """OLS slope with confidence intervals that allow for dependence within storm systems."""
    y, t = np.asarray(y, float), np.asarray(t, float)
    codes = pd.factorize(np.asarray(groups))[0]
    plain = sm.OLS(y, sm.add_constant(t)).fit()
    robust = plain.get_robustcov_results('cluster', groups=codes, use_t=True)
    (lo, hi), (lo0, hi0) = robust.conf_int()[1], plain.conf_int()[1]
    return dict(n=len(y), n_systems=codes.max() + 1, intercept=plain.params[0], slope=plain.params[1],
                lo=lo, hi=hi, p=robust.pvalues[1], se=robust.bse[1], lo_iid=lo0, hi_iid=hi0,
                p_iid=plain.pvalues[1], p_hc3=plain.get_robustcov_results('HC3').pvalues[1], r2=plain.rsquared, model=robust)


def resample(n_groups, rng, n_boot=N_BOOT):
    """How often each group is drawn in each bootstrap replicate."""
    return rng.multinomial(n_groups, np.full(n_groups, 1 / n_groups), size=n_boot)


def boot_slopes(Y, t, codes, weights):
    """Slopes of every column of Y on t in each replicate. Pairs stay together because rows do."""
    Y, t = np.asarray(Y, float).reshape(len(t), -1), np.asarray(t, float)
    t, k = t - t.mean(), Y.shape[1]
    columns = np.column_stack([np.ones(len(t)), t, t**2, Y, Y * t[:, None]])
    sums = np.zeros((weights.shape[1], columns.shape[1]))
    np.add.at(sums, np.asarray(codes), columns)
    s = weights @ sums
    n, st = s[:, :1], s[:, 1:2]
    return (s[:, 3 + k:] - st * s[:, 3:3 + k] / n) / (s[:, 2:3] - st**2 / n)


def boot_summary(b):
    """95% percentile interval and two-sided p-value of bootstrap estimates."""
    lo, hi = np.percentile(b, [2.5, 97.5])
    p = 2 * min((np.sum(b <= 0) + 1), (np.sum(b >= 0) + 1)) / (len(b) + 1)
    return lo, hi, min(p, 1.0)
