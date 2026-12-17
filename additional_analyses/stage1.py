"""Stage 1: do the two storm size metrics disagree more or less as temperature rises?

Analysis 1  Figure 7a coloured by temperature          -> figures/figure7_revised
Analysis 2  ln(RE/RA) against temperature              -> figures/figure7_revised, figure_S1_nonlinearity
Analysis 3  Temperature sensitivities of RE and RA     -> figures/figure_S2_sensitivities
"""
from shared import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.nonparametric.smoothers_lowess import lowess

plt.rcParams.update({'font.size': 9, 'axes.labelsize': 10, 'axes.titlesize': 10, 'legend.fontsize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
                     'savefig.dpi': 600, 'mathtext.default': 'regular'})
TLABEL = {'Tair': 'Surface air temperature, $T_{air}$ (°C)', 'Tdew': 'Dew point temperature, $T_{dew}$ (°C)'}
BLUE, RED, DARK = '#1f77b4', '#c1442e', '#222222'


def save_figure(fig, name):
    for ending in ('pdf', 'png'):
        fig.savefig(FIGURES / f'{name}.{ending}', bbox_inches='tight')
    plt.close(fig)


def save_table(rows, name):
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / f'{name}.csv', index=False, float_format='%.6g')
    return table


def ptext(p):
    return '$p$ < 0.001' if p < 0.001 else f'$p$ = {p:.3f}' if p < 0.1 else f'$p$ = {p:.2f}'


def letter(ax, text):
    ax.text(-0.13, 1.03, text, transform=ax.transAxes, fontsize=11, fontweight='bold')


# ---------------------------------------------------------------- Analysis 1
def correlations(ev):
    """Agreement between the two metrics for the Figure 7a events."""
    rng, rows = np.random.default_rng(SEED), []
    codes = pd.factorize(ev.system)[0]
    members = [np.flatnonzero(codes == g) for g in range(codes.max() + 1)]
    draws = [np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))]) for _ in range(N_BOOT)]
    for label, x, y in (('RE vs sqrt(area)', ev.sqrt_area.values, ev.RE.values), ('ln(RE) vs ln(RA)', ev.lnRA.values, ev.lnRE.values)):
        for name, f in (('Pearson', stats.pearsonr), ('Spearman', stats.spearmanr)):
            r, p = f(x, y)
            if name == 'Pearson':
                b = [np.corrcoef(x[i], y[i])[0, 1] for i in draws]
            else:
                b = [np.corrcoef(stats.rankdata(x[i]), stats.rankdata(y[i]))[0, 1] for i in draws]
            lo, hi = np.percentile(b, [2.5, 97.5])
            rows.append(dict(pair=label, method=name, n=len(ev), r=r, boot_lo=lo, boot_hi=hi, p=p, shared_variance=r**2))
    return save_table(rows, 'correlations')


# ---------------------------------------------------------------- Analysis 2
def disagreement(ev):
    rows = []
    for k in TEMPS:
        f = ols(ev.D, ev[k], ev.system)
        rows.append(dict(temperature=k, **{c: f[c] for c in ('n', 'n_systems', 'intercept', 'slope', 'lo', 'hi', 'p', 'lo_iid', 'hi_iid', 'p_iid', 'r2')},
                         pct_per_degC=pct(f['slope']), pct_lo=pct(f['lo']), pct_hi=pct(f['hi']),
                         mean_D=ev.D.mean(), median_D=ev.D.median(), sd_D=ev.D.std()))
    return save_table(rows, 'disagreement_vs_temperature')


def figure7(ev, cor):
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 6.4))
    coef, pvalue = cor[cor.pair == 'RE vs sqrt(area)'].set_index('method').r, cor[cor.pair == 'RE vs sqrt(area)'].set_index('method').p
    xlim, ylim = (0, 235), (0, 53)                     # the space above 40 km holds the text
    for ax, k, tag in zip(axes[0], TEMPS, ('(a)', '(b)')):
        lo, hi = np.percentile(ev[k], [2, 98])
        s = ax.scatter(ev.sqrt_area, ev.RE, c=ev[k], s=7, cmap='viridis', vmin=lo, vmax=hi, linewidths=0, alpha=0.85, rasterized=True)
        ax.plot([0, 41 * np.sqrt(np.pi)], [0, 41], '--', color=DARK, lw=0.9, label='$R_E$ = $R_A$')
        ax.set(xlim=xlim, ylim=ylim, xlabel=r'Square root of object area, $\sqrt{A}$ (km)', ylabel='Effective radius, $R_E$ (km)')
        fig.colorbar(s, ax=ax, extend='both', pad=0.02).set_label(TLABEL[k], fontsize=8.5)
        both = 'both $p$ < 0.001' if pvalue.max() < 0.001 else f"{ptext(pvalue['Pearson'])}, {ptext(pvalue['Spearman'])}"
        ax.text(0.99, 1.0, f"$n$ = {len(ev)}\nPearson $r$ = {coef['Pearson']:.2f}\nSpearman $\\rho$ = {coef['Spearman']:.2f}\n{both}",
                transform=ax.transAxes, ha='right', va='top', fontsize=7.5, linespacing=1.1)
        ax.set_yticks(range(0, 41, 10))
        ax.legend(loc='upper left', frameon=False, borderaxespad=0, handlelength=1.5)
        letter(ax, tag)
    for ax, k, tag in zip(axes[1], TEMPS, ('(c)', '(d)')):
        f = ols(ev.D, ev[k], ev.system)
        grid = np.linspace(ev[k].min(), ev[k].max(), 100)
        line = f['model'].get_prediction(sm.add_constant(grid)).summary_frame(alpha=0.05)
        ax.axhline(0, color=DARK, ls='--', lw=0.9)
        ax.scatter(ev[k], ev.D, s=6, color=BLUE, alpha=0.35, linewidths=0, rasterized=True)
        ax.fill_between(grid, line['mean_ci_lower'], line['mean_ci_upper'], color=RED, alpha=0.3, lw=0)
        ax.plot(grid, line['mean'], color=RED, lw=1.6)
        ax.set(xlabel=TLABEL[k], ylabel='Relative disagreement, ln($R_E$/$R_A$)', ylim=(-7, 4.8), yticks=range(-6, 4, 2))
        ax.text(0.99, 0.99, f"slope = {f['slope']:.3f} °C$^{{-1}}$ [{f['lo']:.3f}, {f['hi']:.3f}]\n{ptext(f['p'])}, $R^2$ = {f['r2']:.3f}, $n$ = {f['n']}".replace('-0.', '−0.'),
                transform=ax.transAxes, ha='right', va='top', fontsize=7.5)
        letter(ax, tag)
    fig.tight_layout(w_pad=1.8, h_pad=1.5)
    save_figure(fig, 'figure7_revised')


def binned(y, t, codes, weights, bins):
    which = pd.qcut(t, bins, labels=False).values
    rows = []
    for b in range(bins):
        m = which == b
        sums = np.zeros((weights.shape[1], 2))
        np.add.at(sums, codes[m], np.column_stack([y[m], np.ones(m.sum())]))
        s = weights @ sums
        lo, hi = np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])
        rows.append((np.mean(t[m]), y[m].mean(), lo, hi, int(m.sum())))
    return np.array(rows)


def nonlinearity(ev):
    """Equal-count bins, LOWESS curves and tests for curvature."""
    rng = np.random.default_rng(SEED)
    codes = pd.factorize(ev.system)[0]
    weights = resample(codes.max() + 1, rng)
    tests, bin_rows = [], []
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 6.0), sharex='col')
    styles = {'D': (RED, 'ln($R_E$/$R_A$)'), 'lnRE': (BLUE, 'ln($R_E$)'), 'lnRA': ('#d98c00', 'ln($R_A$)')}
    for j, k in enumerate(TEMPS):
        t = ev[k].reset_index(drop=True)
        for metric, (colour, name) in styles.items():
            ax = axes[0 if metric == 'D' else 1, j]
            y = ev[metric].values - (0 if metric == 'D' else ev[metric].mean())
            b = binned(y, t, codes, weights, 10)
            bin_rows += [dict(metric=metric, temperature=k, T_mean=r[0], mean=r[1], lo=r[2], hi=r[3], n=int(r[4])) for r in b]
            smooth = lowess(y, t, frac=0.5, it=0)       # no down-weighting, so it follows the bin means
            f = ols(y, t, ev.system)
            ax.errorbar(b[:, 0], b[:, 1], yerr=[b[:, 1] - b[:, 2], b[:, 3] - b[:, 1]], fmt='o', ms=4, color=colour, capsize=2, lw=1, label=f'{name}, bin mean and 95% CI')
            ax.plot(smooth[:, 0], smooth[:, 1], color=colour, lw=1.6, label='LOWESS' if metric == 'D' else None)
            ax.plot(t.sort_values(), f['intercept'] + f['slope'] * t.sort_values(), ':', color=DARK if metric == 'D' else colour, lw=1.3, label='Linear fit' if metric == 'D' else None)
            z = (t - t.mean()) / t.std()
            X = np.column_stack([np.ones(len(z)), z, z**2, z**3])
            quad = sm.OLS(y, X[:, :3]).fit(cov_type='cluster', cov_kwds={'groups': codes}, use_t=True)
            cubic = sm.OLS(y, X).fit(cov_type='cluster', cov_kwds={'groups': codes}, use_t=True)
            tests.append(dict(metric=metric, temperature=k, quadratic_coef=quad.params[2], p_quadratic=quad.pvalues[2],
                              p_quadratic_and_cubic=float(cubic.f_test(np.eye(4)[2:]).pvalue), r2_linear=f['r2'], r2_cubic=cubic.rsquared))
        axes[0, j].axhline(0, color=DARK, ls='--', lw=0.8)
        axes[1, j].axhline(0, color='0.6', lw=0.8)
        axes[0, j].legend(frameon=False, loc='center', bbox_to_anchor=(0.5, 0.7), fontsize=7.5)
        axes[1, j].legend(frameon=False, loc='upper center', fontsize=7.5)
        axes[1, j].set_xlabel(TLABEL[k])
        axes[0, j].set_ylabel('Relative disagreement, ln($R_E$/$R_A$)')
        axes[1, j].set_ylabel('Departure from mean log radius')
    for row in axes:
        lims = [min(a.get_ylim()[0] for a in row), max(a.get_ylim()[1] for a in row)]
        [a.set_ylim(lims) for a in row]
    for ax, tag in zip(axes.ravel(), ('(a)', '(b)', '(c)', '(d)')):
        letter(ax, tag)
    fig.tight_layout()
    save_figure(fig, 'figure_S1_nonlinearity')
    save_table(bin_rows, 'binned_means')
    return save_table(tests, 'nonlinearity_tests')


# ---------------------------------------------------------------- Analysis 3
def compare(ev, t, sample, temperature, rng, **extra):
    """Sensitivities of both metrics for the same events, the same temperatures and one mask."""
    use = ev[np.isfinite(ev[['lnRE', 'lnRA', 'D']]).all(axis=1) & np.isfinite(t)]
    t = t.loc[use.index]
    codes = pd.factorize(use.system)[0]
    Y = use[['lnRE', 'lnRA', 'lnA', 'D']].values
    b_system = boot_slopes(Y, t, codes, resample(codes.max() + 1, rng))
    b_event = boot_slopes(Y, t, np.arange(len(use)), resample(len(use), rng))
    fits, rows = {}, []
    for i, (metric, scale) in enumerate((('RE', 'radius'), ('RA', 'radius'), ('area', 'area'), ('RE/RA (delta beta)', 'radius ratio'))):
        f = fits[metric] = ols(Y[:, i], t, use.system)
        lo, hi, p = boot_summary(b_system[:, i])
        lo1, hi1, p1 = boot_summary(b_event[:, i])
        rows.append(dict(sample=sample, temperature=temperature, quantity=metric, scale=scale, **extra, n=f['n'], n_systems=f['n_systems'],
                         beta=f['slope'], beta_lo=f['lo'], beta_hi=f['hi'], pct=pct(f['slope']), pct_lo=pct(f['lo']), pct_hi=pct(f['hi']),
                         p=f['p'], p_iid=f['p_iid'], p_hc3=f['p_hc3'], boot_pct_lo=pct(lo), boot_pct_hi=pct(hi), boot_p=p,
                         boot_event_pct_lo=pct(lo1), boot_event_pct_hi=pct(hi1), boot_event_p=p1))
    d = fits['RE/RA (delta beta)']
    assert abs(d['slope'] - (fits['RE']['slope'] - fits['RA']['slope'])) < 1e-10
    lo90, hi90 = np.percentile(b_system[:, 3], [5, 95])
    rows[-1].update(identity_error=d['slope'] - (fits['RE']['slope'] - fits['RA']['slope']),
                    smallest_equivalence_margin_pct=max(abs(pct(lo90)), abs(pct(hi90))), detectable_difference_pct=pct(2.8 * d['se']))
    return rows


def sensitivities(tables):
    rng, rows = np.random.default_rng(SEED), []
    fig7a = tables['Tdew'][tables['Tdew'].fig7a]
    for k in TEMPS:
        rows += compare(fig7a, fig7a[k], 'Figure 7a events', k, rng)
    for k in TEMPS:
        ev = tables[k][tables[k].fig4b]
        rows += compare(ev, ev[k], 'Figure 4b extremes', k, rng)
    return save_table(rows, 'sensitivities')


def robustness(tables):
    """The same comparison with other samples, temperatures and storm-system definitions."""
    rng, rows = np.random.default_rng(SEED), []
    for k in TEMPS:
        everything = tables['Tdew']
        a = everything[everything.fig7a]
        b = tables[k][tables[k].fig4b]
        cases = [('Figure 7a events', a, k), ('All common events', everything, k), ('7a, temperature of the field that gave RE', a, f'{k}_field'),
                 ('7a, temperature nearest the object', a, f'{k}_object'), ('7a, object within 30 km of a gauge', a[a.d_match <= 30], k),
                 ('7a, without RE < 1 km', a[a.RE >= 1], k),
                 ('Figure 4b extremes', b, k), ('4b, temperature of the field that gave RE', b, f'{k}_field'), ('4b, temperature nearest the object', b, f'{k}_object'),
                 ('4b, without the events left out of 7a', b[b.fig7a], k)]
        for label, ev, t in cases:
            r = {x['quantity']: x for x in compare(ev, ev[t], label, k, rng)}
            d = r['RE/RA (delta beta)']
            rows.append(dict(temperature=k, case=label, n=d['n'], **{f'{m}_{c}': r[m][c] for m in ('RE', 'RA') for c in ('pct', 'boot_pct_lo', 'boot_pct_hi', 'p')},
                             delta_pct=d['pct'], boot_lo=d['boot_pct_lo'], boot_hi=d['boot_pct_hi'], p=d['p'], boot_p=d['boot_p']))
        for name, ev in (('7a', a), ('4b', b)):
            for gap in (6, 12, 48):
                other = ev.assign(system=storm_systems(tables['Tair'].index, gap).reindex(ev.index).values)
                d = compare(other, other[k], '', k, rng)[-1]
                rows.append(dict(temperature=k, case=f'{name}, storm systems split at {gap} h', n=d['n'], delta_pct=d['pct'], boot_lo=d['boot_pct_lo'],
                                 boot_hi=d['boot_pct_hi'], p=d['p'], boot_p=d['boot_p']))
            season = pd.get_dummies(ev.month % 12 // 3, drop_first=True).astype(float).values
            m = sm.OLS(ev[['D']].values, np.column_stack([np.ones(len(ev)), ev[k], season])).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(ev.system)[0]}, use_t=True)
            rows.append(dict(temperature=k, case=f'{name}, adjusted for season', n=len(ev), delta_pct=pct(m.params[1]), boot_lo=pct(m.conf_int()[1][0]), boot_hi=pct(m.conf_int()[1][1]), p=m.pvalues[1]))
            m = sm.OLS(ev[['D']].values, np.column_stack([np.ones(len(ev)), ev[k], np.log(ev.pmax_gauge)])).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(ev.system)[0]}, use_t=True)
            rows.append(dict(temperature=k, case=f'{name}, adjusted for ln(peak rain at the centre)', n=len(ev), delta_pct=pct(m.params[1]), boot_lo=pct(m.conf_int()[1][0]), boot_hi=pct(m.conf_int()[1][1]), p=m.pvalues[1]))
            q = stats.theilslopes(ev.D, ev[k])
            rows.append(dict(temperature=k, case=f'{name}, Theil-Sen slope (no clustering)', n=len(ev), delta_pct=pct(q[0]), boot_lo=pct(q[2]), boot_hi=pct(q[3])))
    return save_table(rows, 'robustness')


def event_definition_checks(tables):
    """How the saved events pair a rain field with a temperature and with a radar object."""
    xloc, yloc = (np.asarray(pd.read_pickle(PAPER_PKL / f'{v}loc_list.pkl'), float) for v in 'xy')
    rows = []
    for k in TEMPS:
        b = tables[k][tables[k].fig4b]
        dt = (b[k] - b[f'{k}_object']).abs()
        rows += [dict(sample=f'Figure 4b, {k}', check='events whose two metrics had different temperatures in the paper', value=int((dt > 1e-6).sum()), n=len(b)),
                 dict(sample=f'Figure 4b, {k}', check='mean absolute difference between the two temperatures (degC)', value=dt.mean(), n=len(b))]
    ev = tables['Tdew'][tables['Tdew'].fig7a]
    all_d = np.hypot(ev.Centroid_X.values[:, None] - xloc, ev.Centroid_Y.values[:, None] - yloc)
    assert (np.abs(all_d - ev.d_match.values[:, None]).min(axis=1) < 0.01).all()      # coordinates as in the paper's code
    d = all_d[np.arange(len(ev)), ev.RE_station]
    outside = d > np.sqrt(ev.area / (np.pi * ev.aspectratio)).values                  # beyond the longest half-axis of the ellipse
    r = [stats.pearsonr(ev.sqrt_area[m], ev.RE[m]) for m in (~outside, outside)]
    rows += [dict(sample='Figure 7a', check='median distance from central station to object centroid (km)', value=np.median(d), n=len(ev)),
             dict(sample='Figure 7a', check='events with the central station beyond the longest half-axis of the paired object', value=int(outside.sum()), n=len(ev)),
             dict(sample='Figure 7a', check='Pearson r of RE and sqrt(area), station within the half-axis', value=r[0][0], n=int((~outside).sum())),
             dict(sample='Figure 7a', check='Pearson r of RE and sqrt(area), station beyond the half-axis', value=r[1][0], n=int(outside.sum()))]
    return save_table(rows, 'event_definition_checks')


def selection_and_definition(tables):
    """Split the gap between the two methods of Figure 4 into selection, temperature and definition steps."""
    rng, rows, check = np.random.default_rng(SEED), [], []
    objects, points = load('rad_all'), load('wasko_list')
    for k in TEMPS:
        o = objects[LIST[k]]
        o = extreme(o[o.t_match.notna()], 'Ismax', 't_match')
        o = o[o.d_match <= 30]
        p = extreme(points[LIST[k]].reset_index(drop=True), 'max_precip', 'temp')
        c = tables[k][tables[k].fig4b]
        shown = tables['Tdew'][tables['Tdew'].fig7a]
        samples = {'RA, all objects': (0.5 * np.log(o.area / np.pi), o.t_match, o.DateTime),
                   'RA, common events, object temperature': (c.lnRA, c[f'{k}_object'], c.index),
                   'RA, common events': (c.lnRA, c[k], c.index), 'RE, common events': (c.lnRE, c[k], c.index),
                   'RE, all fields': (np.log(p.RE), p.temp, p.DateTime),
                   'RA, Figure 7a events': (shown.lnRA, shown[k], shown.index), 'RE, Figure 7a events': (shown.lnRE, shown[k], shown.index)}
        systems = storm_systems(np.concatenate([pd.DatetimeIndex(s[2]).values for s in samples.values()]))
        weights = resample(systems.max() + 1, rng)
        slope, boot = {}, {}
        for name, (y, t, times) in samples.items():
            y, t = np.asarray(y, float), np.asarray(t, float)
            slope[name] = np.polyfit(t, y, 1)[0]
            boot[name] = boot_slopes(y, t, systems.reindex(pd.DatetimeIndex(times)).values, weights)[:, 0]
            lo, hi, pv = boot_summary(boot[name])
            rows.append(dict(temperature=k, item=name, kind='sensitivity', n=len(y), pct=pct(slope[name]), lo=pct(lo), hi=pct(hi), boot_p=pv))
            if 'Figure 7a' not in name:
                check.append(dict(temperature=k, item=name, n=len(y), published_code_pct=pct(slope[name] / 2 if name.startswith('RE') else slope[name])))
        names = list(samples)
        steps = [('Event selection, object side', names[1], names[0]), ('Temperature assignment', names[2], names[1]),
                 ('Size definition (RE minus RA)', names[3], names[2]), ('Event selection, point side', names[4], names[3]),
                 ('Total gap between the methods', names[4], names[0]),
                 ('Choosing extremes among common events, RA', names[2], names[5]), ('Choosing extremes among common events, RE', names[3], names[6])]
        for label, new, old in steps:
            lo, hi, pv = boot_summary(boot[new] - boot[old])
            rows.append(dict(temperature=k, item=label, kind='step', pct=100 * (slope[new] - slope[old]), lo=100 * lo, hi=100 * hi, boot_p=pv))
        # The hypothesis itself: is the selection step larger in size than the definition step?
        sel, dfn = (lambda d: np.abs(d[names[1]] - d[names[0]])), (lambda d: np.abs(d[names[3]] - d[names[2]]))
        diff = sel(boot) - dfn(boot)
        rows.append(dict(temperature=k, item='|object-side selection| minus |size definition|', kind='test', pct=100 * (sel(slope) - dfn(slope)),
                         lo=100 * np.percentile(diff, 2.5), hi=100 * np.percentile(diff, 97.5), boot_p=2 * min((diff <= 0).mean(), (diff >= 0).mean())))
    save_table(check, 'check_figure4_reproduction')
    return save_table(rows, 'selection_vs_definition')


def sensitivity_figure(s):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.4), gridspec_kw={'width_ratios': [1.45, 1]})
    styles = {'RE': (BLUE, 'o', 'Effective radius $R_E$'), 'RA': ('#d98c00', 's', 'Equivalent radius $R_A$'), 'area': ('0.45', 'D', 'Object area $A$')}
    labels, y = [], 0
    for sample in s['sample'].unique():
        for k in TEMPS:
            part = s[(s['sample'] == sample) & (s.temperature == k)].set_index('quantity')
            for i, (q, (colour, marker, name)) in enumerate(styles.items()):
                r = part.loc[q]
                axes[0].errorbar(r.pct, y + 0.22 - 0.22 * i, xerr=[[r.pct - r.boot_pct_lo], [r.boot_pct_hi - r.pct]], fmt=marker, ms=4.5, color=colour, capsize=2, lw=1.1, label=name if y == 0 else None)
            r = part.loc['RE/RA (delta beta)']
            axes[1].errorbar(r.pct, y, xerr=[[r.pct - r.boot_pct_lo], [r.boot_pct_hi - r.pct]], fmt='o', ms=5, color=RED, capsize=2, lw=1.2)
            labels.append(f"{sample}\n{'$T_{air}$' if k == 'Tair' else '$T_{dew}$'}, $n$ = {int(r.n)}")
            y -= 1
    for ax, tag in zip(axes, ('(a)', '(b)')):
        ax.axvline(0, color=DARK, ls='--', lw=0.9)
        ax.set_ylim(y + 0.5, 0.5)
        ax.set_yticks(range(0, y, -1))
        ax.text(0, 1.03, tag, transform=ax.transAxes, fontsize=11, fontweight='bold')
    axes[0].set_yticklabels(labels)
    axes[1].set_yticklabels([])
    axes[0].set_xlabel('Temperature sensitivity (% °C$^{-1}$)')
    axes[1].set_xlabel('Change of $R_E$/$R_A$ (% °C$^{-1}$)')
    axes[0].legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1.2), ncol=3, fontsize=7.5, columnspacing=1, handletextpad=0.2)
    fig.tight_layout()
    save_figure(fig, 'figure_S2_sensitivities')


def main():
    for folder in (DATA, FIGURES, RESULTS):
        folder.mkdir(exist_ok=True)
    tables = common_events()
    for k in TEMPS:
        tables[k].to_csv(DATA / f'common_events_{k}_list.csv', float_format='%.6g')
    everything = tables['Tdew']
    ev = everything[everything.fig7a]
    bad = {c: int((~np.isfinite(everything[c]) | (everything[c] <= 0)).sum()) for c in ('RE', 'area')}
    save_table([dict(step='Common events in the dew point list', n=len(everything)), dict(step='RE zero, negative, missing or infinite', n=bad['RE']),
                dict(step='Area zero, negative, missing or infinite', n=bad['area']), dict(step='Air temperature missing', n=int(everything.Tair.isna().sum())),
                dict(step='Dew point missing', n=int(everything.Tdew.isna().sum())), dict(step='Left out by the Figure 7a rule (RE 1-2 km, stations 14 and 6)', n=int((~everything.fig7a).sum())),
                dict(step='Events analysed', n=len(ev)), dict(step='Storm systems among them', n=ev.system.nunique())], 'exclusions')
    assert ev[['D', 'Tair', 'Tdew']].notna().all().all()
    cor = correlations(ev)
    dis = disagreement(ev)
    figure7(ev, cor)
    non = nonlinearity(ev)
    sen = sensitivities(tables)
    sensitivity_figure(sen)
    rob = robustness(tables)
    event_definition_checks(tables)
    dec = selection_and_definition(tables)
    return cor, dis, non, sen, rob, dec


if __name__ == '__main__':
    main()
