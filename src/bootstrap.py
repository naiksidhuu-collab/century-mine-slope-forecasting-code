"""The one bootstrap used for every confidence interval in the paper.

Two-way block bootstrap: prisms are resampled with replacement within their spatial cluster (KMeans, forecast.py), and
3-day calendar blocks, anchored at 2014-02-01 and split at the regime edges (23 Feb and 1 Apr 2014), are resampled with
replacement within each regime. A forecast's weight in a replicate is (times its prism was drawn) x (times its block was
drawn). 2,000 replicates.

The replicate weights are drawn ONCE for each (horizon, regime) key from one global seed, over a fixed universe (every
prism in prism_clusters.csv, every block in the test period), and reused for every model, every reference, both
validation designs and every script. 'all' (the three regimes pooled) has its own key and its own draw, with blocks
still resampled within each regime. The key's draw does not depend on the order in which keys are requested, because each
key gets its own child seed: SeedSequence([SEED, horizon index, regime index]).

Consequences: the numerator and denominator of a ratio always share weights; an untrained baseline (persistence, CV)
gets the same interval in the chronological and the held-out design, because its forecasts are identical there; and two
scripts reporting the same comparison report the same interval."""
import numpy as np, pandas as pd

SEED = 2026
NB = 2000
ANCHOR = pd.Timestamp('2014-02-01')
TEST_END = pd.Timestamp('2014-08-07')
BLOCK_DAYS = 3
REGIMES = ['pre_failure', 'failure_accel', 'post_failure']
EDGES = [pd.Timestamp('2014-02-23'), pd.Timestamp('2014-04-01')]
HORIZONS = ['6h', '24h', '72h']


def regime_of(g):
    g = pd.to_datetime(pd.Series(g))
    return pd.Series(np.select([g < EDGES[0], g < EDGES[1]], REGIMES[:2], REGIMES[2]), index=g.index)


def block_id(g, period):
    """3-day block index from ANCHOR, times 10, plus the regime code (so a block that spans a regime edge is split)."""
    g = pd.to_datetime(pd.Series(np.asarray(g)))
    code = pd.Series(np.asarray(period)).map({r: i for i, r in enumerate(REGIMES)})
    if code.isna().any(): raise ValueError('unknown regime label')
    return (((g - ANCHOR).dt.total_seconds() // (BLOCK_DAYS * 86400)).astype(int) * 10 + code.astype(int)).values


def _universe_blocks():
    t = pd.date_range(ANCHOR, TEST_END, freq='6h', inclusive='left')
    b = pd.DataFrame({'block': block_id(t, regime_of(t).values), 'period': regime_of(t).values}).drop_duplicates('block').sort_values('block')
    return b.block.values, b.period.values


def _counts(rng, n_items, nb):
    """nb x n_items matrix: how often each item is drawn when n_items are drawn with replacement."""
    r = rng.integers(0, n_items, (nb, n_items))
    out = np.zeros((nb, n_items))
    np.add.at(out, (np.repeat(np.arange(nb), n_items), r.ravel()), 1)
    return out


class BlockBootstrap:
    def __init__(self, clusters, nb=NB, seed=SEED):
        """clusters: Series prism -> spatial cluster (prism_clusters.csv)."""
        self.clusters = clusters.sort_index(); self.nb = nb; self.seed = seed
        self.prisms = pd.Index(self.clusters.index)
        bl, bp = _universe_blocks(); self.blocks = pd.Index(bl); self.block_period = bp
        self._cache = {}

    def weights(self, horizon, regime):
        key = (horizon, regime)
        if key not in self._cache:
            ri = REGIMES.index(regime) if regime != 'all' else 3
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, HORIZONS.index(horizon), ri]))
            pc = self.clusters.values
            Wp = np.zeros((self.nb, len(self.prisms)))
            for c in np.unique(pc):
                ix = np.where(pc == c)[0]; Wp[:, ix] = _counts(rng, len(ix), self.nb)
            Wb = np.zeros((self.nb, len(self.blocks)))
            for per in (REGIMES if regime == 'all' else [regime]):
                ix = np.where(self.block_period == per)[0]; Wb[:, ix] = _counts(rng, len(ix), self.nb)
            self._cache[key] = (Wp, Wb)
        return self._cache[key]

    def _cells(self, df, vals):
        pi = self.prisms.get_indexer(df.Prism); bi = self.blocks.get_indexer(block_id(df.g, df.period))
        if (pi < 0).any() or (bi < 0).any(): raise ValueError('rows outside the bootstrap universe')
        M = np.zeros((len(self.prisms), len(self.blocks))); np.add.at(M, (pi, bi), np.asarray(vals, float)); return M

    def means(self, df, vals_list, horizon, regime):
        """Replicate weighted means (nb each) for each value vector in vals_list, all on the rows of df, same weights."""
        Wp, Wb = self.weights(horizon, regime)
        den = np.einsum('rp,pb,rb->r', Wp, self._cells(df, np.ones(len(df))), Wb)
        with np.errstate(invalid='ignore', divide='ignore'):
            return [np.einsum('rp,pb,rb->r', Wp, self._cells(df, v), Wb) / den for v in vals_list]

    def compare(self, df, loss_a, loss_b, horizon, regime):
        """Ratio and difference of mean losses with 95% percentile intervals; same weights for both."""
        A, B = self.means(df, [loss_a, loss_b], horizon, regime)
        with np.errstate(invalid='ignore', divide='ignore'): rat = A / B
        dif = A - B
        return dict(ratio=np.mean(loss_a) / np.mean(loss_b), ratio_lo=ci(rat)[0], ratio_hi=ci(rat)[1],
                    diff_mm=np.mean(loss_a) - np.mean(loss_b), diff_lo=ci(dif)[0], diff_hi=ci(dif)[1],
                    p_boot=min(1.0, 2 * min(np.nanmean(rat >= 1), np.nanmean(rat <= 1))))


def ci(x): return (float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5)))


def load(work_dir, nb=NB):
    return BlockBootstrap(pd.read_csv(work_dir + '/prism_clusters.csv', index_col=0).cluster, nb=nb)
