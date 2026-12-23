"""LSTM sequence models (direct and residual-over-constant-velocity), same walk-forward design as forecast.py.
Settings fixed in advance: 7-day input window (28 steps), 1-layer LSTM with 32 units, Adam lr 1e-3, batch 512,
up to 30 epochs with early stopping (patience 4) on the last 15% of each training period, asinh-scaled targets,
seed 0 (set LSTM_SEED=1,2,... for the seed check: 24 h, chronological, residual only).
Set LSTM_EVAL_ONLY=1 to skip training and re-evaluate the saved forecasts_lstm*.pkl (used when only the evaluation changes).
Usage: python -I lstm.py <work dir> <out dir>"""
import sys, os, numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import bootstrap
torch.set_num_threads(4)
W, OUT = sys.argv[1], sys.argv[2]
SEED = int(os.environ.get('LSTM_SEED', 0)); SEED_CHECK = SEED != 0   # seed check: 24 h, chronological, residual only
SUF = f'_seed{SEED}' if SEED_CHECK else ''
EVAL_ONLY = os.environ.get('LSTM_EVAL_ONLY') == '1'
P = pd.read_pickle(W + '/panel.pkl').sort_values(['Prism', 'g']).reset_index(drop=True)
cl = pd.read_csv(W + '/prism_clusters.csv', index_col=0).cluster; P['cluster'] = P.Prism.map(cl)
L = 28
# per-step sequence channels (all known at each step)
inc = P.groupby('Prism').d_ff.diff().fillna(0.0).values
S = 10.0   # mm scale for asinh
seq = np.stack([np.arcsinh(inc / 1.0), P.observed.astype(float).values, np.log1p(P.rain_1d.fillna(0).values),
                np.log1p(P.ev_n_1d.fillna(0).values), P.ev_n_1d.isna().astype(float).values], 1).astype(np.float32)
loc = P[['E', 'N', 'H']].values; stat = ((loc - loc.mean(0)) / loc.std(0)).astype(np.float32)
start = P.groupby('Prism').cumcount().values       # position within prism
def windows(idx):
    X = np.zeros((len(idx), L, seq.shape[1]), np.float32)
    for j in range(L):
        src = idx - (L - 1 - j); ok = start[idx] >= (L - 1 - j)
        X[ok, j] = seq[src[ok]]
    return X
class Net(nn.Module):
    def __init__(s, c):
        super().__init__(); s.lstm = nn.LSTM(c, 32, batch_first=True); s.head = nn.Sequential(nn.Linear(32 + 3 + 1, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(s, x, st, cvs):
        h, _ = s.lstm(x); return s.head(torch.cat([h[:, -1], st, cvs], 1)).squeeze(1)
def fit_predict(tr_idx, te_idx, ytr, cvtr, cvte, resid):
    torch.manual_seed(SEED); np.random.seed(SEED)
    t_tr = np.arcsinh(((ytr - cvtr) if resid else ytr) / S).astype(np.float32)
    order = np.argsort(P.g.values[tr_idx], kind='stable'); n_val = int(0.15 * len(order))
    fit_i, val_i = order[:-n_val], order[-n_val:]
    Xall = torch.from_numpy(windows(tr_idx)); st = torch.from_numpy(stat[tr_idx]); c = torch.from_numpy(np.arcsinh(cvtr / S).astype(np.float32))[:, None]
    yt = torch.from_numpy(t_tr)
    net = Net(seq.shape[1]); opt = torch.optim.Adam(net.parameters(), 1e-3); best, bad, state = 1e9, 0, None
    for ep in range(30):
        net.train(); perm = np.random.permutation(fit_i)
        for bi in range(0, len(perm), 512):
            b = perm[bi:bi + 512]; opt.zero_grad()
            loss = nn.functional.l1_loss(net(Xall[b], st[b], c[b]), yt[b]); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): v = nn.functional.l1_loss(net(Xall[val_i], st[val_i], c[val_i]), yt[val_i]).item()
        if v < best - 1e-5: best, bad, state = v, 0, {k_: t.clone() for k_, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 4: break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        out = net(torch.from_numpy(windows(te_idx)), torch.from_numpy(stat[te_idx]), torch.from_numpy(np.arcsinh(cvte / S).astype(np.float32))[:, None]).numpy()
    pred = np.sinh(out) * S
    return (cvte + pred) if resid else pred
if not EVAL_ONLY:
    preds = []
    for hname, k in H.items():
        if SEED_CHECK and hname != '24h': continue
        y = f'y_{hname}'
        designs = ['temporal', 'heldout_cluster'] if hname == '24h' and not SEED_CHECK else ['temporal']
        for design in designs:
            for a, b in WINDOWS:
                a, b = pd.Timestamp(a), pd.Timestamp(b)
                base = (P.g >= '2014-01-08') & P[y].notna()
                tr_all = np.where(base & (P.g <= a - pd.Timedelta(hours=6 * k)))[0]
                te_all = np.where(base & (P.g >= a) & (P.g < b))[0]
                for c_ in ([None] if design == 'temporal' else sorted(P.cluster.unique())):
                    tr = tr_all if c_ is None else tr_all[P.cluster.values[tr_all] != c_]
                    te = te_all if c_ is None else te_all[P.cluster.values[te_all] == c_]
                    if len(te) == 0 or len(tr) < 500: continue
                    cvtr, cvte = cv_pred(P.iloc[tr], k).values, cv_pred(P.iloc[te], k).values
                    o = pd.DataFrame({'Prism': P.Prism.values[te], 'g': P.g.values[te], 'y': P[y].values[te], 'period': P.period.astype(str).values[te],
                                      'horizon': hname, 'design': design, 'window': str(a.date()), 'cluster': -1 if c_ is None else c_, 'const_velocity': cvte})
                    o['lstm_direct'] = np.nan if SEED_CHECK else fit_predict(tr, te, P[y].values[tr], cvtr, cvte, False)
                    o['lstm_residual'] = fit_predict(tr, te, P[y].values[tr], cvtr, cvte, True)
                    preds.append(o); print(hname, design, a.date(), c_, len(tr), len(te), flush=True)
    pr = pd.concat(preds); pr.to_pickle(OUT + f'/forecasts_lstm{SUF}.pkl')
else:
    pr = pd.read_pickle(OUT + f'/forecasts_lstm{SUF}.pkl')
# metrics + tests against constant velocity and against the residual boosted trees
fb = pd.read_pickle(W + '/forecasts.pkl')[['Prism', 'g', 'horizon', 'design', 'cluster', 'hgb_residual']]
pr = pr.merge(fb, on=['Prism', 'g', 'horizon', 'design', 'cluster'], how='left')
BS = bootstrap.load(W); rows = []
for (h, d, per), s in list(pr.groupby(['horizon', 'design', 'period'])) + [((h, d, 'all'), s) for (h, d), s in pr.groupby(['horizon', 'design'])]:
    for m in (['lstm_residual'] if SEED_CHECK else ['lstm_direct', 'lstm_residual']):
        for ref in ['const_velocity', 'hgb_residual']:
            la, lb = (s[m] - s.y).abs().values, (s[ref] - s.y).abs().values
            stat_, p, nt = dm_test(la, lb, s.g.values, lag=max(1, H[h]))
            r = BS.compare(s, la, lb, h, per)
            rows.append(dict(horizon=h, design=d, period=per, model=m, reference=ref, MAE_model=la.mean(), MAE_ref=lb.mean(), MAE_ratio=r['ratio'],
                             ci_lo=r['ratio_lo'], ci_hi=r['ratio_hi'], DM_p=p))
T = pd.DataFrame(rows); T.to_csv(OUT + f'/lstm_tests{SUF}.csv', index=False)
pd.set_option('display.width', 250); print(T.round(3).to_string())
