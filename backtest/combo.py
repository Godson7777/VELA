"""Gabungan sistem dan simulasi Bootcamp (target +6% sebelum -5%). Pakai: python3 combo.py <spot.pkl> <yahoo_GC.json>"""
import sys, numpy as np, pandas as pd
from backtest import load_gc, run, ATH
from optimize import extra, setp, COST
raw = pd.read_pickle(sys.argv[1]); sp = extra(raw); gc = extra(load_gc(sys.argv[2]))
def h4(r):
    x = r.copy(); x.index = x.index.tz_convert(ATH).tz_localize(None)
    x = x.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    x.index = x.index.tz_localize(ATH, ambiguous="NaT", nonexistent="shift_forward"); x = x[~x.index.isna()].tz_convert("UTC")
    return extra(x[~x.index.duplicated()])
A = (30, 5, 20, "E200+E50+D1", "08-21"); B = (55, 3, 20, "D1", "24 jam")
C = (10, 10, 20, "E200", "08-21")          # terbaik di 2013-2020 dengan >=12 trade/bulan
F = {"A+ H1": (setp(sp, *A), setp(gc, *A)), "H4 DC55": (setp(h4(raw), *B), setp(h4(load_gc(sys.argv[2])), *B)), "H1 cepat": (setp(sp, *C), setp(gc, *C))}
days = lambda e: e.groupby(e.index.tz_convert(ATH).strftime("%Y-%m-%d")).last().pct_change().fillna(0)
P = [("2013-20", 0, "2013-01-01", "2021-01-01", 96), ("2021-Jan26", 0, "2021-01-01", None, 60.3), ("2026 fut", 1, "2026-01-10", None, 11.4)]
def stat(rs, ns, pn, mo):
    q = pd.concat(rs, axis=1).fillna(0).sum(axis=1); e = (1 + q).cumprod(); p = pd.concat(pn)
    return q, f"trade/bln {sum(ns)/mo:5.1f}  PF {p[p>0].sum()/-p[p<0].sum():.2f}  net/thn {(e.iloc[-1]**(12/mo)-1)*100:5.2f}%  DD {((e/e.cummax())-1).min()*100:6.2f}%  Sharpe {q.mean()/q.std()*252**.5:.2f}"
Q = {}; combos = [["A+ H1"], ["H4 DC55"], ["H1 cepat"], ["A+ H1", "H4 DC55"], ["A+ H1", "H1 cepat"], ["A+ H1", "H4 DC55", "H1 cepat"]]
for nm, k, a, b, mo in P:
    R = {s: run(F[s][k], a, b, **COST) for s in F}; print("==", nm)
    for c in combos:
        q, t = stat([days(R[s]["eq"]) for s in c], [R[s]["n"] for s in c], [R[s]["T"].pnl for s in c], mo); Q[nm, " + ".join(c)] = q; print(f"{' + '.join(c):32s}{t}")
    if nm != "2026 fut": print("korelasi harian:", pd.concat([days(R[s]["eq"]) for s in F], axis=1).corr().round(2).values.tolist())
print("== A+ H1 per tahun, spot (net %, PF)")
r = run(F["A+ H1"][0], "2013-01-01", None, **COST); T = r["T"]; y = F["A+ H1"][0].index[T.i1.values].year
e = r["eq"].groupby(r["eq"].index.year).last(); n = e.pct_change() * 100; n.iloc[0] = (e.iloc[0] / 1e5 - 1) * 100
print({int(k): (round(n[k], 1), round(g[g > 0].sum() / -g[g < 0].sum(), 2)) for k, g in T.pnl.groupby(y)})
print("== Long/short 2021+:", {k: round(run(F['A+ H1'][0], '2021-01-01', None, **COST)[k], 2) for k in ("pfL", "pfS")})
print("== Bootcamp tahap 1: +6% sebelum -5%, bootstrap blok 21 hari dari 2021-Jan26, maks 24 bulan")
rng = np.random.default_rng(1)
for c in combos[:1] + combos[3:]:
    q = Q["2021-Jan26", " + ".join(c)].values
    idx = (rng.integers(0, len(q) - 21, (4000, 24))[:, :, None] + np.arange(21)).reshape(4000, -1)
    for rk in (.25, .5, .75, 1.0):
        eq = np.cumprod(1 + q[idx] * rk / .25, axis=1); up, dn = eq >= 1.06, eq <= .95
        iu = np.where(up.any(1), up.argmax(1), 9999); idn = np.where(dn.any(1), dn.argmax(1), 9999); w = iu < idn
        print(f"{' + '.join(c):32s} risiko {rk:.2f}%/trade: lolos {w.mean()*100:3.0f}%  gagal {(idn<iu).mean()*100:3.0f}%  belum {((iu==9999)&(idn==9999)).mean()*100:3.0f}%  median lolos {np.median(iu[w])/21:4.1f} bln")
print("== Lot minimum 1 oz, futures sejak 2024-09-15, A+ H1: trade masuk")
for cap in (5000, 10000, 15000, 25000):
    print(cap, {rk: run(F["A+ H1"][1], "2024-09-15", cap=cap, risk=rk, **COST)["n"] for rk in (.25, .5, .75, 1.0)})
