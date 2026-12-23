"""Cari setelan H1: dipilih dari 2013-2020 saja, lalu diuji di 2021+ dan futures 2026.
Pakai: python3 optimize.py <spot.pkl> <yahoo_GC.json> <hasil.csv>"""
import sys, itertools, multiprocessing as mp
import pandas as pd
from backtest import prep, load_gc, run, ATH
COST = dict(comm=.10, slip=.10, swap_pct=5.8, half=1.)   # ~$0,40/oz pulang-pergi; swap long 5,8%/tahun
SESS = {"08-21": (8, 21), "24 jam": (0, 23), "10-19": (10, 19)}
D = {}

def setp(d, chan, sl, tr, filt, sess):
    d = d.copy(deep=False); c = d.close
    d["up"], d["lo"] = d.high.rolling(chan).max(), d.low.rolling(chan).min()
    d["sl_l"], d["sl_h"] = d.low.rolling(sl).min(), d.high.rolling(sl).max()
    d["tr_l"], d["tr_h"] = d.low.rolling(tr).min(), d.high.rolling(tr).max()
    L = d.sess.between(*SESS[sess]); S = L.copy()
    if "D1" in filt: L &= d.bull == True; S &= d.bull == False
    if "E200" in filt: L &= c > d.e200; S &= c < d.e200
    if "E50" in filt: L &= d.e50 > d.e200; S &= d.e50 < d.e200
    d["okL"], d["okS"] = L, S
    return d

def extra(d):
    d = prep(d); c = d.close
    d["e200"], d["e50"] = c.ewm(span=200, adjust=False).mean(), c.ewm(span=50, adjust=False).mean()
    dc = c.groupby(d.day).last(); d["bull"] = d.day.map((dc > dc.ewm(span=20, adjust=False).mean()).shift())
    d["sess"] = (d.index.tz_convert(ATH) + pd.Timedelta(hours=1)).hour
    return d

def init(a, b): D["spot"], D["gc"] = extra(pd.read_pickle(a)), extra(load_gc(b))
PER = {"tr": ("spot", "2013-01-01", "2021-01-01", 96), "te": ("spot", "2021-01-01", None, 60.3), "fut": ("gc", "2026-01-10", None, 11.4)}

def one(p):
    o = dict(zip(("chan", "sl", "trail", "filt", "sess"), p)); ds = {k: setp(v, *p) for k, v in D.items()}
    for k, (n, a, b, mo) in PER.items():
        r = run(ds[n], a, b, **COST)
        o.update({f"{k}_pf": r["pf"], f"{k}_net": r["net"], f"{k}_dd": r["dd"], f"{k}_tpm": r["n"] / mo, f"{k}_sh": r["sh"]})
    return o

if __name__ == "__main__":
    grid = list(itertools.product((10, 15, 20, 30, 40, 55), (3, 5, 10), (10, 20, 30, 50), ("E200+E50+D1", "E200+D1", "D1", "E200"), SESS))
    with mp.Pool(4, init, sys.argv[1:3]) as pool: R = pd.DataFrame(pool.map(one, grid, chunksize=8))
    R.to_csv(sys.argv[3], index=False)
