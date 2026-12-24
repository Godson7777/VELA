"""Uji setelan emas apa adanya di pasar lain. Pakai: python3 markets.py <folder_histdata_pkl> <folder_yahoo_json> <spot_emas.pkl> <yahoo_GC.json>
Hasil dalam % per trade berisiko tetap 0,25%, ukuran posisi pecahan (tanpa pembulatan lot)."""
import sys, glob, multiprocessing as mp
import numpy as np, pandas as pd
from backtest import load_gc, run, ATH
from optimize import extra, setp
# biaya pulang-pergi (spread+komisi+slippage, satuan harga) dan swap long / short %/tahun: ASUMSI konservatif, bukan tarif The5ers
M = {"emas": (None, None, .40, 5.8, 0), "perak": ("xagusd", "SI=F", .04, 6.5, 0), "nasdaq": ("nsxusd", "NQ=F", 3.0, 6.5, 0),
     "sp500": ("spxusd", "ES=F", .8, 6.5, 0), "dax": ("grxeur", None, 3.0, 5.0, 0), "minyak": ("wtiusd", "CL=F", .05, 5.0, 5.0),
     "eurusd": ("eurusd", "EURUSD=X", .00012, 2.5, 0), "gbpusd": ("gbpusd", "GBPUSD=X", .00016, 2.0, 1.0),
     "usdjpy": ("usdjpy", "USDJPY=X", .014, 0, 5.0), "gbpjpy": ("gbpjpy", "GBPJPY=X", .025, 0, 5.5), "audusd": ("audusd", "AUDUSD=X", .00014, 2.0, 1.0)}
A, B = (30, 5, 20, "E200+E50+D1", "08-21"), (55, 3, 20, "D1", "24 jam")
P = (("17-20", "2017-03-01", "2021-01-01", 46), ("21-25", "2021-01-01", "2026-01-01", 60), ("2026", "2026-01-10", None, 11.4))

def h4(r):
    x = r.copy(); x.index = x.index.tz_convert(ATH).tz_localize(None)
    x = x.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    x.index = x.index.tz_localize(ATH, ambiguous="NaT", nonexistent="shift_forward"); x = x[~x.index.isna()].tz_convert("UTC")
    return x[~x.index.duplicated()]

def one(m):
    s, y, cost, sl, ss = M[m]; fh, fy, sg, gg = sys.argv[1:5]
    long = pd.read_pickle(sg)["2017":"2025"] if s is None else pd.concat([pd.read_pickle(f) for f in sorted(glob.glob(f"{fh}/{s}_*.pkl"))]).sort_index()
    long = long[~long.index.duplicated()]
    new = load_gc(gg) if s is None else load_gc(f"{fy}/{y}.json") if y else None
    cor = long.close.pct_change().to_frame("a").join(new.close.pct_change().rename("b"), how="inner").corr().iloc[0, 1] if new is not None else np.nan
    out = []; ser = {}
    for nm, p, f in (("H1", A, lambda x: x), ("H4", B, h4)):
        d1 = setp(extra(f(long)), *p); d2 = setp(extra(f(new)), *p) if new is not None else None
        for per, a, b, mo in P:
            d = d2 if per == "2026" else d1
            if d is None: continue
            px = d.close[a:b].median(); d = d.copy()
            for c in ("open", "high", "low", "close", "up", "lo", "sl_l", "sl_h", "tr_l", "tr_h", "atr"): d[c] = d[c] / px   # skala agar pembulatan unit tak berarti
            # swap short dinyatakan per unit pada harga ~1
            r = run(d, a, b, cap=1e7, comm=0, slip=cost / 2 / px, risk=.25, half=1., swap_pct=sl, swapS=ss / 36000)
            q = r["eq"].groupby(r["eq"].index.tz_convert(ATH).strftime("%Y-%m-%d")).last().pct_change().fillna(0)
            out.append((m, nm, per, r["n"] / mo, r["pf"], ((1 + r["net"] / 100) ** (12 / mo) - 1) * 100, r["dd"], r["sh"])); ser[m, nm, per] = q
    return out, ser, (m, len(long), str(long.index[0])[:10], str(long.index[-1])[:10], round(cor, 2))

if __name__ == "__main__":
    with mp.Pool(4) as pool: res = pool.map(one, list(M), chunksize=1)
    for r in res: print(r[2])
    T = pd.DataFrame(sum((r[0] for r in res), []), columns=["pasar", "tf", "periode", "tpm", "pf", "net_thn", "dd", "sharpe"])
    pd.set_option("display.width", 250); print(T.pivot(index=["tf", "pasar"], columns="periode", values=["tpm", "pf", "net_thn", "dd", "sharpe"]).round(2).to_string())
    S = {k: v for r in res for k, v in r[1].items()}; pd.to_pickle((T, S), sys.argv[1] + "/../markets.pkl")
