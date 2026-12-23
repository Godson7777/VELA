"""Backtest lokal Donchian A+ (H1), meniru aturan order Pine: sinyal di close, stop order di bar berikutnya.
Pakai: python3 backtest.py <yahoo_GC.json> <folder_zip_PAXG>"""
import sys, json, glob, zipfile, io
import numpy as np, pandas as pd

ATH = "Europe/Athens"

def load_gc(path):
    r = json.load(open(path))["chart"]["result"][0]
    d = pd.DataFrame(r["indicators"]["quote"][0], index=pd.to_datetime(r["timestamp"], unit="s", utc=True))
    d = d[["open", "high", "low", "close"]].dropna()
    return d[(d.index.minute == 0) & (d.index.second == 0)]

def load_paxg(folder):
    out = []
    for f in sorted(glob.glob(folder + "/*.zip")):
        z = zipfile.ZipFile(f)
        d = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), header=None)
        d = d[pd.to_numeric(d[0], errors="coerce").notna()].astype({0: "int64"})
        t = d[0].where(d[0] < 10**14, d[0] // 1000)          # sebagian file memakai mikrodetik
        x = d[[1, 2, 3, 4]].astype(float); x.columns = ["open", "high", "low", "close"]
        x.index = pd.to_datetime(t.values, unit="ms", utc=True); out.append(x)
    d = pd.concat(out).sort_index()
    ny = d.index.tz_convert("America/New_York"); wd, h = ny.weekday, ny.hour
    shut = (h == 17) | (wd == 5) | ((wd == 4) & (h >= 17)) | ((wd == 6) & (h < 18))
    return d[~shut]                                            # hanya jam buka emas spot

def prep(d):
    d = d.copy(); c = d.close
    loc = d.index.tz_convert(ATH)
    d["up"], d["lo"] = d.high.rolling(30).max(), d.low.rolling(30).min()
    d["sl_l"], d["sl_h"] = d.low.rolling(5).min(), d.high.rolling(5).max()
    d["tr_l"], d["tr_h"] = d.low.rolling(20).min(), d.high.rolling(20).max()
    tr = pd.concat([d.high - d.low, (d.high - c.shift()).abs(), (d.low - c.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    e200, e50 = c.ewm(span=200, adjust=False).mean(), c.ewm(span=50, adjust=False).mean()
    d["day"] = loc.strftime("%Y-%m-%d")
    dc = c.groupby(d.day).last(); bull = (dc > dc.ewm(span=20, adjust=False).mean()).shift()
    db = d.day.map(bull)
    nh = (loc + pd.Timedelta(hours=1)).hour; sess = (nh >= 8) & (nh <= 21)
    d["okL"] = (c > e200) & (e50 > e200) & (db == True) & sess
    d["okS"] = (c < e200) & (e50 < e200) & (db == False) & sess
    d["wd"] = loc.weekday
    return d

def run(d, start, end=None, cap=100000., v2=True, long_only=False, swapL=0., swapS=0., comm=.07, slip=.05, risk=.25, half=.5, swap_pct=0.):
    i0 = max(d.index.searchsorted(pd.Timestamp(start, tz="UTC")), 500)
    i1 = len(d) if end is None else d.index.searchsorted(pd.Timestamp(end, tz="UTC"))
    O, H, L, C = (d[k].values for k in ("open", "high", "low", "close"))
    up, lo, sll, slh, trl, trh, atr = (d[k].values for k in ("up", "lo", "sl_l", "sl_h", "tr_l", "tr_h", "atr"))
    okL, okS, day, wd = d.okL.values, d.okS.values, d.day.values, d.wd.values
    cash = cap; peak = cap; pos = 0.; ent = stop = 0.; pend = None; trades = []; eqs = []; skipped = lev = 0; sw = tsw = 0.; et = 0
    for i in range(i0, i1):
        if pos and day[i] != day[i - 1]:                       # rollover; Rabu dihitung 3 malam
            f = abs(pos) * ((swapL + swap_pct / 36000 * C[i - 1]) if pos > 0 else swapS) * (3 if wd[i - 1] == 2 else 1)
            cash -= f; sw += f; tsw += f
        def close(px):
            nonlocal cash, pos, tsw
            s = np.sign(pos); px -= s * slip
            g = (px - ent) * pos - comm * abs(pos); cash += g
            trades.append((et, i, s, g - comm * abs(pos) - tsw, tsw)); pos = 0.; tsw = 0.
        if pos:
            s = np.sign(pos)
            if (O[i] - stop) * s <= 0: close(O[i])
            elif (L[i] <= stop if s > 0 else H[i] >= stop): close(stop)
        elif pend:
            s, lv, q, st = pend
            if (H[i] >= lv if s > 0 else L[i] <= lv):
                gap = (O[i] - lv) * s >= 0
                ent = (O[i] if gap else lv) + s * slip; pos = s * q; stop = st; et = i; tsw = 0.; cash -= comm * q
                lev = max(lev, q * ent / cash)
                hi_first = H[i] - O[i] < O[i] - L[i]           # asumsi jalur harga intrabar Pine
                later = gap or (hi_first if s > 0 else not hi_first)
                adverse = (L[i] if s > 0 else H[i]) if later else C[i]
                if (adverse - stop) * s <= 0: close(stop)
        pend = None
        eq = cash + (C[i] - ent) * pos; eqs.append(eq)
        ref = (cash if not pos else peak if v2 else eq) if v2 else eq
        peak = max(peak, ref)
        if pos > 0: stop = max(stop, trl[i])
        elif pos < 0: stop = min(stop, trh[i])
        else:
            s = 1 if okL[i] else -1 if okS[i] and not long_only else 0
            if s:
                raw = up[i] - sll[i] if s > 0 else slh[i] - lo[i]
                dist = max(.5 * atr[i], min(4 * atr[i], raw))
                q = eq * risk * (half if ref <= peak * .98 else 1) / 100 / dist
                if v2: q = np.floor(q + 1e-7)
                if q > 0: lv = up[i] if s > 0 else lo[i]; pend = (s, lv, q, lv - s * dist)
                else: skipped += 1
    e = pd.Series(eqs, index=d.index[i0:i1]); T = pd.DataFrame(trades, columns=["i0", "i1", "side", "pnl", "swap"])
    pf = lambda p: p[p > 0].sum() / -p[p < 0].sum() if (p < 0).any() else np.nan
    dy = e.groupby(day[i0:i1]).last().pct_change().dropna()
    return dict(net=(e.iloc[-1] / cap - 1) * 100 if len(e) else 0, pf=pf(T.pnl), n=len(T), win=(T.pnl > 0).mean() * 100,
                dd=((e / np.maximum(e.cummax(), cap)) - 1).min() * 100, sh=dy.mean() / dy.std() * 252 ** .5,
                nL=(T.side > 0).sum(), pfL=pf(T.pnl[T.side > 0]), pfS=pf(T.pnl[T.side < 0]), swap=sw / cap * 100, lev=lev, skip=skipped,
                hold=(T.i1 - T.i0).mean(), eq=e, T=T)

def show(name, r):
    print(f"{name:34s} net {r['net']:7.2f}% PF {r['pf']:5.2f} n {r['n']:4d} win {r['win']:4.1f}% DD {r['dd']:6.2f}% Sh {r['sh']:5.2f} | long {r['nL']:3d} PF {r['pfL']:4.2f} short PF {r['pfS']:4.2f} | swap {r['swap']:5.2f}% lev {r['lev']:4.1f} skip {r['skip']} hold {r['hold']:.0f} bar")

if __name__ == "__main__":
    gc, px = prep(load_gc(sys.argv[1])), prep(load_paxg(sys.argv[2]))
    for n, d in (("GC", gc), ("PAXG", px)): print(n, len(d), d.index[0], d.index[-1], round(d.close.iloc[0]), round(d.close.iloc[-1]))
    j = gc.close.to_frame("g").join(px.close.rename("p"), how="inner"); print("korelasi return 1 jam GC/PAXG", round(j.pct_change().corr().iloc[0, 1], 3))
    SW = .56; a, m, z = "2025-12-23", "2026-09-05", None
    for n, d in (("GC", gc), ("PAXG", px)):
        print(f"\n== {n}: setahun terakhir"); print("buy&hold %", round((d.close.iloc[-1] / d.close[a:].iloc[0] - 1) * 100, 1))
        show("asli", run(d, a, v2=False)); show("v2 tanpa swap", run(d, a)); show("v2 + swap", run(d, a, swapL=SW))
        show("asli + swap", run(d, a, v2=False, swapL=SW)); show("v2 + swap, long saja", run(d, a, swapL=SW, long_only=True))
        show("v2 + swap, 70% awal", run(d, a, m, swapL=SW)); show("v2 + swap, 30% akhir", run(d, m, swapL=SW))
        s = "2024-09-15" if n == "GC" else "2021-02-15"
        print(f"-- {n}: sejak {s}")
        show("asli", run(d, s, v2=False)); show("v2 tanpa swap", run(d, s)); show("asli + swap", run(d, s, v2=False, swapL=SW))
        for x in (.35, .56, .8): show(f"v2 + swap {x}", run(d, s, swapL=x))
        show("v2 swap .56 + short .1", run(d, s, swapL=SW, swapS=.1))
        show("v2 + swap, biaya lebih tinggi", run(d, s, swapL=SW, comm=.15, slip=.15)); show("v2 + swap, long saja", run(d, s, swapL=SW, long_only=True))
    print("\n== Ukuran akun, GC sejak 2024-09-15, v2 + swap")
    for cap in (5000, 10000, 20000, 25000, 50000, 100000): show(f"${cap}", run(gc, "2024-09-15", cap=cap, swapL=SW))
    print("\n== PAXG per tahun, v2 + swap")
    for y in range(2021, 2027): show(str(y), run(px, f"{y}-02-15" if y == 2021 else f"{y}-01-01", f"{y+1}-01-01", swapL=SW))
