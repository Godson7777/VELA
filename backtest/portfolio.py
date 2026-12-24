"""Portofolio lintas pasar dari keluaran markets.py. Pakai: python3 portfolio.py <markets.pkl>"""
import sys, numpy as np, pandas as pd
T, Q = pd.read_pickle(sys.argv[1])
def rep(name, ks, per):
    ks = [k for k in ks if (*k, per) in Q]
    x = pd.concat([Q[(*k, per)] for k in ks], axis=1).fillna(0); q = x.sum(axis=1); e = (1 + q).cumprod()
    t = T[T.periode == per].set_index(["pasar", "tf"]).tpm; yr = {"17-20": 46, "21-25": 60, "2026": 11.4}[per] / 12
    print(f"{per:6s}{name:36s} trade/bln {sum(t[k] for k in ks):5.1f}  net/thn {(e.iloc[-1]**(1/yr)-1)*100:6.2f}%  DD {((e/e.cummax())-1).min()*100:7.2f}%  Sharpe {q.mean()/q.std()*252**.5:5.2f}")
    return q
s = T[(T.periode == "17-20") & (T.pasar != "dax")]
pick = [(a, b) for a, b in s[s.sharpe > .3][["pasar", "tf"]].values]
print("dipilih dari 2017-20 (Sharpe > 0,3, tanpa DAX):", pick)
G = [("emas", "H1"), ("emas", "H4")]; al = [(a, b) for a, b in s[["pasar", "tf"]].values]
C = {"emas H1": G[:1], "emas H1+H4": G, "emas H1 + GBPUSD H1": [G[0], ("gbpusd", "H1")], "emas H1+H4 + GBPUSD H1": G + [("gbpusd", "H1")], "semua yang dipilih": pick, "dipilih, tanpa emas": [k for k in pick if k[0] != "emas"], "semua pasar kecuali emas": [k for k in al if k[0] != "emas"]}
R = {}
for per in ("17-20", "21-25", "2026"):
    for n, k in C.items(): R[n, per] = rep(n, k, per)
c = pd.concat([Q["emas", "H1", "21-25"], Q["gbpusd", "H1", "21-25"]], axis=1).corr().iloc[0, 1]; print("korelasi emas/GBPUSD 21-25", round(c, 2))
print("Bootcamp tahap 1 (+6% sebelum -5%), bootstrap 21-25, maks 24 bulan")
rng = np.random.default_rng(1)
for n in list(C)[:5]:
    q = R[n, "21-25"].values; ix = (rng.integers(0, len(q) - 21, (4000, 24))[:, :, None] + np.arange(21)).reshape(4000, -1)
    for rk in (.25, .5):
        e = np.cumprod(1 + q[ix] * rk / .25, axis=1); u, d = e >= 1.06, e <= .95
        iu = np.where(u.any(1), u.argmax(1), 9999); dn = np.where(d.any(1), d.argmax(1), 9999); w = iu < dn
        print(f"{n:28s} {rk}%: lolos {w.mean()*100:3.0f}% gagal {(dn<iu).mean()*100:3.0f}% median {np.median(iu[w])/21:4.1f} bln")
