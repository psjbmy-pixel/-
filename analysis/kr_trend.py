"""Korea Lotto 6/45: trends in 1st-prize outcomes, 2002-2026."""
import json, sys
import numpy as np

hist = json.load(open(sys.argv[1], encoding="utf-8"))["data"]["list"]
hist.sort(key=lambda x: x["ltEpsd"])
n = len(hist)
ep = np.array([h["ltEpsd"] for h in hist])
yr = np.array([int(h["ltRflYmd"][:4]) for h in hist])
mon = np.array([int(h["ltRflYmd"][4:6]) for h in hist])
W = np.sort(np.array([[h[f"tm{i}WnNo"] for i in range(1, 7)] for h in hist]), axis=1)
sales = np.array([h["wholEpsdSumNtslAmt"] for h in hist], float)
price = np.where(ep <= 87, 2000, 1000)
T = sales / price
NC = 8145060
w1 = np.array([h["rnk1WnNope"] for h in hist], float)
a1 = np.array([h["rnk1WnAmt"] for h in hist], float)       # per winner
w3 = np.array([h["rnk3WnNope"] for h in hist], float)
auto = np.array([h["winType1"] for h in hist], float)
manual = np.array([h["winType2"] for h in hist], float)
semi = np.array([h["winType3"] for h in hist], float)
typed = ((auto + manual + semi) == w1) & (ep >= 262)
e1 = T / NC
pool1 = w1 * a1


def net(x):
    x = np.asarray(x, float)
    return np.where(x > 3e8, x - (3e8 * 0.22 + (x - 3e8) * 0.33), np.where(x > 2e6, x * 0.78, x))


print("=== by year ===")
print("year draws  games/draw(M)  exp.winners  avg winners  median  max  zero  avg prize/winner(100M won)  median  min   1st pool/sales  auto%  manual%  semi%")
for y in range(2002, 2027):
    m = yr == y
    if not m.any():
        continue
    has = m & (w1 > 0)
    mt = m & typed
    tot = (auto[mt] + manual[mt] + semi[mt]).sum()
    sh = (auto[mt].sum() / tot * 100, manual[mt].sum() / tot * 100, semi[mt].sum() / tot * 100) if tot else (np.nan,) * 3
    print(f"{y} {m.sum():4d} {T[m].mean() / 1e6:10.1f} {e1[m].mean():12.2f} {w1[m].mean():11.2f} {np.median(w1[m]):7.0f} {w1[m].max():4.0f} {(w1[m] == 0).sum():4d}"
          f" {a1[has].mean() / 1e8:16.1f} {np.median(a1[has]) / 1e8:16.1f} {a1[has].min() / 1e8:6.1f} {pool1[has].sum() / sales[has].sum():12.3f}  {sh[0]:5.1f} {sh[1]:7.1f} {sh[2]:6.1f}")

print("\n=== distribution of 1st-prize outcomes, last 156 draws (about 3 years) ===")
r = slice(n - 156, n)
q = [5, 10, 25, 50, 75, 90, 95]
print("winners percentiles", dict(zip(q, np.percentile(w1[r], q))))
print("prize/winner percentiles (100M won)", dict(zip(q, np.round(np.percentile(a1[r], q) / 1e8, 1))))
print("net after tax (100M won)          ", dict(zip(q, np.round(np.percentile(net(a1[r]), q) / 1e8, 1))))
print("mean prize %.1f, mean net %.1f (100M won)" % (a1[r].mean() / 1e8, net(a1[r]).mean() / 1e8))
print("draws with >=20 winners: %d,  >=30: %d,  <=7: %d" % ((w1[r] >= 20).sum(), (w1[r] >= 30).sum(), (w1[r] <= 7).sum()))
print("prize < 1.5bn: %d draws, < 1.0bn: %d draws, > 3bn: %d draws" % ((a1[r] < 15e8).sum(), (a1[r] < 10e8).sum(), (a1[r] > 30e8).sum()))

print("\n=== over-dispersion: is the winner count more variable than pure chance (Poisson => 1.0)? ===")
for a, b in ((88, 261), (262, 600), (601, 900), (901, 1100), (1101, 1253)):
    m = (ep >= a) & (ep <= b)
    z2 = (w1[m] - e1[m]) ** 2 / e1[m]
    mt = m & typed
    # auto winners vs its own mean share
    sa = auto[mt].sum() / e1[mt].sum(); sm = manual[mt].sum() / e1[mt].sum()
    da = ((auto[mt] - sa * e1[mt]) ** 2 / (sa * e1[mt])).mean() if mt.any() else np.nan
    dm = ((manual[mt] - sm * e1[mt]) ** 2 / (sm * e1[mt])).mean() if mt.any() else np.nan
    print(f"draws {a}-{b}: all winners {z2.mean():.2f}   auto-only {da:.2f}   manual-only {dm:.2f}")

print("\n=== is the number-popularity effect fading? 3rd-prize ratio by feature and era ===")
X = np.zeros((n, 45)); X[np.arange(n)[:, None], W - 1] = 1
e3 = T * 228 / NC
y3 = np.log(w3 / e3)
hi = (W >= 32).sum(1); s = W.sum(1)
print("era            sd(log 3rd ratio)  all<=31   4+ nums>=32   sum<100   sum>175   R2 of number weights")
for a, b in ((88, 261), (262, 500), (501, 750), (751, 1000), (1001, 1253)):
    m = (ep >= a) & (ep <= b)
    f = lambda g: w3[m & g].sum() / e3[m & g].sum() if (m & g).any() else np.nan
    A = X[m]; coef = np.linalg.solve(A.T @ A + np.eye(45), A.T @ y3[m])
    r2 = 1 - ((y3[m] - A @ coef) ** 2).sum() / ((y3[m] - y3[m].mean()) ** 2).sum()
    print(f"draws {a:4d}-{b:4d}   {y3[m].std():.3f}            {f(W[:, 5] <= 31):.3f}     {f(hi >= 4):.3f}        {f(s < 100):.3f}     {f(s > 175):.3f}     {r2:.2f}")

print("\n=== per-number popularity, last 250 draws (multiplier, 1.00 neutral) ===")
m = ep >= n - 249
A = X[m]; coef = np.linalg.solve(A.T @ A + np.eye(45), A.T @ y3[m]); coef -= coef.mean()
for row in range(7):
    print("  ".join(f"{k + 1:2d}:{np.exp(coef[k]):.2f}" for k in range(row * 7, min(row * 7 + 7, 45))))

print("\n=== seasonality of sales (games per draw relative to that year's mean) ===")
rel = np.array([T[i] / T[yr == yr[i]].mean() for i in range(n)])
mm = ep >= 600
print(" ".join(f"{k}월:{rel[mm & (mon == k)].mean():.3f}" for k in range(1, 13)))

print("\n=== biggest co-winner events, last 300 draws ===")
ratio = w1 / e1
for i in [i for i in np.argsort(-ratio) if ep[i] > n - 300][:10]:
    print(f"draw {ep[i]} {hist[i]['ltRflYmd']} {W[i].tolist()} winners {int(w1[i])} (auto {int(auto[i])}, manual {int(manual[i])}, semi {int(semi[i])}) prize {a1[i] / 1e8:.1f} (100M) ratio {ratio[i]:.2f}")
print("\n=== fewest co-winners, last 300 draws ===")
for i in [i for i in np.argsort(ratio) if ep[i] > n - 300][:8]:
    print(f"draw {ep[i]} {hist[i]['ltRflYmd']} {W[i].tolist()} winners {int(w1[i])} prize {a1[i] / 1e8:.1f} (100M) ratio {ratio[i]:.2f}")
