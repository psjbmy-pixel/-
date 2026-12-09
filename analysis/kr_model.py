"""Korea: richer popularity model, validated out of sample, then applied to all 8,145,060 combinations."""
import itertools, json, sys
import numpy as np

rngen = np.random.default_rng(3)
hist = json.load(open(sys.argv[1], encoding="utf-8"))["data"]["list"]
hist.sort(key=lambda x: x["ltEpsd"])
n = len(hist)
ep = np.array([h["ltEpsd"] for h in hist])
W = np.sort(np.array([[h[f"tm{i}WnNo"] for i in range(1, 7)] for h in hist]), axis=1)
T = np.array([h["wholEpsdSumNtslAmt"] for h in hist], float) / np.where(ep <= 87, 2000, 1000)
NC = 8145060
w1 = np.array([h["rnk1WnNope"] for h in hist], float); e1 = T / NC
w3 = np.array([h["rnk3WnNope"] for h in hist], float); e3 = T * 228 / NC
man = np.array([h["winType2"] for h in hist], float)
aut = np.array([h["winType1"] for h in hist], float)
semi = np.array([h["winType3"] for h in hist], float)
PR = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43]


def feats(C, prev=None):
    """pattern features for an array of sorted combinations (k x 6)"""
    C = np.asarray(C)
    d = np.diff(C, axis=1)
    hi = (C >= 32).sum(1)
    s = C.sum(1)
    r = (C - 1) // 7; c = (C - 1) % 7
    rowmax = np.stack([(r == k).sum(1) for k in range(7)], 1).max(1)
    colmax = np.stack([(c == k).sum(1) for k in range(7)], 1).max(1)
    ld = np.stack([(C % 10 == k).sum(1) for k in range(10)], 1).max(1)
    F = {
        "all<=31": (hi == 0), "hi>=3": (hi >= 3), "hi>=4": (hi >= 4),
        "sum(z)": (s - 138) / 31.9, "sum(z)^2": ((s - 138) / 31.9) ** 2,
        "n_consec_pairs": (d == 1).sum(1), "run3+": ((d[:, :-1] == 1) & (d[:, 1:] == 1)).any(1),
        "max<=12 count": (C <= 12).sum(1), "n<=9": (C <= 9).sum(1),
        "row_max": rowmax, "col_max": colmax, "same_last_digit_max": ld,
        "min_gap": d.min(1), "range": C[:, 5] - C[:, 0],
        "odd": (C % 2).sum(1), "primes": np.isin(C, PR).sum(1),
        "mult5": (C % 5 == 0).sum(1), "has7mult": (C % 7 == 0).sum(1),
    }
    return np.column_stack([np.asarray(v, float) for v in F.values()]), list(F)


F, names = feats(W)
# draw-dependent features: overlap with the previous draw, and with 'hot' numbers of the last 10 draws
prev_ov = np.array([0] + [len(set(W[i]) & set(W[i - 1])) for i in range(1, n)], float)
hot_ov = np.zeros(n)
for i in range(10, n):
    cnt = np.bincount(W[i - 10:i].ravel(), minlength=46)
    hot_ov[i] = sum(cnt[x] >= 3 for x in W[i])
X45 = np.zeros((n, 45)); X45[np.arange(n)[:, None], W - 1] = 1
mu, sd = F.mean(0), F.std(0)
Fz = (F - mu) / sd
dyn = np.column_stack([prev_ov - prev_ov.mean(), hot_ov - hot_ov.mean()])
y = np.log(w3 / e3)
base = ep >= 262


def ridge(A, b, lam):
    return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ b)


def cv(Xm, lam, folds):
    pred = np.full(n, np.nan)
    for f in folds:
        tr = base.copy(); tr[f] = False
        pred[f] = Xm[f] @ ridge(Xm[tr], y[tr], lam)
    return pred


ids = np.flatnonzero(base); rngen.shuffle(ids); folds = np.array_split(ids, 10)
models = {"numbers only": X45, "numbers + patterns": np.column_stack([X45, Fz]), "numbers + patterns + last-draw": np.column_stack([X45, Fz, dyn])}
print("=== out-of-sample fit to 3rd-prize sharing (draw 262+) ===")
best = None
for name, Xm in models.items():
    for lam in (1.0, 5.0, 20.0):
        p = cv(Xm, lam, folds)
        r2 = 1 - ((y[ids] - p[ids]) ** 2).sum() / ((y[ids] - y[ids].mean()) ** 2).sum()
        print(f"{name:34s} lambda {lam:5.1f}  R2 {r2:.3f}")
        if name == "numbers + patterns" and (best is None or r2 > best[0]):
            best = (r2, lam, p)
r2, lam, pred = best

print("\n=== quintiles of out-of-sample prediction (numbers + patterns) -> actual 1st-prize sharing ===")
g = np.digitize(pred, np.nanquantile(pred[ids], [0.1, 0.3, 0.5, 0.7, 0.9]))
typed = ((aut + man + semi) == w1) & base
for k, nm in enumerate(["lowest 10%", "10-30%", "30-50%", "50-70%", "70-90%", "highest 10%"]):
    m = base & (g == k) & ~np.isnan(pred); mt = m & typed
    print(f"{nm:12s} draws {m.sum():4d}  1st actual/exp {w1[m].sum() / e1[m].sum():.3f}  manual {man[mt].sum() / e1[mt].sum():.3f}  auto {aut[mt].sum() / e1[mt].sum():.3f}  3rd {w3[m].sum() / e3[m].sum():.3f}  median prize/winner {np.median([h['rnk1WnAmt'] for i, h in enumerate(hist) if m[i] and w1[i] > 0]) / 1e8:.1f}")


# Poisson regression of 1st-prize winners on the out-of-sample score: how much does the 3rd-tier score amplify at the top tier?
def poisson_slope(cnt, off, x, m):
    a, b = np.log(cnt[m].sum() / off[m].sum()), 1.0
    for _ in range(50):
        lamv = off[m] * np.exp(a + b * x[m])
        g0 = (cnt[m] - lamv).sum(); g1 = ((cnt[m] - lamv) * x[m]).sum()
        H = np.array([[lamv.sum(), (lamv * x[m]).sum()], [(lamv * x[m]).sum(), (lamv * x[m] ** 2).sum()]])
        da, db = np.linalg.solve(H, [g0, g1]); a += da; b += db
    se = np.sqrt(np.linalg.inv(H)[1, 1])
    return a, b, se


mm = base & ~np.isnan(pred)
a1, b1, se1 = poisson_slope(w1, e1, pred, mm)
am, bm, sem = poisson_slope(man, e1, pred, mm & typed)
aa, ba, sea = poisson_slope(aut, e1, pred, mm & typed)
print(f"\nslope of log(1st winners) on 3rd-tier score: all {b1:.2f} (se {se1:.2f}), manual-only {bm:.2f} (se {sem:.2f}), auto-only {ba:.2f} (se {sea:.2f})")

# final model on all draws 262+
Xm = models["numbers + patterns"]
coef = ridge(Xm[base], y[base], lam)
cn = coef[:45]; cf = coef[45:]
print("\npattern coefficients (per 1 sd, log scale):")
for nm, v in sorted(zip(names, cf), key=lambda t: -abs(t[1])):
    print(f"  {nm:22s} {v:+.4f}")

# ---------- apply to every combination ----------
C = np.array(list(itertools.combinations(range(1, 46), 6)), dtype=np.int16)
FA, _ = feats(C)
score = cn[C - 1].sum(1) + ((FA - mu) / sd) @ cf
del FA
score -= np.log(np.exp(score).mean())          # normalise so the average popularity is 1
rho3 = np.exp(score)                           # predicted 3rd-tier sharing ratio
rho1 = np.exp(a1 + b1 * (score))               # predicted 1st-tier sharing ratio
rho1 /= rho1.mean()
lam_now = e1[-52:].mean()
pool_now = np.mean([h["rnk1SumWnAmt"] for h in hist[-52:]])
share = lambda r: (1 - np.exp(-lam_now * r)) / (lam_now * r)      # E[1/(1+others)], others ~ Poisson
ev = pool_now * share(rho1)
print(f"\ncurrent: expected winners {lam_now:.1f}, 1st-prize pool {pool_now / 1e8:.0f} (100M won)")
print("predicted 1st-tier sharing ratio over all 8.1M combinations: percentiles")
for q in (0.1, 1, 5, 10, 25, 50, 75, 90, 95, 99, 99.9):
    print(f"  {q:5.1f}%: ratio {np.percentile(rho1, q):.3f}   expected prize if it wins {pool_now * share(np.percentile(rho1, q)) / 1e8:.1f} (100M won)")
avg = ev.mean()
print(f"random (auto) ticket: expected prize if it wins {avg / 1e8:.2f} (100M won)")
order = np.argsort(score)
for frac in (0.01, 0.05, 0.10, 0.20):
    k = int(NC * frac)
    print(f"pick at random from the least popular {frac * 100:.0f}% ({k:,d} combos): {ev[order[:k]].mean() / 1e8:.2f} ({100 * (ev[order[:k]].mean() / avg - 1):+.1f}%)   most popular {frac * 100:.0f}%: {ev[order[-k:]].mean() / 1e8:.2f} ({100 * (ev[order[-k:]].mean() / avg - 1):+.1f}%)")

stat = np.load(sys.argv[2] + "/stat_mask.npy"); fin = np.load(sys.argv[2] + "/final_mask.npy")
print(f"\nlog's 6 statistical filters: mean expected prize {ev[stat].mean() / 1e8:.2f} ({100 * (ev[stat].mean() / avg - 1):+.1f}%);  rejected by them: {ev[~stat].mean() / 1e8:.2f} ({100 * (ev[~stat].mean() / avg - 1):+.1f}%)")
print(f"log's full 8-step filter:    mean expected prize {ev[fin].mean() / 1e8:.2f} ({100 * (ev[fin].mean() / avg - 1):+.1f}%)")
k = int(NC * 0.10)
low10 = np.zeros(NC, bool); low10[order[:k]] = True
print(f"share of the least-popular 10% that the log's filter would have thrown away: {100 * (~fin[low10]).mean():.1f}%")
L = C[low10]
print(f"least-popular 10 pct: mean sum {L.sum(1).mean():.0f} (all 138), mean count>=32 {(L >= 32).sum(1).mean():.2f} (all 1.87), consecutive pair {100 * (np.diff(L, axis=1) == 1).any(1).mean():.0f} pct (all 53), all<=31 {100 * (L[:, 5] <= 31).mean():.1f} pct (all 9.0), mean count<=12 {(L <= 12).sum(1).mean():.2f} (all 1.60)")
print("examples from the least popular 1%:")
for i in rngen.choice(order[: int(NC * 0.01)], 8, replace=False):
    print("  ", C[i].tolist(), f"ratio {rho1[i]:.2f}")
print("examples from the most popular 1%:")
for i in rngen.choice(order[-int(NC * 0.01):], 5, replace=False):
    print("  ", C[i].tolist(), f"ratio {rho1[i]:.2f}")
