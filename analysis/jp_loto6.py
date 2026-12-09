"""Japan Loto 6 (6/43): same popularity analysis as for Korea, then compare the two countries."""
import csv, io, json, sys
import numpy as np

rngen = np.random.default_rng(11)
t = open(sys.argv[1], "rb").read().decode("cp932")
R = [r for r in list(csv.reader(io.StringIO(t)))[1:] if len(r) >= 20]
a = np.array([[float(x) for x in r[2:]] for r in R])
n = len(R)
no = np.array([int(r[0]) for r in R])
W = np.sort(a[:, :6].astype(int), axis=1)
w = a[:, 7:12]; p = a[:, 12:17]; carry = a[:, 17]
keep = w[:, 4] > 0
N = 6096454
P = np.array([1, 6, 216, 9990, 155400]) / N
pool = w * p
# regime break where the allocation between tiers changed
ratio = np.where(pool[:, 2] > 0, pool[:, 1] / np.maximum(pool[:, 2], 1), np.nan)
brk = int(no[np.flatnonzero(ratio > 0.88)[0]])
print("draws", n, R[0][1], "-", R[-1][1], " allocation change at draw", brk, R[brk - 1][1])
# games sold: 45% of sales (200 yen/game) = fixed 5th prizes + pools; pool3 is a fixed share f of the rest
T = np.zeros(n)
for m in (no < brk, no >= brk):
    f = pool[m, 2].sum() / (90 * w[m, 4].sum() / P[4] - 1000 * w[m, 4].sum())
    T[m] = (pool[m, 2] / f + 1000 * w[m, 4]) / 90
    print("  tier-3 share of variable pool: %.4f" % f)
E = T[:, None] * P[None, :]
print("games per draw (M): first 300 draws %.1f, last 300 draws %.1f;  expected 1st winners now %.2f" % (T[:300].mean() / 1e6, T[-300:].mean() / 1e6, E[-300:, 0].mean()))
print("check actual/expected by tier:", " ".join(f"{w[:, k].sum() / E[:, k].sum():.3f}" for k in range(5)))

hi = (W >= 32).sum(1); s = W.sum(1); bday = W[:, 5] <= 31
d = np.diff(W, axis=1)
run2 = (d == 1).any(1)


def boot(k, mask, B=3000):
    i = np.flatnonzero(mask)
    r = rngen.choice(i, (B, len(i)))
    v = w[r, k].sum(1) / E[r, k].sum(1)
    return w[i, k].sum() / E[i, k].sum(), np.percentile(v, 2.5), np.percentile(v, 97.5)


# Scale sum thresholds to 6/43: mean 132, sd ~ 30.6 (Korea: mean 138, sd 31.9; 100 and 175 are -1.19 / +1.16 sd)
lo_s, hi_s = 96, 167
print("\n=== co-winner ratio by feature (actual / expected) ===")
print(f"{'group':28s} {'draws':>5s} {'1st':>20s} {'3rd':>20s} {'4th':>20s}")
groups = [("all six <=31", bday), ("has >=32", ~bday), ("0 numbers >=32", hi == 0), ("1", hi == 1), ("2", hi == 2), ("3", hi == 3), ("4+ numbers >=32", hi >= 4),
          (f"sum <{lo_s}", s < lo_s), (f"sum {lo_s}-{hi_s}", (s >= lo_s) & (s <= hi_s)), (f"sum >{hi_s}", s > hi_s),
          ("has consecutive pair", run2), ("no consecutive pair", ~run2)]
for name, g in groups:
    x = [boot(k, g) for k in (0, 2, 3)]
    print(f"{name:28s} {g.sum():5d} " + " ".join(f"{v[0]:.3f} [{v[1]:.3f},{v[2]:.3f}]" for v in x))

print("\n=== over-dispersion of 1st-prize winner count (Poisson => 1.0) ===")
for a0, b0 in ((1, 500), (501, 1000), (1001, 1500), (1501, n)):
    m = (no >= a0) & (no <= b0)
    print(f"draws {a0}-{b0}: {((w[m, 0] - E[m, 0]) ** 2 / E[m, 0]).mean():.2f}   3rd tier: {((w[m, 2] - E[m, 2]) ** 2 / E[m, 2]).mean():.1f}")

X = np.zeros((n, 43)); X[np.arange(n)[:, None], W - 1] = 1
y = np.log(w[:, 3] / E[:, 3])      # 4-match tier: large counts, sensitive to number popularity
y3 = np.log(np.maximum(w[:, 2], 1) / E[:, 2])


def fit(yv, m):
    A = X[m]
    c = np.linalg.solve(A.T @ A + np.eye(43), A.T @ yv[m])
    return c - c.mean()


c_old = fit(y3, no <= 1000); c_new = fit(y3, no > 1000)
print("\n=== per-number popularity from 3rd tier (5 matches), multiplier ===")
print("era correlation (draws 1-1000 vs 1001+): %.3f" % np.corrcoef(c_old, c_new)[0, 1])
o = np.argsort(-c_new)
print("most picked  (recent):", ", ".join(f"{i + 1}({np.exp(c_new[i]):.2f})" for i in o[:12]))
print("least picked (recent):", ", ".join(f"{i + 1}({np.exp(c_new[i]):.2f})" for i in o[-12:][::-1]))
print("mean multiplier 1-31: %.3f  32-43: %.3f   sd of log weights: %.3f" % (np.exp(c_new[:31]).mean(), np.exp(c_new[31:]).mean(), c_new.std()))

# out-of-sample quintiles
ids = np.arange(n); rngen.shuffle(ids)
score = np.zeros(n)
for f in np.array_split(ids, 10):
    tr = np.ones(n, bool); tr[f] = False
    score[f] = X[f] @ fit(y3, tr)
q = np.quantile(score, [0.2, 0.4, 0.6, 0.8]); g = np.digitize(score, q)
print("\n=== out-of-sample: predicted popularity quintile -> real winners/expected ===")
for k, name in enumerate(["lowest 20%", "20-40%", "40-60%", "60-80%", "highest 20%"]):
    m = g == k
    print(f"{name:12s} 1st {w[m, 0].sum() / E[m, 0].sum():.3f}   2nd {w[m, 1].sum() / E[m, 1].sum():.3f}   3rd {w[m, 2].sum() / E[m, 2].sum():.3f}")

# ---------- Korea side-by-side ----------
hist = json.load(open(sys.argv[2], encoding="utf-8"))["data"]["list"]
hist.sort(key=lambda x: x["ltEpsd"])
kep = np.array([h["ltEpsd"] for h in hist])
KW = np.sort(np.array([[h[f"tm{i}WnNo"] for i in range(1, 7)] for h in hist]), axis=1)
kT = np.array([h["wholEpsdSumNtslAmt"] for h in hist], float) / np.where(kep <= 87, 2000, 1000)
kw3 = np.array([h["rnk3WnNope"] for h in hist], float)
ky = np.log(kw3 / (kT * 228 / 8145060))
KX = np.zeros((len(hist), 45)); KX[np.arange(len(hist))[:, None], KW - 1] = 1
m = kep >= 262
kc = np.linalg.solve(KX[m].T @ KX[m] + np.eye(45), KX[m].T @ ky[m]); kc -= kc.mean()
jc = fit(y3, np.ones(n, bool))
print("\n=== Korea vs Japan: do people favour the same numbers? ===")
print("correlation of number weights 1..43: %.3f" % np.corrcoef(kc[:43], jc)[0, 1])
print("sd of log weights: Korea %.3f  Japan %.3f" % (kc.std(), jc.std()))
print("num  Korea  Japan")
for i in range(45):
    print(f"{i + 1:3d}  {np.exp(kc[i]):.2f}   " + (f"{np.exp(jc[i]):.2f}" if i < 43 else "  - "))
np.save(sys.argv[3] + "/kr_w.npy", kc); np.save(sys.argv[3] + "/jp_w.npy", jc)

print("\n=== Japan: most shared 1st prizes (ratio to expectation) ===")
r1 = w[:, 0] / E[:, 0]
for i in np.argsort(-r1)[:8]:
    print(f"draw {no[i]} {R[i][1]} {W[i].tolist()} winners {int(w[i, 0])} expected {E[i, 0]:.1f}")
