"""Austria Lotto 6 aus 45 (same matrix as Korea), Sep 2010 - Dec 2026: popularity analysis."""
import csv, io, glob, json, re, sys, os
import numpy as np

rngen = np.random.default_rng(5)
base = sys.argv[1]


def num(x):
    x = x.strip().replace(".", "").replace(",", ".")
    try:
        return float(x)
    except ValueError:
        return np.nan      # JP / DJP = jackpot, nobody won


def parse(path, year=None):
    t = open(path, "rb").read().decode("cp1252")
    rows = list(csv.reader(io.StringIO(t), delimiter=";"))
    out = []; i = 0
    while i < len(rows):
        r = rows[i]
        joined = ";".join(r)
        m = re.match(r"^;?\s*(\d{4}) Lotto", joined.strip(";").strip())
        if m:
            year = int(m.group(1))
        if "aufsteigend" in r:
            k = r.index("aufsteigend")
            date = r[k - 1].strip().rstrip(".")
            d, mth = date.split(".")[:2]
            nums = [int(x) for x in r[k + 1:k + 7]]
            r2 = rows[i + 1]
            # tier cells: label, count, 'à', quote
            def tiers(row):
                res = {}
                for j, c in enumerate(row):
                    lab = c.strip()
                    if lab in ("6er", "5er + ZZ", "5er", "4er + ZZ", "4er", "3er + ZZ", "3er", "ZZ") and j + 3 < len(row) and j > k + 7:
                        res[lab] = (num(row[j + 1]), num(row[j + 3]))
                return res
            tt = tiers(r); tt.update(tiers(r2))
            out.append(((year, int(mth), int(d)), nums, tt))
            i += 2
            continue
        i += 1
    return out


draws = {}
for d in parse(os.path.join(base, "lotto_2010_2017.csv")):
    draws[d[0]] = d
for f in sorted(glob.glob(os.path.join(base, "lotto_20[12][0-9].csv"))):
    y = int(re.search(r"lotto_(\d{4})\.csv", f).group(1))
    for d in parse(f, y):
        draws[d[0]] = d
D = [draws[k] for k in sorted(draws)]
D = [d for d in D if all(t in d[2] for t in ("5er", "4er", "3er", "6er"))]
n = len(D)
print("draws", n, D[0][0], "-", D[-1][0])
W = np.sort(np.array([d[1] for d in D]), axis=1)
get = lambda lab, j: np.array([d[2][lab][j] for d in D])
w6 = np.nan_to_num(get("6er", 0)); w5 = get("5er", 0); w4 = get("4er", 0); w3 = get("3er", 0)
q5 = get("5er", 1); q4 = get("4er", 1)
NC = 8145060
P6, P5, P4, P3 = 1 / NC, 228 / NC, 10545 / NC, 168720 / NC
pool = w5 * q5 + w4 * q4            # fixed share of stakes within an allocation regime
rat = (w5 * q5) / (w4 * q4)
yrs = np.array([d[0][0] for d in D])
print("pool5/pool4 median by year:", {int(y): round(float(np.median(rat[yrs == y])), 3) for y in np.unique(yrs)})
T = np.zeros(n)
# calibrate games sold per regime (year blocks with constant allocation) so that 3-match winners average to expectation
edges = [2010] + [int(y) for y in np.unique(yrs)[1:] if abs(np.median(rat[yrs == y]) - np.median(rat[yrs == y - 1])) > 0.02] + [2100]
print("regimes start:", edges[:-1])
for a, b in zip(edges[:-1], edges[1:]):
    m = (yrs >= a) & (yrs < b)
    c = (w3[m].sum() / P3) / pool[m].sum()
    T[m] = c * pool[m]
E6, E5, E4, E3 = T * P6, T * P5, T * P4, T * P3
print("games per draw (M): %.2f  -> expected 6er winners per draw %.2f;  actual mean %.2f" % (T.mean() / 1e6, E6.mean(), w6.mean()))
print("check actual/expected: 6er %.3f  5er %.3f  4er %.3f" % (w6.sum() / E6.sum(), w5.sum() / E5.sum(), w4.sum() / E4.sum()))


def boot(wv, ev, mask, B=3000):
    i = np.flatnonzero(mask)
    r = rngen.choice(i, (B, len(i)))
    v = wv[r].sum(1) / ev[r].sum(1)
    return wv[i].sum() / ev[i].sum(), np.percentile(v, 2.5), np.percentile(v, 97.5)


hi = (W >= 32).sum(1); s = W.sum(1); bday = W[:, 5] <= 31
run2 = (np.diff(W, axis=1) == 1).any(1)
print("\n=== co-winner ratio by feature (actual / expected) ===")
print(f"{'group':24s} {'draws':>5s} {'6 right':>20s} {'5 right':>20s} {'4 right':>20s}")
for name, g in [("all six <=31", bday), ("has >=32", ~bday), ("0 numbers >=32", hi == 0), ("1", hi == 1), ("2", hi == 2), ("3", hi == 3), ("4+ numbers >=32", hi >= 4),
                ("sum <100", s < 100), ("sum 100-175", (s >= 100) & (s <= 175)), ("sum >175", s > 175),
                ("has consecutive pair", run2), ("no consecutive pair", ~run2)]:
    x = [boot(w6, E6, g), boot(w5, E5, g), boot(w4, E4, g)]
    print(f"{name:24s} {g.sum():5d} " + " ".join(f"{v[0]:.3f} [{v[1]:.3f},{v[2]:.3f}]" for v in x))

print("\nover-dispersion: 6er %.2f   5er %.1f" % (((w6 - E6) ** 2 / E6).mean(), ((w5 - E5) ** 2 / E5).mean()))

X = np.zeros((n, 45)); X[np.arange(n)[:, None], W - 1] = 1
y5 = np.log(w5 / E5)


def fit(m):
    A = X[m]
    c = np.linalg.solve(A.T @ A + np.eye(45), A.T @ y5[m])
    return c - c.mean()


half = np.arange(n) < n // 2
c1, c2 = fit(half), fit(~half)
ac = fit(np.ones(n, bool))
print("\n=== per-number popularity (from 5-match winners) ===")
print("first half vs second half correlation: %.3f" % np.corrcoef(c1, c2)[0, 1])
o = np.argsort(-ac)
print("most picked :", ", ".join(f"{i + 1}({np.exp(ac[i]):.2f})" for i in o[:12]))
print("least picked:", ", ".join(f"{i + 1}({np.exp(ac[i]):.2f})" for i in o[-12:][::-1]))
print("mean multiplier 1-31: %.3f  32-45: %.3f   sd of log weights %.3f" % (np.exp(ac[:31]).mean(), np.exp(ac[31:]).mean(), ac.std()))

ids = np.arange(n); rngen.shuffle(ids); score = np.zeros(n)
for f in np.array_split(ids, 10):
    tr = np.ones(n, bool); tr[f] = False
    score[f] = X[f] @ fit(tr)
g = np.digitize(score, np.quantile(score, [0.2, 0.4, 0.6, 0.8]))
print("\n=== out-of-sample: predicted popularity quintile -> real winners/expected ===")
for k, name in enumerate(["lowest 20%", "20-40%", "40-60%", "60-80%", "highest 20%"]):
    m = g == k
    print(f"{name:12s} 6 right {w6[m].sum() / E6[m].sum():.3f}   5 right {w5[m].sum() / E5[m].sum():.3f}")

kc = np.load(sys.argv[2] + "/kr_w.npy"); jc = np.load(sys.argv[2] + "/jp_w.npy")
print("\n=== cross-country agreement of number preferences (correlation of log weights) ===")
print("Korea-Austria (1..45): %.3f   Korea-Japan (1..43): %.3f   Austria-Japan (1..43): %.3f" % (np.corrcoef(kc, ac)[0, 1], np.corrcoef(kc[:43], jc)[0, 1], np.corrcoef(ac[:43], jc)[0, 1]))
print("sd of log weights: Korea %.3f  Japan %.3f  Austria %.3f" % (kc.std(), jc.std(), ac.std()))
print("num Korea Japan Austria")
for i in range(45):
    print(f"{i + 1:3d} {np.exp(kc[i]):.2f} " + (f"{np.exp(jc[i]):.2f}" if i < 43 else "  - ") + f" {np.exp(ac[i]):.2f}")
np.save(sys.argv[2] + "/at_w.npy", ac)

print("\n=== Austria: most shared jackpots ===")
r6 = w6 / E6
for i in np.argsort(-r6)[:6]:
    print(D[i][0], W[i].tolist(), "winners", int(w6[i]), "expected %.2f" % E6[i])
