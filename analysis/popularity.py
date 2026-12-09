"""Does the 'statistical' filter change how many people share the prize?
Uses real per-draw winner counts as a measure of how popular each winning combination was."""
import json, sys
import numpy as np

rngen = np.random.default_rng(7)
sc, datafile = sys.argv[1], sys.argv[2]
hist = json.load(open(datafile, encoding="utf-8"))["data"]["list"]
hist.sort(key=lambda x: x["ltEpsd"])
n = len(hist)
ep = np.array([h["ltEpsd"] for h in hist])
W = np.sort(np.array([[h[f"tm{i}WnNo"] for i in range(1, 7)] for h in hist]), axis=1)
bonus = np.array([h["bnsWnNo"] for h in hist])
sales = np.array([h["wholEpsdSumNtslAmt"] for h in hist], float)
price = np.where(ep <= 87, 2000, 1000)
T = sales / price                      # games sold
NC = 8145060
P = {1: 1 / NC, 2: 6 / NC, 3: 228 / NC, 4: 11115 / NC, 5: 182780 / NC}
win = {k: np.array([h[f"rnk{k}WnNope"] for h in hist], float) for k in range(1, 6)}
exp = {k: T * P[k] for k in range(1, 6)}
auto = np.array([h["winType1"] for h in hist], float)
manual = np.array([h["winType2"] for h in hist], float)
semi = np.array([h["winType3"] for h in hist], float)
typed = (auto + manual + semi) == win[1]
typed &= ep >= 262

idx = np.load(sc + "/draw_idx.npy")
final = np.load(sc + "/final_mask.npy")[idx]
stat = np.load(sc + "/stat_mask.npy")[idx]

print("draws:", n, " last:", hist[-1]["ltEpsd"], hist[-1]["ltRflYmd"])
print("games sold per draw, last 52 draws: %.1fM -> expected 1st-prize winners if all random: %.2f" % (T[-52:].mean() / 1e6, exp[1][-52:].mean()))

sel = ep >= 88     # 1,000-won era
print("\n=== sanity: total actual / expected winners (draw 88+) ===")
for k in range(1, 6):
    print(f"rank {k}: {win[k][sel].sum() / exp[k][sel].sum():.4f}")

print("\n=== auto / manual split of 1st-prize winners (draws with type data) ===")
for a, b in ((262, 600), (601, 900), (901, 1100), (1101, 1253)):
    m = typed & (ep >= a) & (ep <= b)
    e = exp[1][m].sum()
    print(f"draws {a}-{b} ({m.sum()} draws): auto {auto[m].sum() / e:.3f}  manual {manual[m].sum() / e:.3f}  semi {semi[m].sum() / e:.3f}  total {win[1][m].sum() / e:.3f}   (per expected winner)")


def boot(num, den, mask, B=4000):
    i = np.flatnonzero(mask)
    r = rngen.choice(i, (B, len(i)))
    v = num[r].sum(1) / den[r].sum(1)
    return num[i].sum() / den[i].sum(), np.percentile(v, 2.5), np.percentile(v, 97.5)


def group_table(title, groups, base):
    print(f"\n=== {title} ===")
    print(f"{'group':34s} {'draws':>5s} {'1st: actual/exp':>22s} {'manual 1st/exp':>22s} {'3rd: actual/exp':>22s}")
    for name, g in groups:
        g1 = g & base
        a = boot(win[1], exp[1], g1)
        g2 = g & base & typed
        mm = boot(manual, exp[1], g2) if g2.sum() > 5 else (np.nan,) * 3
        c = boot(win[3], exp[3], g1)
        print(f"{name:34s} {g1.sum():5d}   {a[0]:.3f} [{a[1]:.3f},{a[2]:.3f}]   {mm[0]:.3f} [{mm[1]:.3f},{mm[2]:.3f}]   {c[0]:.3f} [{c[1]:.3f},{c[2]:.3f}]")


base = ep >= 262
hi = (W >= 32).sum(1)
bday = W[:, 5] <= 31
group_table("statistical filter (6 steps) pass vs fail, draw 262+", [("PASS stat filter", stat), ("FAIL stat filter", ~stat)], base)
group_table("same, restricted to non-birthday draws", [("PASS stat & has >=32", stat & ~bday), ("FAIL stat & has >=32", ~stat & ~bday)], base)
group_table("birthday (all six <=31)", [("all <=31", bday), ("has >=32", ~bday)], base)
group_table("count of numbers >=32", [(f"{k} numbers >=32", hi == k) for k in range(0, 4)] + [("4+ numbers >=32", hi >= 4)], base)
group_table("full log filter (8 steps)", [("PASS final", final), ("FAIL final", ~final)], base)
recent = ep >= 900
group_table("statistical filter, recent draws 900+", [("PASS stat filter", stat), ("FAIL stat filter", ~stat)], recent)

# individual stat conditions
odd = (W % 2).sum(1); low = (W <= 22).sum(1); s = W.sum(1)
dd = np.diff(W, axis=1)
run = np.array([max(len(x) for x in "".join("1" if v == 1 else "0" for v in r).split("0")) + 1 for r in dd])
ac = np.array([len({b - a for i, a in enumerate(w) for b in w[i + 1:]}) - 5 for w in W])
ld_max = np.array([np.bincount(w % 10, minlength=10).max() for w in W])
PR = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43]
prime = np.isin(W, PR).sum(1)
group_table("each condition on its own, draw 262+", [
    ("odd 2-4", (odd >= 2) & (odd <= 4)), ("odd 0,1,5,6", (odd < 2) | (odd > 4)),
    ("low 2-4", (low >= 2) & (low <= 4)), ("low 0,1,5,6", (low < 2) | (low > 4)),
    ("sum 100-175", (s >= 100) & (s <= 175)), ("sum <100", s < 100), ("sum >175", s > 175),
    ("AC>=7", ac >= 7), ("AC<=6", ac <= 6),
    ("no 3-run", run < 3), ("3-run or longer", run >= 3),
    ("no consecutive pair", run == 1), ("has consecutive pair", run >= 2),
    ("same last digit <=2", ld_max <= 2), ("same last digit 3+", ld_max >= 3),
    ("primes 1-3", (prime >= 1) & (prime <= 3)), ("primes 0 or 4+", (prime == 0) | (prime >= 4)),
], base)

# ---------- per-number popularity from 5th/4th/3rd prize counts ----------
X = np.zeros((n, 45)); X[np.arange(n)[:, None], W - 1] = 1


def fit(y, m, lam=1.0):
    A = X[m]; b = y[m]
    return np.linalg.solve(A.T @ A + lam * np.eye(45), A.T @ b)


print("\n=== per-number popularity (multiplier on co-winner count, from 3rd-prize counts; 1.00 = neutral) ===")
for label, m in (("draws 262-800", (ep >= 262) & (ep <= 800)), ("draws 801-1253", ep >= 801)):
    w = fit(np.log(win[3] / exp[3]), m)
    w = w - w.mean()
    order = np.argsort(-w)
    print(label)
    print("  most picked :", ", ".join(f"{i + 1}({np.exp(w[i]):.2f})" for i in order[:12]))
    print("  least picked:", ", ".join(f"{i + 1}({np.exp(w[i]):.2f})" for i in order[-12:][::-1]))
    if label.startswith("draws 801"):
        w_recent = w
    else:
        w_old = w
print("correlation of number weights between the two eras: %.3f" % np.corrcoef(w_old, w_recent)[0, 1])
print("mean weight multiplier 1-31: %.3f   32-45: %.3f" % (np.exp(w_recent[:31]).mean(), np.exp(w_recent[31:]).mean()))
np.save(sc + "/w_recent.npy", w_recent)

# ---------- out-of-sample: can number weights predict how many people share 1st prize? ----------
print("\n=== out-of-sample test (10-fold): rank draws by predicted popularity, then count real 1st-prize winners ===")
m_all = ep >= 262
ids = np.flatnonzero(m_all); rngen.shuffle(ids)
folds = np.array_split(ids, 10)
score = np.full(n, np.nan)
for f in folds:
    tr = m_all.copy(); tr[f] = False
    w = fit(np.log(win[3] / exp[3]), tr)
    score[f] = X[f] @ w
q = np.quantile(score[ids], [0.2, 0.4, 0.6, 0.8])
grp = np.digitize(score, q)
print(f"{'predicted popularity':24s} {'draws':>5s} {'1st actual/exp':>16s} {'manual 1st/exp':>16s} {'avg 1st winners':>16s}")
for g, name in enumerate(["lowest 20%", "20-40%", "40-60%", "60-80%", "highest 20%"]):
    mm = m_all & (grp == g)
    mt = mm & typed
    print(f"{name:24s} {mm.sum():5d} {win[1][mm].sum() / exp[1][mm].sum():16.3f} {manual[mt].sum() / exp[1][mt].sum():16.3f} {win[1][mm].mean():16.2f}")
print("corr(score, log 3rd-prize ratio) out of sample: %.3f" % np.corrcoef(score[ids], np.log(win[3] / exp[3])[ids])[0, 1])

# is the stat filter still informative once number popularity is accounted for?
resid = np.log(win[3] / exp[3]) - score
print("\nresidual 3rd-prize log-ratio after number weights: PASS stat %.4f  FAIL stat %.4f" % (resid[m_all & stat].mean(), resid[m_all & ~stat].mean()))
print("predicted number-popularity score:               PASS stat %.4f  FAIL stat %.4f" % (score[m_all & stat].mean(), score[m_all & ~stat].mean()))

# extremes
print("\n=== most / least shared 1st prizes since draw 262 (actual / expected winners) ===")
r1 = win[1] / exp[1]
o = [i for i in np.argsort(-r1) if ep[i] >= 262]
for i in o[:8]:
    print(f"  draw {ep[i]:4d} {W[i].tolist()} winners {int(win[1][i]):3d} (auto {int(auto[i])}, manual {int(manual[i])}) ratio {r1[i]:.2f} stat={'pass' if stat[i] else 'fail'}")
print("  ...")
for i in o[-6:]:
    print(f"  draw {ep[i]:4d} {W[i].tolist()} winners {int(win[1][i]):3d} ratio {r1[i]:.2f} stat={'pass' if stat[i] else 'fail'}")

# one-zone oddity found in the backtest
z = W // 10
one = [(int(ep[i]), W[i].tolist()) for i in range(n) if len(set(z[i])) == 1]
print("\ndraws with all six numbers in one decade (1-9/10-19/...):", one)
