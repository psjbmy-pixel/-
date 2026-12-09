"""Exhaustive verification of every figure in the conversation log (Q9, Q12)
and backtest of the filters against the real draw history."""
import itertools, json, sys
import numpy as np

N = 8145060
C = np.array(list(itertools.combinations(range(1, 46), 6)), dtype=np.int16)
assert len(C) == N

# ---------- features ----------
odd = (C % 2).sum(1)
low = (C <= 22).sum(1)
d = np.diff(C, axis=1)
# longest run of consecutive numbers
run = np.ones(N, dtype=np.int8); cur = np.ones(N, dtype=np.int8)
for j in range(5):
    cur = np.where(d[:, j] == 1, cur + 1, 1).astype(np.int8)
    run = np.maximum(run, cur)
rng = C[:, 5] - C[:, 0]
# AC value
pairs = [(i, j) for i in range(6) for j in range(i + 1, 6)]
D = np.stack([C[:, j] - C[:, i] for i, j in pairs], axis=1).astype(np.int8)
D.sort(axis=1)
ac = (np.diff(D, axis=1) != 0).sum(1) + 1 - 5
del D
equal_gap = (d == d[:, :1]).all(1)


def zones(kind):
    if kind == "A":   # 1-10, 11-20, 21-30, 31-40, 41-45
        z = (C - 1) // 10
    else:             # 1-9, 10-19, 20-29, 30-39, 40-45
        z = C // 10
    cnt = np.stack([(z == k).sum(1) for k in range(5)], axis=1)
    return (cnt > 0).sum(1), cnt.max(1)


zA_n, zA_max = zones("A")
zB_n, zB_max = zones("B")
s = C.sum(1)
ld = C % 10
ld_max = np.stack([(ld == k).sum(1) for k in range(10)], axis=1).max(1)
PR = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43]
prime = np.isin(C, PR).sum(1)
mult3 = (C % 3 == 0).all(1)
birthday = C[:, 5] <= 31
# slip layout: 7 columns
r = (C - 1) // 7; c = (C - 1) % 7
row_max = np.stack([(r == k).sum(1) for k in range(7)], axis=1).max(1)
col_max = np.stack([(c == k).sum(1) for k in range(7)], axis=1).max(1)
dg1 = r - c; dg2 = r + c
dg1_max = np.stack([(dg1 == k).sum(1) for k in range(-6, 7)], axis=1).max(1)
dg2_max = np.stack([(dg2 == k).sum(1) for k in range(0, 13)], axis=1).max(1)
diag_max = np.maximum(dg1_max, dg2_max)


def pct(m):
    return f"{m.sum():>9,d}  {100 * m.mean():7.3f}%"


print("=== Q9: single-pattern frequencies (log value -> computed) ===")
rows = [
    ("all odd or all even", "2.16", (odd == 0) | (odd == 6)),
    ("odd/even 5:1 or 1:5", "16.5", (odd == 1) | (odd == 5)),
    ("all low(1-22) or all high", "2.16", (low == 0) | (low == 6)),
    ("4+ consecutive", "0.40", run >= 4),
    ("3+ consecutive", "5.6", run >= 3),
    ("2+ consecutive", "52.9", run >= 2),
    ("equal gap", "0.002 (180)", equal_gap),
    ("range < 20", "4.0", rng < 20),
    ("AC <= 6", "14.8", ac <= 6),
    ("one zone (A:1-10..)", "0.01", zA_n == 1),
    ("one zone (B:1-9,10-19..)", "0.01", zB_n == 1),
    ("two zones only (A)", "3.1", zA_n == 2),
    ("two zones only (B)", "3.1", zB_n == 2),
    ("<=2 zones (A)", "", zA_n <= 2),
    ("<=2 zones (B)", "", zB_n <= 2),
    ("4+ in one zone (A)", "6.6", zA_max >= 4),
    ("4+ in one zone (B)", "6.6", zB_max >= 4),
    ("sum < 100", "10.2", s < 100),
    ("sum > 175", "10.8", s > 175),
    ("sum 100..175", "79.0", (s >= 100) & (s <= 175)),
    ("same last digit 4+", "0.29", ld_max >= 4),
    ("same last digit 3+", "8.9", ld_max >= 3),
    ("primes 4+", "6.5", prime >= 4),
    ("no primes", "9.0", prime == 0),
    ("all multiples of 3", "0.06 (5005)", mult3),
    ("birthday (all<=31)", "9", birthday),
    ("slip row 4+", "", row_max >= 4),
    ("slip col 4+", "", col_max >= 4),
    ("slip diag 4+", "", diag_max >= 4),
]
for name, logv, m in rows:
    print(f"{name:28s} log={logv:>12s}  calc={pct(m)}")

print("\n=== Q12: cumulative filter ===")
for kind, zn, zm in (("A", zA_n, zA_max), ("B", zB_n, zB_max)):
    print(f"-- zone definition {kind}")
    steps = [
        ("odd 2-4", 6623540, (odd >= 2) & (odd <= 4)),
        ("low 2-4", 5364535, (low >= 2) & (low <= 4)),
        ("run<3, range>=25, AC>=7", 4214304, (run < 3) & (rng >= 25) & (ac >= 7)),
        ("zones>=3, zone max<=3", 4096395, (zn >= 3) & (zm <= 3)),
        ("sum 100-175", 3756093, (s >= 100) & (s <= 175)),
        ("last digit<=2, primes 1-3", 3083124, (ld_max <= 2) & (prime >= 1) & (prime <= 3)),
        ("not birthday", 3026931, ~birthday),
        ("slip shape", 2959034, (row_max < 4) & (col_max < 4) & (diag_max < 4)),
    ]
    m = np.ones(N, bool)
    for name, logv, f in steps:
        m &= f
        flag = "OK" if m.sum() == logv else f"DIFF {m.sum() - logv:+d}"
        print(f"{name:28s} log={logv:>9,d} calc={m.sum():>9,d} {flag}")
    if kind == "A":
        finalA = m.copy(); stepsA = steps
    else:
        finalB = m.copy(); stepsB = steps
    tight = m & (odd == 3) & (low == 3) & (zn == 4)
    print(f"tight (3:3,3:3,4 zones): log=343,858 calc={tight.sum():,d}")

# pick the definition matching the log
final, steps = finalA, stepsA
stat_only = np.ones(N, bool)
for name, logv, f in steps[:6]:
    stat_only &= f
np.save(sys.argv[1] + "/final_mask.npy", final)
np.save(sys.argv[1] + "/stat_mask.npy", stat_only)

print("\n=== marginal value of each step (leave-one-out) ===")
for i, (name, _, f) in enumerate(steps):
    m = np.ones(N, bool)
    for j, (_, _, g) in enumerate(steps):
        if j != i:
            m &= g
    print(f"{name:28s} alone removes {100 * (1 - f.mean()):6.2f}%   uniquely removes {m.sum() - final.sum():>9,d} ({100 * (m.sum() - final.sum()) / N:5.2f}%)")

# what the final set looks like vs the whole space
print("\n=== character of the surviving set ===")
print("mean count of numbers >=32 : all %.3f  final %.3f" % ((C >= 32).sum(1).mean(), (C[final] >= 32).sum(1).mean()))
print("share with max<=31 after stat filters only: %.3f%% (all: %.3f%%)" % (100 * birthday[stat_only].mean(), 100 * birthday.mean()))
freq_all = np.bincount(C.ravel(), minlength=46)[1:] / N
freq_fin = np.bincount(C[final].ravel(), minlength=46)[1:] / final.sum()
print("per-number inclusion ratio final/all (1..45):")
print(" ".join(f"{x:.2f}" for x in freq_fin / freq_all))

# ---------- backtest on real draws ----------
hist = json.load(open(sys.argv[2], encoding="utf-8"))["data"]["list"]
hist.sort(key=lambda x: x["ltEpsd"])
W = np.array([[h[f"tm{i}WnNo"] for i in range(1, 7)] for h in hist], dtype=np.int16)
W.sort(axis=1)
# index of each draw in the lexicographic combination list
from math import comb
def rank(cmb):
    idx = 0; prev = 0
    for i, x in enumerate(cmb):
        for y in range(prev + 1, x):
            idx += comb(45 - y, 5 - i)
        prev = x
    return idx
idx = np.array([rank(list(w)) for w in W])
assert (C[idx] == W).all()
n = len(W)
print(f"\n=== backtest on {n} real draws: observed pass rate vs theory ===")
m = np.ones(N, bool)
for name, _, f in steps:
    m &= f
    p = m.mean(); obs = m[idx].mean(); se = (p * (1 - p) / n) ** .5
    print(f"{name:28s} theory {100 * p:6.2f}%  actual {100 * obs:6.2f}%  z={((obs - p) / se):+.2f}")
print("stat-only filter: theory %.2f%% actual %.2f%%" % (100 * stat_only.mean(), 100 * stat_only[idx].mean()))
# halves
for a, b in ((0, n // 2), (n // 2, n)):
    print(f"draws {a + 1}-{b}: final-filter pass rate {100 * final[idx[a:b]].mean():.2f}%")
# single-pattern backtest
print("\n-- single patterns: theory vs actual")
for name, logv, mm in rows:
    p = mm.mean(); obs = mm[idx].mean(); se = (p * (1 - p) / n) ** .5
    print(f"{name:28s} theory {100 * p:7.3f}%  actual {100 * obs:7.3f}%  z={((obs - p) / se) if se > 0 else 0:+.2f}")
np.save(sys.argv[1] + "/draw_idx.npy", idx)
