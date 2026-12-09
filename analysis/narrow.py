"""Narrow the candidate set using the character of real 1st-prize numbers.
Ranges are learned from Korean winners, then checked on Austrian 6/45 winners (same game, never used for fitting)."""
import csv, glob, io, json, os, re, sys, contextlib
import numpy as np
from math import comb

here = os.path.dirname(os.path.abspath(__file__))
data = os.path.join(here, "..", "data")
sys.argv = ["x", os.path.join(data, "lotto_history.json"), here]
src = open(os.path.join(here, "kr_model.py"), encoding="utf-8").read()
src = src[:src.index("rho3 = np.exp(score)")]
with contextlib.redirect_stdout(io.StringIO()):
    exec(src)            # gives C (all combos), score (popularity, log scale), W (Korean winners), hist, ep
NC = len(C)
PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43]


def shape(A):
    A = np.asarray(A, dtype=np.int16)
    d = np.diff(A, axis=1)
    run = np.ones(len(A), np.int8); cur = np.ones(len(A), np.int8)
    for j in range(5):
        cur = np.where(d[:, j] == 1, cur + 1, 1).astype(np.int8); run = np.maximum(run, cur)
    pairs = [(i, j) for i in range(6) for j in range(i + 1, 6)]
    D = np.stack([A[:, j] - A[:, i] for i, j in pairs], 1).astype(np.int8); D.sort(1)
    ac = (np.diff(D, axis=1) != 0).sum(1) - 4
    z = (A - 1) // 10
    zc = np.stack([(z == k).sum(1) for k in range(5)], 1)
    ld = np.stack([(A % 10 == k).sum(1) for k in range(10)], 1).max(1)
    return {
        "홀수 개수": (A % 2).sum(1), "저번호(1~22) 개수": (A <= 22).sum(1), "합계": A.sum(1),
        "AC값": ac, "최장 연속": run, "최대-최소": A[:, 5] - A[:, 0],
        "사용 구간 수": (zc > 0).sum(1), "한 구간 최대 개수": zc.max(1), "같은 끝수 최대": ld,
        "소수 개수": np.isin(A, PRIMES).sum(1), "32이상 개수": (A >= 32).sum(1),
        "첫 번호": A[:, 0], "끝 번호": A[:, 5], "최대 간격": d.max(1),
    }


def rank(c):
    idx = 0; prev = 0
    for i, x in enumerate(c):
        for yv in range(prev + 1, x):
            idx += comb(45 - yv, 5 - i)
        prev = x
    return idx


# ---- Austrian winners 1986-2026 ----
def austria():
    out = {}
    year = None
    t = open(os.path.join(data, "overseas/austria_6of45/lotto_1986_2010.csv"), "rb").read().decode("cp1252")
    for r in csv.reader(io.StringIO(t), delimiter=";"):
        j = ";".join(r)
        m = re.search(r"(\d{4}) Lotto", j)
        if m: year = int(m.group(1))
        try:
            nums = sorted(int(x) for x in r[2:8])
            if len(set(nums)) == 6 and 1 <= nums[0] and nums[5] <= 45 and r[1].strip():
                out[(year, r[1].strip())] = nums
        except (ValueError, IndexError):
            pass
    files = [os.path.join(data, "overseas/austria_6of45/lotto_2010_2017.csv")] + sorted(glob.glob(os.path.join(data, "overseas/austria_6of45/lotto_20[12][0-9].csv")))
    for f in files:
        m = re.search(r"lotto_(\d{4})\.csv", f); year = int(m.group(1)) if m else None
        for r in csv.reader(io.StringIO(open(f, "rb").read().decode("cp1252")), delimiter=";"):
            j = ";".join(r); m = re.search(r"(\d{4}) Lotto", j)
            if m: year = int(m.group(1))
            if "aufsteigend" in r:
                k = r.index("aufsteigend")
                out[(year, r[k - 1].strip().rstrip("."))] = sorted(int(x) for x in r[k + 1:k + 7])
    return np.array(list(out.values()))


AT = austria()
JP = np.sort(np.array([[int(x) for x in r[2:8]] for r in list(csv.reader(io.StringIO(open(os.path.join(data, "overseas/japan_loto6.csv"), "rb").read().decode("cp932"))))[1:] if len(r) >= 20]), 1)
print(f"1등 번호: 한국 {len(W)}회, 오스트리아 {len(AT)}회, 일본(6/43) {len(JP)}회")
SA = shape(C); SK = shape(W); ST = shape(AT)
ik = np.array([rank(list(w)) for w in W]); it = np.array([rank(list(w)) for w in AT])


def interval(v, q):
    """shortest range of values that holds at least q of the winners"""
    vals = np.sort(np.unique(v)); best = None
    for i, a in enumerate(vals):
        for b in vals[i:]:
            if ((v >= a) & (v <= b)).mean() >= q:
                if best is None or b - a < best[1] - best[0]: best = (a, b)
                break
    return best


print("\n=== 특성별: 한국 1등 번호의 90%가 들어가는 범위, 그 범위에 오스트리아 1등이 들어간 비율 ===")
print(f"{'특성':18s} {'범위':>10s} {'한국':>7s} {'오스트리아':>8s} {'전체 조합 중':>10s}")
for k in SA:
    a, b = interval(SK[k], 0.90)
    f = lambda v: 100 * ((v >= a) & (v <= b)).mean()
    print(f"{k:18s} {a:>4d}~{b:<4d} {f(SK[k]):6.1f}% {f(ST[k]):7.1f}% {f(SA[k]):9.1f}%")

# popularity rank (0 = least shared) and extreme patterns
pop_rank = np.empty(NC, np.float32); pop_rank[np.argsort(score)] = np.arange(NC) / NC
d = np.diff(C, axis=1)
r_ = (C - 1) // 7; c_ = (C - 1) % 7
rowmax = np.stack([(r_ == k).sum(1) for k in range(7)], 1).max(1); colmax = np.stack([(c_ == k).sum(1) for k in range(7)], 1).max(1)
extreme = (SA["최장 연속"] >= 4) | (d == d[:, :1]).all(1) | (SA["사용 구간 수"] <= 2) | (SA["같은 끝수 최대"] >= 4) | (rowmax >= 5) | (colmax >= 5) | (SA["AC값"] <= 3) | (C[:, 5] <= 31)
# past winners and their 5-of-6 neighbours
near = np.zeros(NC, bool)
for w in W:
    near[rank(list(w))] = True
    for i in range(6):
        rest = [x for j, x in enumerate(w) if j != i]
        for x in range(1, 46):
            if x not in w:
                near[rank(sorted(rest + [x]))] = True

half = len(W) // 2
print("\n=== 단계별 후보 축소 (범위는 한국 1~%d회로 정하고, 한국 %d회 이후와 오스트리아로 검증) ===" % (half, half + 1))
for q, label in ((0.95, "넓게"), (0.90, "중간"), (0.80, "좁게"), (0.70, "아주 좁게")):
    m = np.ones(NC, bool); rng = {}
    for k in SA:
        a, b = interval(SK[k][:half], q); rng[k] = (a, b)
        m &= (SA[k] >= a) & (SA[k] <= b)
    n1 = m.sum()
    m2 = m & ~extreme; m3 = m2 & (pop_rank < 0.5); m4 = m3 & ~near
    print(f"\n[{label}] 특성별 {int(q * 100)}% 범위")
    print("  " + ", ".join(f"{k} {a}~{b}" for k, (a, b) in rng.items()))
    for nm, mm in (("모양 조건", m), ("+ 극단 패턴·생일 조합 제외", m2), ("+ 인기 상위 절반 제외", m3), ("+ 과거 1등과 5개 이상 같은 조합 제외", m4)):
        print(f"  {nm:30s} {mm.sum():>9,d}개 ({100 * mm.mean():5.2f}%)  한국 후반 적중 {100 * mm[ik[half:]].mean():5.1f}%  오스트리아 적중 {100 * mm[it].mean():5.1f}%")
    np.save(os.path.join(here, f"cand_{int(q * 100)}.npy"), m4)

# anchors: how the count falls when numbers are fixed, using the least-picked numbers
m4 = np.load(os.path.join(here, "cand_80.npy"))
cnt = np.array([(C[m4] == k).any(1).sum() for k in range(1, 46)])
print("\n=== [좁게] 후보에서 번호를 고정했을 때 남는 조합 수 ===")
print("번호 1개 고정: 최소 %d개(번호 %d) ~ 최대 %d개(번호 %d), 평균 %d개" % (cnt.min(), cnt.argmin() + 1, cnt.max(), cnt.argmax() + 1, cnt.mean()))
S = C[m4]
for a_, b_ in ((29, 36), (36, 43), (29, 44)):
    two = ((S == a_).any(1) & (S == b_).any(1)).sum()
    print(f"번호 {a_}, {b_} 고정: {two:,d}개")
tri = ((S == 29).any(1) & (S == 36).any(1) & (S == 43).any(1)).sum()
print(f"번호 29, 36, 43 고정: {tri:,d}개")
