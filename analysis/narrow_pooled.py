"""Narrowing ranges learned from Korea + Austria 6/45 winners pooled (about 5,000 draws)."""
import csv, glob, io, json, os, re, sys, contextlib
import numpy as np
from math import comb

here = os.path.dirname(os.path.abspath(__file__))
data = os.path.join(here, "..", "data")
sys.argv = ["x", os.path.join(data, "lotto_history.json"), here]
src = open(os.path.join(here, "kr_model.py"), encoding="utf-8").read()
src = src[:src.index("rho3 = np.exp(score)")]
with contextlib.redirect_stdout(io.StringIO()):
    exec(src)            # C, score, W (Korea winners, chronological), hist
NC = len(C)
KR = W
PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43]


def austria():
    out = {}
    base = os.path.join(data, "overseas", "austria_6of45")

    def key(year, s):
        p = [x for x in s.strip().strip(".").split(".") if x]
        return (year, int(p[1]), int(p[0]))
    year = None
    for r in csv.reader(io.StringIO(open(os.path.join(base, "lotto_1986_2010.csv"), "rb").read().decode("cp1252")), delimiter=";"):
        m = re.search(r"(\d{4}) Lotto", ";".join(r))
        if m: year = int(m.group(1))
        try:
            nums = sorted(int(x) for x in r[2:8])
            if len(set(nums)) == 6 and nums[0] >= 1 and nums[5] <= 45 and r[1].strip():
                out[key(year, r[1])] = nums
        except (ValueError, IndexError):
            pass
    for f in [os.path.join(base, "lotto_2010_2017.csv")] + sorted(glob.glob(os.path.join(base, "lotto_20[12][0-9].csv"))):
        m = re.search(r"lotto_(\d{4})\.csv", f); year = int(m.group(1)) if m else None
        for r in csv.reader(io.StringIO(open(f, "rb").read().decode("cp1252")), delimiter=";"):
            m = re.search(r"(\d{4}) Lotto", ";".join(r))
            if m: year = int(m.group(1))
            if "aufsteigend" in r:
                k = r.index("aufsteigend")
                out[key(year, r[k - 1])] = sorted(int(x) for x in r[k + 1:k + 7])
    ks = sorted(out)
    return np.array([out[k] for k in ks]), ks


AT, atk = austria()
print(f"한국 {len(KR)}회 (2002~2026), 오스트리아 {len(AT)}회 ({atk[0][0]}~{atk[-1][0]}), 합계 {len(KR) + len(AT)}회")


def static(A):
    A = np.asarray(A, dtype=np.int16); d = np.diff(A, axis=1)
    run = np.ones(len(A), np.int8); cur = np.ones(len(A), np.int8)
    for j in range(5):
        cur = np.where(d[:, j] == 1, cur + 1, 1).astype(np.int8); run = np.maximum(run, cur)
    pairs = [(i, j) for i in range(6) for j in range(i + 1, 6)]
    D = np.stack([A[:, j] - A[:, i] for i, j in pairs], 1).astype(np.int8); D.sort(1)
    ac = (np.diff(D, axis=1) != 0).sum(1) - 4
    z = (A - 1) // 10; zc = np.stack([(z == k).sum(1) for k in range(5)], 1)
    ld = np.stack([(A % 10 == k).sum(1) for k in range(10)], 1).max(1)
    r = (A - 1) // 7; c = (A - 1) % 7
    rows = np.stack([(r == k).any(1) for k in range(7)], 1).sum(1); cols = np.stack([(c == k).any(1) for k in range(7)], 1).sum(1)
    return {
        "홀수 개수": (A % 2).sum(1), "저번호(1~22) 개수": (A <= 22).sum(1), "합계": A.sum(1), "AC값": ac, "최장 연속": run,
        "최대-최소": A[:, 5] - A[:, 0], "사용 구간 수": (zc > 0).sum(1), "한 구간 최대 개수": zc.max(1), "같은 끝수 최대": ld,
        "소수 개수": np.isin(A, PRIMES).sum(1), "32이상 개수": (A >= 32).sum(1),
        "첫 번호": A[:, 0], "둘째 번호": A[:, 1], "셋째 번호": A[:, 2], "넷째 번호": A[:, 3], "다섯째 번호": A[:, 4], "끝 번호": A[:, 5],
        "최대 간격": d.max(1), "최소 간격": d.min(1), "연속쌍 개수": (d == 1).sum(1),
        "끝수 합": (A % 10).sum(1), "3의 배수 개수": (A % 3 == 0).sum(1), "용지 가로줄 수": rows, "용지 세로칸 수": cols,
    }


def dyn_one(A, past):
    A = np.asarray(A)
    last = np.zeros(46, bool); last[past[-1]] = True
    nb = np.zeros(46, bool)
    for x in past[-1]:
        for yv in (x - 1, x + 1):
            if 1 <= yv <= 45: nb[yv] = True
    c10 = np.bincount(past[-10:].ravel(), minlength=46); c5 = np.bincount(past[-5:].ravel(), minlength=46)
    return {"직전 회차와 같은 번호 수": last[A].sum(1), "직전 회차 이웃수 개수": nb[A].sum(1), "최근 5회에 나온 번호 수": (c5 > 0)[A].sum(1),
            "최근 10회에 안 나온 번호 수": (c10 == 0)[A].sum(1), "최근 10회 2번 이상 나온 번호 수": (c10 >= 2)[A].sum(1)}


def dyn_series(Wn):
    out = {}
    for i in range(10, len(Wn)):
        for k, v in dyn_one(Wn[i:i + 1], Wn[:i]).items():
            out.setdefault(k, []).append(v[0])
    return {k: np.array(v) for k, v in out.items()}


def interval(v, q):
    vals = np.sort(np.unique(v)); best = None
    for i, a in enumerate(vals):
        for b in vals[i:]:
            if ((v >= a) & (v <= b)).mean() >= q:
                if best is None or b - a < best[1] - best[0]: best = (a, b)
                break
    return best


SK, ST, SA = static(KR), static(AT), static(C)
DK, DT = dyn_series(KR), dyn_series(AT)
DC = dyn_one(C, KR)                      # candidates for the next Korean draw
hk, ht = len(KR) // 2, len(AT) // 2
cat = lambda a, b: np.concatenate([a, b])

# popularity, extreme patterns, neighbours of past Korean winners
pop_rank = np.empty(NC, np.float32); pop_rank[np.argsort(score)] = np.arange(NC) / NC
d = np.diff(C, axis=1)
extreme = (SA["최장 연속"] >= 4) | (d == d[:, :1]).all(1) | (SA["사용 구간 수"] <= 2) | (SA["같은 끝수 최대"] >= 4) | (SA["AC값"] <= 3) | (C[:, 5] <= 31)


def rank(c):
    idx = 0; prev = 0
    for i, x in enumerate(c):
        for yv in range(prev + 1, x): idx += comb(45 - yv, 5 - i)
        prev = x
    return idx


near = np.zeros(NC, bool)
for w in KR:
    near[rank(list(w))] = True
    for i in range(6):
        rest = [x for j, x in enumerate(w) if j != i]
        for x in range(1, 46):
            if x not in w: near[rank(sorted(rest + [x]))] = True
ik = np.array([rank(list(w)) for w in KR]); it = np.array([rank(list(w)) for w in AT])

print("\n=== 80% 범위 비교: 한국만 / 한국+오스트리아 합산 (전체 회차 기준) ===")
print(f"{'조건':24s} {'한국만':>9s} {'합산':>9s} {'한국 적중':>8s} {'오스트리아 적중':>10s}")
for k in SA:
    a0, b0 = interval(SK[k], 0.80); a, b = interval(cat(SK[k], ST[k]), 0.80)
    print(f"{k:24s} {a0:>3d}~{b0:<4d} {a:>3d}~{b:<4d} {100 * ((SK[k] >= a) & (SK[k] <= b)).mean():7.1f}% {100 * ((ST[k] >= a) & (ST[k] <= b)).mean():9.1f}%")
for k in DC:
    a0, b0 = interval(DK[k], 0.80); a, b = interval(cat(DK[k], DT[k]), 0.80)
    print(f"{k:24s} {a0:>3d}~{b0:<4d} {a:>3d}~{b:<4d} {100 * ((DK[k] >= a) & (DK[k] <= b)).mean():7.1f}% {100 * ((DT[k] >= a) & (DT[k] <= b)).mean():9.1f}%")

BASE = ["홀수 개수", "저번호(1~22) 개수", "합계", "AC값", "최장 연속", "최대-최소", "사용 구간 수", "한 구간 최대 개수", "같은 끝수 최대", "소수 개수", "32이상 개수", "첫 번호", "끝 번호", "최대 간격"]
EXTRA = [k for k in SA if k not in BASE]

print("\n=== 검증: 두 나라 전반부로 범위를 정하고 후반부 1등이 모양 조건(24개)을 모두 통과한 비율 ===")
for q in (0.80, 0.70):
    m = np.ones(NC, bool)
    for k in SA:
        a, b = interval(cat(SK[k][:hk], ST[k][:ht]), q); m &= (SA[k] >= a) & (SA[k] <= b)
    print(f"{int(q * 100)}% 범위: 조합 비율 {100 * m.mean():.2f}%  한국 후반 적중 {100 * m[ik[hk:]].mean():.2f}%  오스트리아 후반 적중 {100 * m[it[ht:]].mean():.2f}%")

print("\n=== 최종 후보 (범위는 두 나라 전체 회차 합산으로 확정) ===")
for q in (0.80, 0.70):
    m = np.ones(NC, bool)
    for k in BASE:
        a, b = interval(cat(SK[k], ST[k]), q); m &= (SA[k] >= a) & (SA[k] <= b)
    n0 = m.sum(); m &= ~extreme; m &= pop_rank < 0.5; m &= ~near; n1 = m.sum()
    for k in EXTRA:
        a, b = interval(cat(SK[k], ST[k]), q); m &= (SA[k] >= a) & (SA[k] <= b)
    n2 = m.sum()
    for k in DC:
        a, b = interval(cat(DK[k], DT[k]), q); m &= (DC[k] >= a) & (DC[k] <= b)
    n3 = m.sum()
    S = C[m]
    cnt = np.array([(S == k).any(1).sum() for k in range(1, 46)])
    two = ((S == 36).any(1) & (S == 43).any(1)).sum()
    print(f"[{int(q * 100)}% 범위] 기본 14개 조건 {n0:,d} -> 극단·인기 상위·과거 1등 유사 제외 {n1:,d} -> 추가 모양 10개 {n2:,d} -> 직전 회차 5개 {n3:,d}")
    print(f"   번호 1개 고정 평균 {int(cnt.mean()):,d}개, 2개 고정(36,43) {two:,d}개")
    np.save(os.path.join(here, f"pooled_{int(q * 100)}.npy"), m)
