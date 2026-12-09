"""Extra conditions on top of the '좁게' candidate set (cand_80.npy)."""
import itertools, json, os
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
hist = json.load(open(os.path.join(here, "..", "data", "lotto_history.json"), encoding="utf-8"))["data"]["list"]
hist.sort(key=lambda x: x["ltEpsd"])
W = np.sort(np.array([[h[f"tm{i}WnNo"] for i in range(1, 7)] for h in hist]), axis=1)
n = len(W); half = n // 2
C = np.array(list(itertools.combinations(range(1, 46), 6)), dtype=np.int16)
cand = np.load(os.path.join(here, "cand_80.npy"))
S = C[cand]
print(f"시작 후보(좁게): {len(S):,d}개")


def static(A):
    A = np.asarray(A, dtype=np.int16); d = np.diff(A, axis=1)
    r = (A - 1) // 7; c = (A - 1) % 7
    return {
        "둘째 번호": A[:, 1], "셋째 번호": A[:, 2], "넷째 번호": A[:, 3], "다섯째 번호": A[:, 4],
        "최소 간격": d.min(1), "연속쌍 개수": (d == 1).sum(1),
        "끝수 합": (A % 10).sum(1), "3의 배수 개수": (A % 3 == 0).sum(1),
        "용지 사용 줄 수": np.array([len(set(x)) for x in r]), "용지 사용 칸(세로) 수": np.array([len(set(x)) for x in c]),
        "앞 3개 합": A[:, :3].sum(1), "뒤 3개 합": A[:, 3:].sum(1),
    }


def dynamic(A, past):
    """features relative to the draws before it; past = earlier winning rows, most recent last"""
    A = np.asarray(A)
    last = np.zeros(46, bool); last[past[-1]] = True
    nb = np.zeros(46, bool)
    for x in past[-1]:
        for y in (x - 1, x + 1):
            if 1 <= y <= 45: nb[y] = True
    c10 = np.bincount(past[-10:].ravel(), minlength=46)
    c5 = np.bincount(past[-5:].ravel(), minlength=46)
    return {
        "직전 회차와 같은 번호 수": last[A].sum(1), "직전 회차 이웃수(±1) 개수": nb[A].sum(1),
        "최근 5회에 나온 번호 수": (c5 > 0)[A].sum(1), "최근 10회에 안 나온 번호 수": (c10 == 0)[A].sum(1),
        "최근 10회 2번 이상 나온 번호 수": (c10 >= 2)[A].sum(1),
    }


def interval(v, q):
    vals = np.sort(np.unique(v)); best = None
    for i, a in enumerate(vals):
        for b in vals[i:]:
            if ((v >= a) & (v <= b)).mean() >= q:
                if best is None or b - a < best[1] - best[0]: best = (a, b)
                break
    return best


SW = static(W); SS = static(S)
DW = {}
for i in range(10, n):
    f = dynamic(W[i:i + 1], W[:i])
    for k, v in f.items():
        DW.setdefault(k, []).append(v[0])
DW = {k: np.array(v) for k, v in DW.items()}; off = 10
DS = dynamic(S, W)      # relative to the latest draw -> candidates for the next draw

for q in (0.80, 0.70):
    print(f"\n=== 추가 조건: 한국 1~{half}회 1등 번호의 {int(q * 100)}% 범위 (검증: {half + 1}회 이후) ===")
    print(f"{'조건':26s} {'범위':>9s} {'후반 1등 적중':>10s} {'단독 적용 시 남는 후보':>16s} {'누적 후보':>12s}")
    m = np.ones(len(S), bool)
    for k in SS:
        a, b = interval(SW[k][:half], q)
        hit = ((SW[k][half:] >= a) & (SW[k][half:] <= b)).mean()
        keep = (SS[k] >= a) & (SS[k] <= b); m &= keep
        print(f"{k:26s} {a:>3d}~{b:<4d} {100 * hit:9.1f}% {keep.sum():>10,d} ({100 * keep.mean():4.1f}%) {m.sum():>12,d}")
    print(f"  -> 모양 조건만 추가: {m.sum():,d}개")
    for k in DS:
        v = DW[k]; h2 = half - off
        a, b = interval(v[:h2], q)
        hit = ((v[h2:] >= a) & (v[h2:] <= b)).mean()
        keep = (DS[k] >= a) & (DS[k] <= b); m &= keep
        print(f"{k:26s} {a:>3d}~{b:<4d} {100 * hit:9.1f}% {keep.sum():>10,d} ({100 * keep.mean():4.1f}%) {m.sum():>12,d}")
    print(f"  -> 직전 회차 조건까지 추가(다음 회차 {hist[-1]['ltEpsd'] + 1}회용): {m.sum():,d}개")
    np.save(os.path.join(here, f"cand_80_plus_{int(q * 100)}.npy"), m)
    cnt = np.array([(S[m] == k).any(1).sum() for k in range(1, 46)])
    print(f"  번호 1개 고정 시 평균 {int(cnt.mean()):,d}개, 2개 고정(36,43) 시 {((S[m] == 36).any(1) & (S[m] == 43).any(1)).sum():,d}개")
print("\n직전 회차:", hist[-1]["ltEpsd"], W[-1].tolist())
