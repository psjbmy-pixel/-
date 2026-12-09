"""All 6/45 countries pooled: Korea, Austria, Australia (Saturday + weekday), Vietnam."""
import csv, io, os, sys, contextlib
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "narrow_pooled.py"), encoding="utf-8").read()
src = src[:src.index(r'print("\n=== 80% 범위 비교')].replace('print(f"한국', '#print(f"한국')
exec(src)      # KR, AT, C, score, static, dyn_one, dyn_series, interval, rank, pop_rank?, data


def load(name):
    R = list(csv.reader(open(os.path.join(data, "overseas", name), encoding="utf-8")))[1:]
    R.sort(key=lambda r: r[0])
    return np.array([[int(x) for x in r[1:7]] for r in R]), R[0][0][:4], R[-1][0]


AUS, a0, a1 = load("australia_saturday_lotto.csv"); AUW, w0, w1 = load("australia_weekday_windfall.csv"); VN, v0, v1 = load("vietnam_mega645.csv")
SETS = {"한국": KR, "오스트리아": AT, "호주(토)": AUS, "호주(주중)": AUW, "베트남": VN}
tot = sum(len(v) for v in SETS.values())
print("취합: " + ", ".join(f"{k} {len(v)}회" for k, v in SETS.items()) + f" = 합계 {tot}회")
print(f"최신 회차: 한국 {hist[-1]['ltRflYmd']}, 오스트리아 {atk[-1]}, 호주(토) {a1}, 호주(주중) {w1}, 베트남 {v1}")
S = {k: static(v) for k, v in SETS.items()}; D = {k: dyn_series(v) for k, v in SETS.items()}
SA = static(C); DC = dyn_one(C, KR)
names = list(SETS)
pool_s = {k: np.concatenate([S[c][k] for c in names]) for k in SA}
pool_d = {k: np.concatenate([D[c][k] for c in names]) for k in DC}
theory = {k: SA[k] for k in SA}

print("\n=== 나라별 1등 번호 특징 평균 (마지막 열은 814만 전체 조합의 평균) ===")
print(f"{'특징':22s} " + " ".join(f"{c:>8s}" for c in names) + f" {'전체조합':>8s}")
for k in SA:
    print(f"{k:22s} " + " ".join(f"{S[c][k].mean():10.2f}" for c in names) + f" {SA[k].mean():10.2f}")
for k in DC:
    print(f"{k:22s} " + " ".join(f"{D[c][k].mean():10.2f}" for c in names))

print("\n=== 80% 범위(전체 합산)와 나라별 1등 번호 적중률 ===")
print(f"{'조건':22s} {'범위':>9s} " + " ".join(f"{c:>8s}" for c in names))
R80 = {}
for k in SA:
    a, b = interval(pool_s[k], 0.80); R80[k] = (a, b)
    print(f"{k:22s} {a:>3d}~{b:<4d} " + " ".join(f"{100 * ((S[c][k] >= a) & (S[c][k] <= b)).mean():9.1f}%" for c in names))
for k in DC:
    a, b = interval(pool_d[k], 0.80); R80[k] = (a, b)
    print(f"{k:22s} {a:>3d}~{b:<4d} " + " ".join(f"{100 * ((D[c][k] >= a) & (D[c][k] <= b)).mean():9.1f}%" for c in names))

# number frequency: is any number drawn more often anywhere?
print("\n=== 번호별 출현 횟수: 5개 자료 합산 (기대값 대비 %) ===")
allw = np.concatenate(list(SETS.values())); f = np.bincount(allw.ravel(), minlength=46)[1:]; e = tot * 6 / 45
chi = ((f - e) ** 2 / e).sum()
print("가장 많이 나온 번호:", ", ".join(f"{i + 1}({100 * f[i] / e:.0f}%)" for i in np.argsort(-f)[:6]), "/ 가장 적게:", ", ".join(f"{i + 1}({100 * f[i] / e:.0f}%)" for i in np.argsort(f)[:6]))
print(f"카이제곱 {chi:.1f} (자유도 44, 우연이면 평균 44, 95% 상한 60.5)")
for c in names:
    fc = np.bincount(SETS[c].ravel(), minlength=46)[1:]; ec = len(SETS[c]) * 6 / 45
    print(f"  {c}: 카이제곱 {((fc - ec) ** 2 / ec).sum():.1f}, 최다 {np.argsort(-fc)[:3] + 1}, 최소 {np.argsort(fc)[:3] + 1}")

# trend over time: does the character drift? pooled by decade
print("\n=== 시기별 추세 (오스트리아+호주 토요, 10년 단위 합계 평균 / 홀수 평균 / 연속쌍 있는 비율) ===")
yrsA = np.array([k[0] for k in atk]); Rr = list(csv.reader(open(os.path.join(data, "overseas", "australia_saturday_lotto.csv"), encoding="utf-8")))[1:]; Rr.sort(key=lambda r: r[0]); yrsU = np.array([int(r[0][:4]) for r in Rr])
for y0 in (1986, 1996, 2006, 2016):
    X = np.concatenate([AT[(yrsA >= y0) & (yrsA < y0 + 10)], AUS[(yrsU >= y0) & (yrsU < y0 + 10)]])
    print(f"  {y0}~{min(y0 + 9, 2026)}: {len(X)}회  합계 {X.sum(1).mean():.1f}  홀수 {(X % 2).sum(1).mean():.2f}  연속쌍 {100 * (np.diff(X, axis=1) == 1).any(1).mean():.1f}%  32이상 {(X >= 32).sum(1).mean():.2f}")
yk = np.array([int(h["ltRflYmd"][:4]) for h in hist])
for y0 in (2002, 2010, 2018):
    X = KR[(yk >= y0) & (yk < y0 + 8)]
    print(f"  한국 {y0}~{min(y0 + 7, 2026)}: {len(X)}회  합계 {X.sum(1).mean():.1f}  홀수 {(X % 2).sum(1).mean():.2f}  연속쌍 {100 * (np.diff(X, axis=1) == 1).any(1).mean():.1f}%  32이상 {(X >= 32).sum(1).mean():.2f}")

# validation and final funnel
idx = {c: np.array([rank(list(w)) for w in SETS[c]]) for c in names}
print("\n=== 검증: 각 나라 전반부로 범위 결정 -> 후반부 1등이 모양 조건 24개 모두 통과한 비율 ===")
for q in (0.80, 0.70):
    m = np.ones(NC, bool)
    for k in SA:
        a, b = interval(np.concatenate([S[c][k][: len(SETS[c]) // 2] for c in names]), q); m &= (SA[k] >= a) & (SA[k] <= b)
    print(f"{int(q * 100)}% 범위: 조합 비율 {100 * m.mean():.2f}% | " + " ".join(f"{c} {100 * m[idx[c][len(SETS[c]) // 2:]].mean():.2f}%" for c in names) + f" | 전체 후반 {100 * np.concatenate([m[idx[c][len(SETS[c]) // 2:]] for c in names]).mean():.2f}%")

BASE = ["홀수 개수", "저번호(1~22) 개수", "합계", "AC값", "최장 연속", "최대-최소", "사용 구간 수", "한 구간 최대 개수", "같은 끝수 최대", "소수 개수", "32이상 개수", "첫 번호", "끝 번호", "최대 간격"]
EXTRA = [k for k in SA if k not in BASE]
print("\n=== 최종 후보 (5개 자료 전체 합산 범위, 다음 한국 회차용) ===")
for q in (0.80, 0.70):
    m = np.ones(NC, bool)
    for k in BASE:
        a, b = interval(pool_s[k], q); m &= (SA[k] >= a) & (SA[k] <= b)
    n0 = m.sum(); m &= ~extreme & (pop_rank < 0.5) & ~near; n1 = m.sum()
    for k in EXTRA:
        a, b = interval(pool_s[k], q); m &= (SA[k] >= a) & (SA[k] <= b)
    n2 = m.sum()
    for k in DC:
        a, b = interval(pool_d[k], q); m &= (DC[k] >= a) & (DC[k] <= b)
    Sx = C[m]; cnt = np.array([(Sx == k).any(1).sum() for k in range(1, 46)])
    print(f"[{int(q * 100)}%] 기본 14개 {n0:,d} -> 극단·인기 상위·과거 1등 유사 제외 {n1:,d} -> 추가 모양 10개 {n2:,d} -> 직전 회차 5개 {m.sum():,d} | 1개 고정 평균 {int(cnt.mean()):,d}, 2개 고정(36,43) {((Sx == 36).any(1) & (Sx == 43).any(1)).sum():,d}")
    if q == 0.70:
        print("   70% 범위:", ", ".join(f"{k} {interval(pool_s[k], q)[0]}~{interval(pool_s[k], q)[1]}" for k in SA))
    np.save(os.path.join(here, f"all_{int(q * 100)}.npy"), m)
