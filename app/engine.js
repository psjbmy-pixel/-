// Combination filter engine. Pure logic, shared by the page (index.html) and the node test (test_engine.js).
(function (root) {
  "use strict";

  const PRIME = new Uint8Array(46);
  [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43].forEach((p) => (PRIME[p] = 1));

  // order matters: index into the feature array
  const CONDITIONS = [
    { key: "odd", group: "base", label: "홀수 개수", desc: "6개 중 홀수가 몇 개인 조합을 남길지 숫자로 선택 (여러 개 선택 가능)", multi: true },
    { key: "low", group: "base", label: "저번호(1~22) 개수", desc: "1~22에 속한 번호가 몇 개인 조합을 남길지 숫자로 선택 (여러 개 선택 가능)", multi: true },
    { key: "sum", group: "base", label: "합계", desc: "6개 번호를 모두 더한 값" },
    { key: "ac", group: "base", label: "AC값", desc: "번호 간격의 다양함 (0~10, 낮을수록 규칙적)" },
    { key: "run", group: "base", label: "연속 번호", desc: "붙어 있는 번호가 몇 개 이상 이어지면 뺄지 선택 (예: 12, 13, 14는 3개 연속)", pick: "개 이상 연속이면 제외" },
    { key: "range", group: "base", label: "최대-최소", desc: "가장 큰 번호에서 가장 작은 번호를 뺀 값" },
    { key: "zones", group: "base", label: "사용 구간 수", desc: "1~10, 11~20, 21~30, 31~40, 41~45 중 번호가 들어간 구간 수" },
    { key: "zoneMax", group: "base", label: "한 구간 몰림", desc: "같은 10단위 구간에 번호가 몇 개 이상 몰리면 뺄지 선택", pick: "개 이상 몰리면 제외" },
    { key: "lastDigitMax", group: "base", label: "같은 끝수", desc: "일의 자리가 같은 번호가 몇 개 이상이면 뺄지 선택 (예: 3, 13, 23은 3개)", pick: "개 이상이면 제외" },
    { key: "primes", group: "base", label: "소수 개수", desc: "2, 3, 5, 7, 11 … 43 중 포함된 개수" },
    { key: "hi32", group: "base", label: "32 이상 개수", desc: "32~45에 속한 번호의 개수" },
    { key: "first", group: "base", label: "첫 번호", desc: "가장 작은 번호" },
    { key: "last", group: "base", label: "끝 번호", desc: "가장 큰 번호" },
    { key: "maxGap", group: "base", label: "번호 사이 최대 간격", desc: "이웃한 번호끼리의 차이 중 가장 큰 값" },
    { key: "n2", group: "extra", label: "둘째 번호", desc: "작은 순서로 두 번째 번호" },
    { key: "n3", group: "extra", label: "셋째 번호", desc: "작은 순서로 세 번째 번호" },
    { key: "n4", group: "extra", label: "넷째 번호", desc: "작은 순서로 네 번째 번호" },
    { key: "n5", group: "extra", label: "다섯째 번호", desc: "작은 순서로 다섯 번째 번호" },
    { key: "minGap", group: "extra", label: "번호 사이 최소 간격", desc: "이웃한 번호끼리의 차이 중 가장 작은 값" },
    { key: "consecPairs", group: "extra", label: "연속쌍 개수", desc: "차이가 1인 이웃 번호 쌍의 수" },
    { key: "lastDigitSum", group: "extra", label: "끝수 합", desc: "6개 번호의 일의 자리를 더한 값 (선택 사항: 모양과 무관한 조건이라 기본은 꺼짐)", optional: true },
    { key: "mult3", group: "extra", label: "3의 배수 개수", desc: "3으로 나누어떨어지는 번호의 개수 (선택 사항: 모양과 무관한 조건이라 기본은 꺼짐)", optional: true },
    { key: "rows", group: "extra", label: "용지 가로줄 수", desc: "7칸짜리 용지에서 번호가 놓인 가로줄의 수" },
    { key: "cols", group: "extra", label: "용지 세로칸 수", desc: "7칸짜리 용지에서 번호가 놓인 세로칸의 수" },
    { key: "prevSame", group: "dyn", label: "직전 회차와 같은 번호", desc: "직전 회차 당첨번호와 겹치는 개수" },
    { key: "prevNeighbor", group: "dyn", label: "직전 회차 이웃수", desc: "직전 회차 번호의 ±1에 해당하는 번호의 개수" },
    { key: "recent5", group: "dyn", label: "최근 5회에 나온 번호", desc: "최근 5회 당첨번호에 한 번이라도 나온 번호의 개수" },
    { key: "cold10", group: "dyn", label: "최근 10회에 안 나온 번호", desc: "최근 10회 동안 한 번도 안 나온 번호의 개수" },
    { key: "hot10", group: "dyn", label: "최근 10회 2번 이상 나온 번호", desc: "최근 10회 동안 2번 이상 나온 번호의 개수" },
  ];
  const IDX = {};
  CONDITIONS.forEach((c, i) => (IDX[c.key] = i));
  const NF = CONDITIONS.length;
  // extra slots used only by the popularity model
  const X_ROWMAX = NF, X_COLMAX = NF + 1, X_LE12 = NF + 2, X_LE9 = NF + 3, X_M5 = NF + 4, X_M7 = NF + 5, X_EQGAP = NF + 6, NTOT = NF + 7;

  // only patterns that cannot be expressed as a range stay as on/off switches;
  // 4연속, 구간 몰림, 같은 끝수, 낮은 AC값 are controlled by the range of the matching condition
  const EXTREMES = [
    { key: "equalGap", label: "등간격 조합", desc: "번호 사이 간격이 모두 같은 조합 (예: 5, 10, 15, 20, 25, 30)", test: (f) => f[X_EQGAP] === 1 },
    { key: "all31", label: "6개 모두 31 이하", desc: "생일 날짜로만 만들 수 있는 조합. 사람들이 많이 고르는 유형", test: (f) => f[IDX.hi32] === 0 },
  ];

  function popcount(x) {
    x = x - ((x >>> 1) & 0x55555555);
    x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
    return (((x + (x >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
  }
  const maskLo = (c) => { let m = 0; for (let i = 0; i < 6; i++) if (c[i] <= 30) m |= 1 << (c[i] - 1); return m; };
  const maskHi = (c) => { let m = 0; for (let i = 0; i < 6; i++) if (c[i] > 30) m |= 1 << (c[i] - 31); return m; };

  // context built from the draw history (draws: [no, date, n1..n6, bonus], oldest first)
  function buildContext(data) {
    const draws = data.draws, n = draws.length;
    const nums = (d) => d.slice(2, 8);
    const last = new Uint8Array(47), nb = new Uint8Array(47), c5 = new Uint8Array(47), c10 = new Uint8Array(47);
    nums(draws[n - 1]).forEach((x) => { last[x] = 1; if (x > 1) nb[x - 1] = 1; if (x < 45) nb[x + 1] = 1; });
    for (let i = Math.max(0, n - 10); i < n; i++) nums(draws[i]).forEach((x) => { c10[x]++; if (i >= n - 5) c5[x]++; });
    const pastLo = new Int32Array(n), pastHi = new Int32Array(n);
    draws.forEach((d, i) => { const c = nums(d); pastLo[i] = maskLo(c); pastHi[i] = maskHi(c); });
    return { last, nb, c5, c10, pastLo, pastHi, n, model: data.model, latest: draws[n - 1] };
  }

  const zc = new Uint8Array(5), ldc = new Uint8Array(10), rowc = new Uint8Array(7), colc = new Uint8Array(7), seen = new Uint8Array(46);

  // c: sorted array of 6 numbers; f: Int16Array(NTOT) filled in place
  function features(c, ctx, f) {
    let odd = 0, low = 0, sum = 0, primes = 0, hi = 0, m3 = 0, ldSum = 0, le12 = 0, le9 = 0, m5 = 0, m7 = 0;
    let prevSame = 0, prevNb = 0, r5 = 0, cold = 0, hot = 0;
    zc.fill(0); ldc.fill(0); rowc.fill(0); colc.fill(0);
    for (let i = 0; i < 6; i++) {
      const x = c[i];
      odd += x & 1; if (x <= 22) low++; sum += x; primes += PRIME[x]; if (x >= 32) hi++;
      if (x % 3 === 0) m3++; if (x % 5 === 0) m5++; if (x % 7 === 0) m7++;
      const d = x % 10; ldSum += d; ldc[d]++;
      zc[((x - 1) / 10) | 0]++; rowc[((x - 1) / 7) | 0]++; colc[(x - 1) % 7]++;
      if (x <= 12) le12++; if (x <= 9) le9++;
      prevSame += ctx.last[x]; prevNb += ctx.nb[x];
      if (ctx.c5[x] > 0) r5++; if (ctx.c10[x] === 0) cold++; if (ctx.c10[x] >= 2) hot++;
    }
    let zones = 0, zoneMax = 0; for (let i = 0; i < 5; i++) { if (zc[i]) zones++; if (zc[i] > zoneMax) zoneMax = zc[i]; }
    let ldMax = 0; for (let i = 0; i < 10; i++) if (ldc[i] > ldMax) ldMax = ldc[i];
    let rows = 0, cols = 0, rowMax = 0, colMax = 0;
    for (let i = 0; i < 7; i++) { if (rowc[i]) rows++; if (colc[i]) cols++; if (rowc[i] > rowMax) rowMax = rowc[i]; if (colc[i] > colMax) colMax = colc[i]; }
    let run = 1, cur = 1, maxGap = 0, minGap = 99, pairs = 0, eq = 1;
    const g0 = c[1] - c[0];
    for (let i = 1; i < 6; i++) {
      const g = c[i] - c[i - 1];
      if (g === 1) { cur++; pairs++; if (cur > run) run = cur; } else cur = 1;
      if (g > maxGap) maxGap = g; if (g < minGap) minGap = g; if (g !== g0) eq = 0;
    }
    seen.fill(0); let distinct = 0;
    for (let i = 0; i < 5; i++) for (let j = i + 1; j < 6; j++) { const d = c[j] - c[i]; if (!seen[d]) { seen[d] = 1; distinct++; } }
    f[0] = odd; f[1] = low; f[2] = sum; f[3] = distinct - 5; f[4] = run; f[5] = c[5] - c[0]; f[6] = zones; f[7] = zoneMax; f[8] = ldMax; f[9] = primes; f[10] = hi;
    f[11] = c[0]; f[12] = c[5]; f[13] = maxGap; f[14] = c[1]; f[15] = c[2]; f[16] = c[3]; f[17] = c[4]; f[18] = minGap; f[19] = pairs; f[20] = ldSum; f[21] = m3;
    f[22] = rows; f[23] = cols; f[24] = prevSame; f[25] = prevNb; f[26] = r5; f[27] = cold; f[28] = hot;
    f[X_ROWMAX] = rowMax; f[X_COLMAX] = colMax; f[X_LE12] = le12; f[X_LE9] = le9; f[X_M5] = m5; f[X_M7] = m7; f[X_EQGAP] = eq;
    return f;
  }

  // popularity score (log scale, higher = picked by more people); same model as analysis/kr_model.py
  function popScore(c, f, model) {
    const w = model.numberWeights, cf = model.patternCoef, mu = model.mu, sd = model.sd;
    let s = 0; for (let i = 0; i < 6; i++) s += w[c[i] - 1];
    const z = (f[IDX.sum] - 138) / 31.9;
    const v = [f[IDX.hi32] === 0 ? 1 : 0, f[IDX.hi32] >= 3 ? 1 : 0, f[IDX.hi32] >= 4 ? 1 : 0, z, z * z, f[IDX.consecPairs], f[IDX.run] >= 3 ? 1 : 0,
      f[X_LE12], f[X_LE9], f[X_ROWMAX], f[X_COLMAX], f[IDX.lastDigitMax], f[IDX.minGap], f[IDX.range], f[IDX.odd], f[IDX.primes], f[X_M5], f[X_M7]];
    for (let i = 0; i < v.length; i++) s += ((v[i] - mu[i]) / sd[i]) * cf[i];
    return s - model.shift;
  }
  // 0 = least popular, 100 = most popular
  function popPercentile(score, model) {
    const q = model.quantiles; let lo = 0, hi = q.length - 1;
    if (score <= q[0]) return 0; if (score >= q[hi]) return 100;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (q[mid] <= score) lo = mid; else hi = mid; }
    return ((lo + (score - q[lo]) / (q[hi] - q[lo] || 1)) / (q.length - 1)) * 100;
  }
  const popThreshold = (excludeTopPct, model) => {
    const q = model.quantiles, p = (1 - excludeTopPct / 100) * (q.length - 1), i = Math.floor(p);
    return i >= q.length - 1 ? q[q.length - 1] : q[i] + (q[i + 1] - q[i]) * (p - i);
  };
  function maxPastMatch(c, ctx) {
    const lo = maskLo(c), hi = maskHi(c); let best = 0;
    for (let i = 0; i < ctx.n; i++) { const m = popcount(lo & ctx.pastLo[i]) + popcount(hi & ctx.pastHi[i]); if (m > best) best = m; }
    return best;
  }

  const span = (a, b) => { const o = []; for (let i = a; i <= b; i++) o.push(i); return o; };
  const allowed = (k, v) => (k.vals ? k.vals.includes(v) : v >= k.lo && v <= k.hi);
  function defaultSettings(data, level) {
    const lv = level || 80, s = { level: lv, cond: {}, extreme: {}, pop: { on: true, pct: 50 }, past: { on: true, match: 5 }, fixed: [], excluded: [], tickets: 5, maxShare: 0 };
    CONDITIONS.forEach((c) => { const r = data.ranges[c.key]; s.cond[c.key] = { on: !c.optional, lo: r["lo" + lv], hi: r["hi" + lv] }; if (c.multi) s.cond[c.key].vals = span(r["lo" + lv], r["hi" + lv]); });
    EXTREMES.forEach((e) => (s.extreme[e.key] = true));
    return s;
  }

  // compile settings into a fast test
  function compile(settings, ctx) {
    const lo = new Int16Array(NF).fill(-999), hi = new Int16Array(NF).fill(999), act = [], sets = [];
    CONDITIONS.forEach((c, i) => { const k = settings.cond[c.key]; if (k && k.on) { if (k.vals) { let m = 0; k.vals.forEach((v) => (m |= 1 << v)); sets.push([i, m]); } else { lo[i] = k.lo; hi[i] = k.hi; act.push(i); } } });
    const ext = EXTREMES.filter((e) => settings.extreme[e.key]);
    const popOn = settings.pop.on, thr = popOn ? popThreshold(settings.pop.pct, ctx.model) : 0;
    const pastOn = settings.past.on, pastK = settings.past.match;
    const f = new Int16Array(NTOT);
    return function passes(c) {
      features(c, ctx, f);
      for (let a = 0; a < act.length; a++) { const i = act[a]; if (f[i] < lo[i] || f[i] > hi[i]) return false; }
      for (let a = 0; a < sets.length; a++) if (!((sets[a][1] >> f[sets[a][0]]) & 1)) return false;
      for (let e = 0; e < ext.length; e++) if (ext[e].test(f)) return false;
      if (popOn && !(popScore(c, f, ctx.model) < thr)) return false;
      if (pastOn && maxPastMatch(c, ctx) >= pastK) return false;
      return true;
    };
  }

  // full report for one combination (used by the "번호 검사" tab and for showing results)
  function inspect(c, settings, ctx) {
    const f = features(c, ctx, new Int16Array(NTOT));
    const rows = CONDITIONS.map((cd, i) => { const k = settings.cond[cd.key]; return { key: cd.key, label: cd.label, group: cd.group, value: f[i], on: k.on, lo: k.lo, hi: k.hi, vals: k.vals, pass: allowed(k, f[i]) }; });
    const ext = EXTREMES.map((e) => ({ key: e.key, label: e.label, on: !!settings.extreme[e.key], hit: e.test(f) }));
    const score = popScore(c, f, ctx.model), pct = popPercentile(score, ctx.model), past = maxPastMatch(c, ctx);
    const ok = rows.every((r) => !r.on || r.pass) && ext.every((e) => !e.on || !e.hit) && (!settings.pop.on || score < popThreshold(settings.pop.pct, ctx.model)) && (!settings.past.on || past < settings.past.match);
    return { rows, ext, popPct: pct, pastMatch: past, ok, f };
  }

  function comb(n, k) { if (k < 0 || k > n) return 0; let r = 1; for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i; return Math.round(r); }
  function pools(settings) {
    const fixed = [...new Set(settings.fixed)].sort((a, b) => a - b), ex = new Set(settings.excluded), free = [];
    for (let x = 1; x <= 45; x++) if (!ex.has(x) && !fixed.includes(x)) free.push(x);
    return { fixed, free, need: 6 - fixed.length, total: comb(free.length, 6 - fixed.length) };
  }
  function randomCombo(p, rnd) {
    const a = p.free.slice(), out = p.fixed.slice();
    for (let i = 0; i < p.need; i++) { const j = i + Math.floor(rnd() * (a.length - i)); const t = a[i]; a[i] = a[j]; a[j] = t; out.push(a[i]); }
    return out.sort((x, y) => x - y);
  }

  // sampling estimate of how many combinations remain
  function estimate(settings, ctx, samples, rnd) {
    const p = pools(settings); if (p.need < 0 || p.free.length < p.need) return { total: 0, remain: 0, rate: 0, samples: 0 };
    const passes = compile(settings, ctx); let ok = 0; rnd = rnd || Math.random;
    for (let i = 0; i < samples; i++) if (passes(randomCombo(p, rnd))) ok++;
    return { total: p.total, remain: Math.round((ok / samples) * p.total), rate: ok / samples, samples, hits: ok };
  }

  // exact count by walking every combination; onProgress(done, total) ; returns a function step() -> finished?
  function exactCounter(settings, ctx) {
    const p = pools(settings), passes = compile(settings, ctx), k = p.need, n = p.free.length;
    const idx = []; for (let i = 0; i < k; i++) idx.push(i);
    const st = { done: 0, count: 0, total: p.total, finished: k < 0 || n < k };
    const c = new Array(6);
    st.step = function (budget) {
      for (let b = 0; b < budget && !st.finished; b++) {
        let a = 0, bI = 0; // merge fixed + chosen (both sorted)
        for (let t = 0; t < 6; t++) { if (bI >= k || (a < p.fixed.length && p.fixed[a] < p.free[idx[bI]])) c[t] = p.fixed[a++]; else c[t] = p.free[idx[bI++]]; }
        if (passes(c)) st.count++;
        st.done++;
        let i = k - 1; while (i >= 0 && idx[i] === n - k + i) i--;
        if (i < 0) { st.finished = true; break; }
        idx[i]++; for (let j = i + 1; j < k; j++) idx[j] = idx[j - 1] + 1;
      }
      return st.finished;
    };
    return st;
  }

  // draw tickets at random from the remaining set; tickets share at most maxShare non-fixed numbers with each other
  function generate(settings, ctx, rnd) {
    const p = pools(settings), passes = compile(settings, ctx), out = [], fixed = new Set(p.fixed); rnd = rnd || Math.random;
    let tries = 0; const limit = 3000000;
    if (p.need < 0 || p.free.length < p.need) return { tickets: out, tries, exhausted: true };
    while (out.length < settings.tickets && tries < limit) {
      tries++;
      const c = randomCombo(p, rnd);
      if (!passes(c)) continue;
      let clash = false;
      for (const t of out) { let sh = 0; for (const x of c) if (!fixed.has(x) && t.includes(x)) sh++; if (sh > settings.maxShare || (p.need === 0)) { clash = true; break; } }
      if (clash) continue;
      out.push(c);
    }
    return { tickets: out, tries, exhausted: out.length < settings.tickets };
  }

  const api = { span, CONDITIONS, EXTREMES, IDX, buildContext, features, popScore, popPercentile, maxPastMatch, defaultSettings, compile, inspect, estimate, exactCounter, generate, pools, comb, NTOT };
  root.LottoEngine = api;
  if (typeof module !== "undefined") module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
