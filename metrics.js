/* Every metric on the page. Plain functions, no libraries. null means "undefined". */
(function (root) {
  const M = root.M = {}, sum = a => a.reduce((x, y) => x + y, 0), mean = a => a.length ? sum(a) / a.length : null, div = (a, b) => b === 0 ? null : a / b;
  M.div = div; M.mean = mean;
  M.median = a => { const s = [...a].sort((x, y) => x - y), n = s.length; return n ? (n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2) : null; };
  /* Same as numpy.percentile (linear). */
  M.pct = (a, p) => { if (!a.length) return null; const s = Float64Array.from(a).sort(), k = (s.length - 1) * p / 100, f = Math.floor(k), c = Math.min(f + 1, s.length - 1); return s[f] + (s[c] - s[f]) * (k - f); };
  const ranks = a => { const o = a.map((v, i) => i).sort((i, j) => a[i] - a[j]), r = Array(a.length); for (let i = 0; i < o.length;) { let j = i; while (j + 1 < o.length && a[o[j + 1]] === a[o[i]]) j++; for (let k = i; k <= j; k++) r[o[k]] = (i + j) / 2 + 1; i = j + 1; } return r; };

  /* ---------- Classification ---------- */
  M.confusion = (y, s, t) => { let tp = 0, fp = 0, fn = 0, tn = 0; y.forEach((v, i) => { const p = s[i] >= t; v ? p ? tp++ : fn++ : p ? fp++ : tn++; }); return { tp, fp, fn, tn, n: y.length }; };
  M.binary = c => { const { tp, fp, fn, tn, n } = c, rec = div(tp, tp + fn), spec = div(tn, tn + fp), acc = div(tp + tn, n), pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n), d = Math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn));
    return { acc, rec, spec, prec: div(tp, tp + fp), npv: div(tn, tn + fn), bal: rec === null || spec === null ? null : (rec + spec) / 2, f1: div(2 * tp, 2 * tp + fp + fn), mcc: d ? (tp * tn - fp * fn) / d : null, kappa: pe === 1 ? null : (acc - pe) / (1 - pe), pe }; };
  M.auc = (y, s) => { const r = ranks(s), P = sum(y), N = y.length - P; return P && N ? (sum(r.filter((_, i) => y[i])) - P * (P + 1) / 2) / (P * N) : null; };
  const sweep = (y, s) => { const o = s.map((_, i) => i).sort((i, j) => s[j] - s[i]), pts = []; let tp = 0, fp = 0; o.forEach((i, k) => { y[i] ? tp++ : fp++; if (k === o.length - 1 || s[o[k + 1]] !== s[i]) pts.push({ t: s[i], tp, fp }); }); return pts; };
  M.roc = (y, s) => { const P = sum(y), N = y.length - P; return [[0, 0], ...sweep(y, s).map(p => [N ? p.fp / N : 0, P ? p.tp / P : 0])]; };
  M.pr = (y, s) => { const P = sum(y); return sweep(y, s).map(p => [P ? p.tp / P : 0, p.tp / (p.tp + p.fp)]); };
  M.ap = (y, s) => { if (!sum(y)) return null; let r = 0, a = 0; for (const [R, p] of M.pr(y, s)) { a += (R - r) * p; r = R; } return a; };
  M.brier = (y, s) => mean(y.map((v, i) => (s[i] - v) ** 2));
  M.bins = (y, s, B = 10) => { const b = Array.from({ length: B }, () => ({ n: 0, conf: 0, acc: 0 })); y.forEach((v, i) => { const k = Math.min(B - 1, Math.floor(s[i] * B + 1e-12)); b[k].n++; b[k].conf += s[i]; b[k].acc += v; }); b.forEach(q => { if (q.n) { q.conf /= q.n; q.acc /= q.n; } }); return b; };
  M.ece = (y, s, B = 10) => sum(M.bins(y, s, B).map(b => b.n / y.length * Math.abs(b.acc - b.conf)));
  /* C[i][j]: truly i, called j */
  M.multi = C => { const k = C.length, n = sum(C.flat()), row = C.map(sum), col = C.map((_, j) => sum(C.map(r => r[j]))), tp = C.map((r, i) => r[i]), z = v => v === null ? 0 : v; if (!n) return null;
    const per = C.map((_, i) => ({ prec: div(tp[i], col[i]), rec: div(tp[i], row[i]), f1: div(2 * tp[i], row[i] + col[i]), sup: row[i] })), f = (key, w) => sum(per.map((p, i) => z(p[key]) * (w ? row[i] / n : 1 / k))), acc = sum(tp) / n, pe = sum(row.map((r, i) => r * col[i])) / (n * n), c = sum(tp), cov = c * n - sum(row.map((r, i) => r * col[i])), den = Math.sqrt((n * n - sum(col.map(v => v * v))) * (n * n - sum(row.map(v => v * v)))), seen = per.filter(p => p.sup);
    return { per, acc, micro: acc, macroP: f('prec'), macroR: f('rec'), macroF: f('f1'), weightF: f('f1', 1), bal: mean(seen.map(p => p.rec)), kappa: pe === 1 ? null : (acc - pe) / (1 - pe), mcc: den ? cov / den : null, n }; };

  /* ---------- Segmentation (masks are Uint8Array, 0 or 1) ---------- */
  M.overlap = (g, p) => { let tp = 0, fp = 0, fn = 0; for (let i = 0; i < g.length; i++) if (g[i]) p[i] ? tp++ : fn++; else if (p[i]) fp++; const tn = g.length - tp - fp - fn; return { tp, fp, fn, tn, n: g.length, dice: div(2 * tp, 2 * tp + fp + fn), iou: div(tp, tp + fp + fn), prec: div(tp, tp + fp), rec: div(tp, tp + fn), acc: (tp + tn) / g.length, vol: div(tp + fp - (tp + fn), tp + fn) }; };
  /* Edge pixels: those with at least one of four neighbours outside the mask. */
  M.edge = (m, w, h) => { const o = []; for (let y = 0, i = 0; y < h; y++) for (let x = 0; x < w; x++, i++) if (m[i] && (!x || !y || x === w - 1 || y === h - 1 || !m[i - 1] || !m[i + 1] || !m[i - w] || !m[i + w])) o.push(i); return o; };
  /* Exact distance from every pixel to the nearest listed pixel (Felzenszwalb and Huttenlocher). Also returns which pixel that was. */
  M.edt = (list, w, h) => {
    const INF = 1e15, f = new Float64Array(w * h).fill(INF), near = new Int32Array(w * h); for (const i of list) { f[i] = 0; near[i] = i; }
    const line = (n, at, set) => { const v = new Int32Array(n), z = new Float64Array(n + 1), a = new Float64Array(n), b = new Int32Array(n); for (let q = 0; q < n; q++) [a[q], b[q]] = at(q); let k = 0; v[0] = 0; z[0] = -INF; z[1] = INF; for (let q = 1; q < n; q++) { let s; do { const r = v[k]; s = (a[q] + q * q - a[r] - r * r) / (2 * q - 2 * r); } while (s <= z[k] && --k > -1); k++; v[k] = q; z[k] = s; z[k + 1] = INF; } k = 0; for (let q = 0; q < n; q++) { while (z[k + 1] < q) k++; const r = v[k]; set(q, (q - r) ** 2 + a[r], b[r]); } };
    for (let x = 0; x < w; x++) line(h, q => [f[q * w + x], near[q * w + x]], (q, d, n) => { f[q * w + x] = d; near[q * w + x] = n; });
    for (let y = 0; y < h; y++) line(w, q => [f[y * w + q], near[y * w + q]], (q, d, n) => { f[y * w + q] = d; near[y * w + q] = n; });
    return { d: f.map(Math.sqrt), near };
  };
  M.surface = (g, p, w, h, tol = 2) => {
    const a = M.edge(p, w, h), b = M.edge(g, w, h); if (!a.length || !b.length) return { hd: null, hd95: null, hd95m: null, assd: null, nsd: null, na: a.length, nb: b.length };
    const B = M.edt(b, w, h), A = M.edt(a, w, h), da = a.map(i => B.d[i]), db = b.map(i => A.d[i]), all = da.concat(db); let hd = -1, far = null; da.forEach((d, k) => { if (d > hd) { hd = d; far = [a[k], B.near[a[k]]]; } }); db.forEach((d, k) => { if (d > hd) { hd = d; far = [b[k], A.near[b[k]]]; } });
    const ok = all.filter(d => d <= tol).length; return { ed: [a, da, b, db], hd, far, hd95: M.pct(all, 95), hd95m: Math.max(M.pct(da, 95), M.pct(db, 95)), assd: mean(all), nsd: ok / all.length, ok, na: a.length, nb: b.length, ma: mean(da), mb: mean(db) };
  };

  /* ---------- Detection. A box is {img, cls, x, y, w, h}; predictions also have s ---------- */
  M.iou = (a, b) => { const w = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x), h = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y); if (w <= 0 || h <= 0) return 0; const i = w * h; return i / (a.w * a.h + b.w * b.h - i); };
  /* COCO matching: most confident first, each takes the free true box it overlaps most. */
  M.match = (gt, pr, thr) => { const used = new Set(), o = pr.map((p, i) => i).sort((i, j) => pr[j].s - pr[i].s || i - j), res = Array(pr.length); for (const i of o) { let best = Math.min(thr, 1 - 1e-10), m = -1; gt.forEach((g, k) => { if (used.has(k) || g.img !== pr[i].img || g.cls !== pr[i].cls) return; const v = M.iou(pr[i], g); if (v >= best) { best = v; m = k; } }); if (m > -1) used.add(m); res[i] = { gt: m, iou: m > -1 ? best : 0 }; } return { res, used, order: o }; };
  M.prCurve = (gt, pr, thr) => { const { res, order } = M.match(gt, pr, thr); let tp = 0, fp = 0; return order.map(i => { res[i].gt > -1 ? tp++ : fp++; return { r: gt.length ? tp / gt.length : 0, p: tp / (tp + fp), tp, fp, s: pr[i].s }; }); };
  /* COCO AP: precision read at 101 recall levels, after making it never rise again to the right. */
  M.ap101 = (gt, pr, thr) => { if (!gt.length) return null; const c = M.prCurve(gt, pr, thr), p = c.map(q => q.p); for (let i = p.length - 2; i >= 0; i--) p[i] = Math.max(p[i], p[i + 1]); let a = 0; for (let k = 0; k <= 100; k++) { const i = c.findIndex(q => q.r >= k / 100 - 1e-12); if (i > -1) a += p[i]; } return a / 101; };
  M.map = (gt, pr, thrs) => { const cl = [...new Set(gt.map(g => g.cls))], v = cl.flatMap(c => thrs.map(t => M.ap101(gt.filter(g => g.cls === c), pr.filter(p => p.cls === c), t))); return mean(v); };
  M.COCO = Array.from({ length: 10 }, (_, i) => +(.5 + i * .05).toFixed(2));
  M.froc = (gt, pr, thr, nImg) => { const { res, order } = M.match(gt, pr, thr), pts = [[0, 0]]; let tp = 0, fp = 0; order.forEach((i, k) => { res[i].gt > -1 ? tp++ : fp++; if (k === order.length - 1 || pr[order[k + 1]].s !== pr[i].s) pts.push([fp / nImg, gt.length ? tp / gt.length : 0]); }); return pts; };
  M.sensAt = (pts, r) => Math.max(...pts.filter(p => p[0] <= r + 1e-12).map(p => p[1]));

  /* ---------- Regression ---------- */
  M.pearson = (a, b) => { const x = mean(a), y = mean(b); let sxy = 0, sx = 0, sy = 0; a.forEach((v, i) => { sxy += (v - x) * (b[i] - y); sx += (v - x) ** 2; sy += (b[i] - y) ** 2; }); return sx < 1e-18 || sy < 1e-18 ? null : sxy / Math.sqrt(sx * sy); };
  /* 95% Wilson interval for k right out of n. */
  M.wilson = (k, n) => { const z = 1.959963984540054, p = k / n, d = 1 + z * z / n, c = (p + z * z / (2 * n)) / d, h = z / d * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return [Math.max(0, c - h), Math.min(1, c + h)]; };
  M.reg = (y, p) => { const n = y.length, e = p.map((v, i) => v - y[i]), my = mean(y), mp = mean(p), sse = sum(e.map(v => v * v)), sst = sum(y.map(v => (v - my) ** 2)), bias = mean(e), sd = Math.sqrt(sum(e.map(v => (v - bias) ** 2)) / (n - 1)), sxy = sum(y.map((v, i) => (v - my) * (p[i] - mp))) / n, vx = sst / n, vy = sum(p.map(v => (v - mp) ** 2)) / n;
    return { n, sse, sst, mae: mean(e.map(Math.abs)), mse: sse / n, rmse: Math.sqrt(sse / n), mape: y.some(v => v === 0) ? null : 100 * mean(e.map((v, i) => Math.abs(v / y[i]))), r2: sst ? 1 - sse / sst : null, r: M.pearson(y, p), rho: M.pearson(ranks(y), ranks(p)), ccc: vx + vy + (my - mp) ** 2 ? 2 * sxy / (vx + vy + (my - mp) ** 2) : null, bias, sd, lo: bias - 1.96 * sd, hi: bias + 1.96 * sd, my, mp }; };

  /* ---------- Image similarity (grey images 0 to 255, row by row) ---------- */
  M.mse = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2; return s / a.length; };
  M.psnr = (m, R = 255) => m === 0 ? Infinity : 10 * Math.log10(R * R / m);
  M.mae = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]); return s / a.length; };
  M.ncc = (a, b) => M.pearson(Array.from(a), Array.from(b));
  /* SSIM as in scikit-image: 7 x 7 window, sample covariance, K1 = 0.01, K2 = 0.03. */
  M.ssim = (a, b, w, h, R = 255) => { const W = 7, S = f => { const t = new Float64Array((w + 1) * (h + 1)); for (let y = 0; y < h; y++) { let r = 0; for (let x = 0; x < w; x++) { r += f(y * w + x); t[(y + 1) * (w + 1) + x + 1] = t[y * (w + 1) + x + 1] + r; } } return (x, y) => t[(y + W) * (w + 1) + x + W] - t[y * (w + 1) + x + W] - t[(y + W) * (w + 1) + x] + t[y * (w + 1) + x]; }; const A = S(i => a[i]), B = S(i => b[i]), AA = S(i => a[i] * a[i]), BB = S(i => b[i] * b[i]), AB = S(i => a[i] * b[i]), n = 49, c1 = (.01 * R) ** 2, c2 = (.03 * R) ** 2, k = n / (n - 1); let s = 0, q = 0; for (let y = 0; y + W <= h; y++) for (let x = 0; x + W <= w; x++) { const ua = A(x, y) / n, ub = B(x, y) / n, va = k * (AA(x, y) / n - ua * ua), vb = k * (BB(x, y) / n - ub * ub), cv = k * (AB(x, y) / n - ua * ub); s += (2 * ua * ub + c1) * (2 * cv + c2) / ((ua * ua + ub * ub + c1) * (va + vb + c2)); q++; } return s / q; };
  /* Smooth shrinking, the same Lanczos filter that Pillow uses. */
  M.resize = (a, w, h, W, H) => { const sinc = x => x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x), L = x => Math.abs(x) < 3 ? sinc(x) * sinc(x / 3) : 0, wts = (n, N) => { const r = n / N, f = Math.max(1, r), sup = 3 * f; return Array.from({ length: N }, (_, i) => { const c = (i + .5) * r, lo = Math.max(0, Math.trunc(c - sup + .5)), hi = Math.min(n, Math.trunc(c + sup + .5)), k = []; for (let x = lo; x < hi; x++) k.push(L((x + .5 - c) / f)); const s = sum(k); return [lo, k.map(v => v / s)]; }); }, cl = v => Math.max(0, Math.min(255, Math.floor(v + .5))); let t = a, tw = w; if (W !== w) { const X = wts(w, W); t = new Float64Array(W * h); for (let y = 0; y < h; y++) for (let x = 0; x < W; x++) { const [lo, k] = X[x]; let s = 0; for (let j = 0; j < k.length; j++) s += a[y * w + lo + j] * k[j]; t[y * W + x] = cl(s); } tw = W; } if (H === h) return Float64Array.from(t); const Y = wts(h, H), o = new Float64Array(W * H); for (let y = 0; y < H; y++) { const [lo, k] = Y[y]; for (let x = 0; x < W; x++) { let s = 0; for (let j = 0; j < k.length; j++) s += t[(lo + j) * tw + x] * k[j]; o[y * W + x] = cl(s); } } return o; };
  const above = (v, c) => Array.from(v, x => x > c ? 1 : 0);
  M.ahash = (a, w, h) => { const r = M.resize(a, w, h, 8, 8); return above(r, mean(Array.from(r))); };
  M.dhash = (a, w, h) => { const r = M.resize(a, w, h, 9, 8), o = []; for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) o.push(r[y * 9 + x + 1] > r[y * 9 + x] ? 1 : 0); return o; };
  const COS = Array.from({ length: 8 }, (_, k) => Array.from({ length: 32 }, (_, n) => 2 * Math.cos(Math.PI * k * (2 * n + 1) / 64)));
  M.phash = (a, w, h) => { const r = M.resize(a, w, h, 32, 32), t = [], o = []; for (let k = 0; k < 8; k++) for (let x = 0; x < 32; x++) { let s = 0; for (let y = 0; y < 32; y++) s += r[y * 32 + x] * COS[k][y]; t.push(s); } for (let k = 0; k < 8; k++) for (let l = 0; l < 8; l++) { let s = 0; for (let x = 0; x < 32; x++) s += t[k * 32 + x] * COS[l][x]; o.push(s); } return above(o, M.median(o)); };
  /* Haar wavelet hash. With Haar, the low band is simply the average of each block. */
  M.whash = (a, w, h) => { const S = Math.max(8, 2 ** Math.floor(Math.log2(Math.min(w, h)))), r = M.resize(a, w, h, S, S), b = S / 8, o = Array(64).fill(0); for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) o[Math.floor(y / b) * 8 + Math.floor(x / b)] += r[y * S + x]; return above(o, M.median(o)); };
  M.hamming = (a, b) => sum(a.map((v, i) => v ^ b[i]));
})(typeof globalThis !== 'undefined' ? globalThis : self);
if (typeof module !== 'undefined') module.exports = globalThis.M;
