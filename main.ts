// Nonogram solver for make.fun "Build the best nonogram solver" (nonogram-solver-01-run-20261202).
//
// Method (three layers, cheapest first):
//   1. Exact: DP line solving to a fixed point, full probing, then depth-first search
//      branching over the consistent placements of the most constrained line.
//      Solves the small and medium puzzles outright.
//   2. Belief propagation: min-sum message passing between row and column factors
//      (each factor is a line's clue, its messages are forward/backward DP
//      min-marginals), with a small seeded random field to break symmetry and
//      batch decimation of the most confident cells. The decoded grid is checked
//      after every round; decimation stops early once the decode is close.
//   3. Residual exact search: from a close decode, unfix the cells of the violated
//      lines plus the least-confident cells and finish with the exact DFS.
//
// Deterministic: fixed seed sequence, fixed orderings, and every limit is counted
// in work units (line solves and BP iterations), never in wall-clock time, so two
// executions write the same bytes. No network, no files outside /input, /output,
// /bot and /tmp, no environment use beyond the two directory variables.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------- utilities
function rng32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { width, height, rows: lines.slice(1, 1 + height).map(clue), cols: lines.slice(1 + height, 1 + height + width).map(clue) };
}

function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}
const sameClue = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);

// Number of violated row+column clues of a full grid (FILLED/EMPTY only).
function violations(p, grid) {
  const W = p.width, H = p.height;
  let bad = 0;
  for (let y = 0; y < H; y++) if (!sameClue(lineClue(grid.subarray(y * W, (y + 1) * W)), p.rows[y])) bad++;
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!sameClue(lineClue(col), p.cols[x])) bad++;
  }
  return bad;
}

function gridText(p, grid) {
  const W = p.width, H = p.height;
  const rows = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

// ------------------------------------------------------- exact line solving
// solveLineInto(line, clue, out, S): every cell the line solver alone settles.
// line/out: Int8Array of 0/1/2. Returns false on contradiction. S holds scratch.
function solveLineInto(line, clue, out, S) {
  const L = line.length, k = clue.length;
  const { fwd, bwd, canE, fillMark, preE, preF } = S;
  const W1 = L + 1;
  preE[0] = 0; preF[0] = 0;
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noE = (s, e) => preE[e] - preE[s] === 0;
  const noF = (s, e) => preF[e] - preF[s] === 0;
  fwd.fill(0, 0, (k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1, prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (fwd[base + i - 1] === 1 && line[i - 1] !== FILLED) ok = 1;
      const s = i - len;
      if (!ok && s >= 0 && noE(s, i)) {
        if (j === 1) ok = fwd[s] === 1 ? 1 : 0;
        else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1) ok = 1;
      }
      fwd[base + i] = ok;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  bwd.fill(0, 0, (k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2, next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1] === 1) ok = 1;
      const e = i + len;
      if (!ok && e <= L && noE(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1 ? 1 : 0;
        else if (e < L && line[e] !== FILLED && bwd[next + e + 1] === 1) ok = 1;
      }
      bwd[base + i] = ok;
    }
  }
  canE.fill(0, 0, L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canE[c] = 1; break; }
    }
  }
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const prev = j * W1;
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      let left;
      if (j === 0) left = fwd[s] === 1;
      else left = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = bwd[k * W2 + e] === 1;
      else right = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++; fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0, e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Count consistent placements of a line, capped at cap+1.
function countPlacements(line, clue, cap, S) {
  const L = line.length, k = clue.length;
  const { preE, preF } = S;
  preE[0] = 0; preF[0] = 0;
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noE = (s, e) => preE[e] - preE[s] === 0;
  const noF = (s, e) => preF[e] - preF[s] === 0;
  let next = new Float64Array(L + 2);
  for (let i = 0; i <= L; i++) next[i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const cur = new Float64Array(L + 2);
    for (let i = L - 1; i >= 0; i--) {
      let tot = 0;
      if (line[i] !== FILLED) tot += cur[i + 1];
      const e = i + len;
      if (e <= L && noE(i, e)) {
        if (j === k - 1) tot += noF(e, L) ? 1 : 0;
        else if (e < L && line[e] !== FILLED) tot += next[e + 1];
      }
      cur[i] = tot > cap ? cap + 1 : tot;
    }
    next = cur;
  }
  return next[0];
}

// Enumerate the consistent placements of a line (capped at cap).
function enumPlacements(line, clue, cap) {
  const L = line.length, k = clue.length;
  const out = [];
  const cur = new Int8Array(L).fill(EMPTY);
  function rec(j, i) {
    if (out.length >= cap) return;
    if (j === k) {
      for (let c = i; c < L; c++) if (line[c] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    for (let s = i; s + len <= L; s++) {
      let ok = true;
      for (let c = i; c < s; c++) if (line[c] === FILLED) { ok = false; break; }
      if (!ok) break;
      for (let c = s; c < s + len; c++) if (line[c] === EMPTY) { ok = false; break; }
      if (!ok) continue;
      if (j < k - 1) {
        if (s + len >= L || line[s + len] === FILLED) continue;
      } else {
        for (let c = s + len; c < L; c++) if (line[c] === FILLED) { ok = false; break; }
        if (!ok) continue;
      }
      for (let c = s; c < s + len; c++) cur[c] = FILLED;
      rec(j + 1, s + len + 1);
      for (let c = s; c < s + len; c++) cur[c] = EMPTY;
      if (out.length >= cap) return;
    }
  }
  rec(0, 0);
  return out;
}

// Exact solver: propagation + probing + DFS over line placements.
class ExactSolver {
  constructor(puzzle, budget) {
    this.W = puzzle.width; this.H = puzzle.height;
    this.rows = puzzle.rows; this.cols = puzzle.cols;
    this.budget = budget; this.work = 0; this.out = false; this.nodes = 0;
    const maxL = Math.max(this.W, this.H);
    const maxK = 40;
    this.S = {
      fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
      bwd: new Uint8Array((maxK + 1) * (maxL + 2)),
      canE: new Uint8Array(maxL),
      fillMark: new Int32Array(maxL + 1),
      preE: new Int32Array(maxL + 1),
      preF: new Int32Array(maxL + 1),
    };
    this.lineBuf = new Int8Array(maxL);
    this.lineOut = new Int8Array(maxL);
  }
  solveLineInto(line, clue, out) { return solveLineInto(line, clue, out, this.S); }
  propagate(grid, dirtyRows, dirtyCols) {
    const { W, H } = this;
    const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
    const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
    for (let more = true; more;) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unk = 0;
        for (let x = 0; x < W; x++) { const v = grid[y * W + x]; this.lineBuf[x] = v; if (v === UNKNOWN) unk++; }
        if (unk === 0) continue;
        if (++this.work > this.budget) { this.out = true; return 'stuck'; }
        if (!this.solveLineInto(this.lineBuf.subarray(0, W), this.rows[y], this.lineOut.subarray(0, W))) return 'contradiction';
        for (let x = 0; x < W; x++) if (this.lineOut[x] !== this.lineBuf[x]) { grid[y * W + x] = this.lineOut[x]; colDirty[x] = 1; more = true; }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) { const v = grid[y * W + x]; this.lineBuf[y] = v; if (v === UNKNOWN) unk++; }
        if (unk === 0) continue;
        if (++this.work > this.budget) { this.out = true; return 'stuck'; }
        if (!this.solveLineInto(this.lineBuf.subarray(0, H), this.cols[x], this.lineOut.subarray(0, H))) return 'contradiction';
        for (let y = 0; y < H; y++) if (this.lineOut[y] !== this.lineBuf[y]) { grid[y * W + x] = this.lineOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
    // A grid with no unknown cell left is solved only if every line still fits:
    // a line that became full through another line's solve is skipped above
    // (unk === 0), so it is never re-checked unless verified here.
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    for (let y = 0; y < H; y++) {
      if (!sameClue(lineClue(grid.subarray(y * W, (y + 1) * W)), this.rows[y])) return 'contradiction';
    }
    for (let x = 0; x < W; x++) {
      const col = new Int8Array(H);
      for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
      if (!sameClue(lineClue(col), this.cols[x])) return 'contradiction';
    }
    return 'solved';
  }
  trial(grid, cell, value) {
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(this.H); dr[(cell / this.W) | 0] = 1;
    const dc = new Uint8Array(this.W); dc[cell % this.W] = 1;
    const st = this.propagate(g, dr, dc);
    return { grid: g, status: st };
  }
  // Full probing pass on grid in place. Stops early when a pass settles almost
  // nothing: on the large random puzzles probing is unproductive and the BP
  // phase below is the right tool, so do not burn the budget here.
  probe(grid) {
    let st = this.propagate(grid, null, null);
    if (st !== 'stuck') return st;
    for (let moved = true; moved && !this.out;) {
      moved = false;
      let unknownBefore = 0;
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknownBefore++;
      for (let cell = 0; cell < grid.length; cell++) {
        if (this.out) break;
        if (grid[cell] !== UNKNOWN) continue;
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'solved' && a.status === 'contradiction') { grid.set(b.grid); return 'solved'; }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        let changed = false;
        if (a.status === 'contradiction') { grid.set(b.grid); changed = true; }
        else if (b.status === 'contradiction') { grid.set(a.grid); changed = true; }
        else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) { grid[i] = a.grid[i]; changed = true; }
          }
          if (changed) {
            st = this.propagate(grid, null, null);
            if (st !== 'stuck') return st;
          }
        }
        if (changed) moved = true;
      }
      if (!this.out) {
        let unknownAfter = 0;
        for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknownAfter++;
        if (unknownBefore - unknownAfter <= 2) return 'stuck';
      }
    }
    return 'stuck';
  }
  pickLine(grid) {
    const { W, H } = this;
    let best = null;
    const buf = this.lineBuf;
    for (let y = 0; y < H; y++) {
      let unk = 0;
      for (let x = 0; x < W; x++) { buf[x] = grid[y * W + x]; if (buf[x] === UNKNOWN) unk++; }
      if (unk === 0) continue;
      const c = countPlacements(buf.subarray(0, W), this.rows[y], 64, this.S);
      if (c >= 2 && (!best || c < best.count)) { best = { isRow: true, idx: y, count: c }; if (c === 2) return best; }
    }
    for (let x = 0; x < W; x++) {
      let unk = 0;
      for (let y = 0; y < H; y++) { buf[y] = grid[y * W + x]; if (buf[y] === UNKNOWN) unk++; }
      if (unk === 0) continue;
      const c = countPlacements(buf.subarray(0, H), this.cols[x], 64, this.S);
      if (c >= 2 && (!best || c < best.count)) { best = { isRow: false, idx: x, count: c }; if (c === 2) return best; }
    }
    return best;
  }
  search(grid) {
    this.nodes++;
    if (this.out) return null;
    const st = this.propagate(grid, null, null);
    if (st === 'solved') return grid;
    if (st === 'contradiction' || this.out) return null;
    const { W, H } = this;
    const pick = this.pickLine(grid);
    if (!pick) return null;
    if (pick.count <= 64) {
      const line = this.lineBuf;
      let placements;
      if (pick.isRow) {
        for (let x = 0; x < W; x++) line[x] = grid[pick.idx * W + x];
        placements = enumPlacements(line.subarray(0, W), this.rows[pick.idx], 64);
        for (const pl of placements) {
          const g = grid.slice();
          for (let x = 0; x < W; x++) g[pick.idx * W + x] = pl[x];
          const r = this.search(g);
          if (r) return r;
          if (this.out) return null;
        }
      } else {
        for (let y = 0; y < H; y++) line[y] = grid[y * W + pick.idx];
        placements = enumPlacements(line.subarray(0, H), this.cols[pick.idx], 64);
        for (const pl of placements) {
          const g = grid.slice();
          for (let y = 0; y < H; y++) g[y * W + pick.idx] = pl[y];
          const r = this.search(g);
          if (r) return r;
          if (this.out) return null;
        }
      }
      return null;
    }
    let cell = -1;
    if (pick.isRow) {
      for (let x = 0; x < W; x++) if (grid[pick.idx * W + x] === UNKNOWN) { cell = pick.idx * W + x; break; }
    } else {
      for (let y = 0; y < H; y++) if (grid[y * W + pick.idx] === UNKNOWN) { cell = y * W + pick.idx; break; }
    }
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice(); g[cell] = v;
      const r = this.search(g);
      if (r) return r;
      if (this.out) return null;
    }
    return null;
  }
}

// ------------------------------------------------- belief propagation (BP)
// Min-marginals for one line factor: inF/inE are the incoming costs per cell
// (from the other dimension plus priors); outF/outE are the factor's messages,
// normalised so min(outF[c], outE[c]) = 0.
function lineMarginals(L, clue, inF, inE, outF, outE, F, B, prefF, prefE) {
  const k = clue.length;
  const W = L + 1;
  const INF = 1e18;
  prefF[0] = 0; prefE[0] = 0;
  for (let i = 0; i < L; i++) { prefF[i + 1] = prefF[i] + inF[i]; prefE[i + 1] = prefE[i] + inE[i]; }
  for (let i = 0; i <= L; i++) F[i] = prefE[i];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W, prev = (j - 1) * W;
    F[base + 0] = INF;
    for (let i = 1; i <= L; i++) {
      let best = F[base + i - 1] + inE[i - 1];
      const s = i - len;
      if (s >= 0) {
        const block = prefF[i] - prefF[s];
        let pre;
        if (j === 1) pre = F[s];
        else pre = s >= 1 ? F[prev + s - 1] + inE[s - 1] : INF;
        const v = pre + block;
        if (v < best) best = v;
      }
      F[base + i] = best;
    }
  }
  for (let i = 0; i <= L; i++) B[k * W + i] = prefE[L] - prefE[i];
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W, next = (j + 1) * W;
    B[base + L] = INF;
    for (let i = L - 1; i >= 0; i--) {
      let best = B[base + i + 1] + inE[i];
      const e = i + len;
      if (e <= L) {
        const block = prefF[e] - prefF[i];
        let suf;
        if (j === k - 1) suf = B[k * W + e];
        else suf = e < L ? inE[e] + B[next + e + 1] : INF;
        const v = block + suf;
        if (v < best) best = v;
      }
      B[base + i] = best;
    }
  }
  for (let c = 0; c < L; c++) { outF[c] = INF; outE[c] = INF; }
  for (let j = 0; j <= k; j++) {
    const fb = j * W;
    for (let c = 0; c < L; c++) {
      const v = F[fb + c] + B[fb + c + 1];
      if (v < outE[c]) outE[c] = v;
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const fb = j * W, nb = (j + 1) * W;
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      const block = prefF[e] - prefF[s];
      let pre;
      if (j === 0) pre = F[s];
      else pre = s >= 1 ? F[fb + s - 1] + inE[s - 1] : INF;
      if (pre >= INF / 2) continue;
      let suf;
      if (j === k - 1) suf = B[k * W + e];
      else suf = e < L ? inE[e] + B[nb + e + 1] : INF;
      if (suf >= INF / 2) continue;
      const P = pre + block + suf;
      for (let c = s; c < e; c++) {
        const v = P - inF[c];
        if (v < outF[c]) outF[c] = v;
      }
    }
  }
  for (let c = 0; c < L; c++) {
    const m = Math.min(outF[c], outE[c]);
    outF[c] -= m; outE[c] -= m;
  }
}

// BP decimation for one puzzle. Returns {sol, bestGrid, bestBelief, bestBad, iters}.
// `work` is a shared {bpIters} counter for the global budget; the run stops when
// it is exhausted. `earlyBad`: stop as soon as a decode violates this few lines.
function bpDecimate(p, seed, work, opts) {
  const W = p.width, H = p.height, N = W * H;
  const alpha = 0.5;
  const ipr = opts.ipr;
  const batchFrac = opts.batchFrac;
  const field = opts.field;
  const maxRounds = opts.maxRounds;
  const earlyBad = opts.earlyBad;
  const maxIters = opts.maxIters ?? Infinity; // per-seed BP iteration cap
  const startIters = work.bpIters;
  const maxL = Math.max(W, H), maxK = 40;
  const BIG = 1e6;
  const RF = new Float64Array(N), RE = new Float64Array(N);
  const CF = new Float64Array(N), CE = new Float64Array(N);
  const PF = new Float64Array(N), PE = new Float64Array(N);
  const rand = rng32(seed);
  for (let i = 0; i < N; i++) {
    const u = (rand() * 2 - 1) * field;
    PF[i] = -u; PE[i] = u;
  }
  const fixed = new Int8Array(N);
  const inF = new Float64Array(maxL), inE = new Float64Array(maxL);
  const outF = new Float64Array(maxL), outE = new Float64Array(maxL);
  const F = new Float64Array((maxK + 1) * (maxL + 1));
  const B = new Float64Array((maxK + 1) * (maxL + 1));
  const prefF = new Float64Array(maxL + 1), prefE = new Float64Array(maxL + 1);
  const grid = new Int8Array(N);
  const belief = new Float64Array(N);
  let bestBad = Infinity;
  const bestGrid = new Int8Array(N);
  const bestBelief = new Float64Array(N);
  let rounds = 0;
  const runBP = (iters) => {
    for (let it = 0; it < iters; it++) {
      if (work.bpIters >= work.bpCap) return false;
      if (work.bpIters - startIters >= maxIters) return false;
      work.bpIters++;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) { const i = y * W + x; inF[x] = CF[i] + PF[i]; inE[x] = CE[i] + PE[i]; }
        lineMarginals(W, p.rows[y], inF, inE, outF, outE, F, B, prefF, prefE);
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          RF[i] = (1 - alpha) * RF[i] + alpha * outF[x];
          RE[i] = (1 - alpha) * RE[i] + alpha * outE[x];
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) { const i = y * W + x; inF[y] = RF[i] + PF[i]; inE[y] = RE[i] + PE[i]; }
        lineMarginals(H, p.cols[x], inF, inE, outF, outE, F, B, prefF, prefE);
        for (let y = 0; y < H; y++) {
          const i = y * W + x;
          CF[i] = (1 - alpha) * CF[i] + alpha * outF[y];
          CE[i] = (1 - alpha) * CE[i] + alpha * outE[y];
        }
      }
    }
    return true;
  };
  while (rounds < maxRounds) {
    rounds++;
    if (!runBP(ipr)) break;
    let fixedCount = 0;
    for (let i = 0; i < N; i++) {
      if (fixed[i]) fixedCount++;
      belief[i] = (RE[i] + CE[i] + PE[i]) - (RF[i] + CF[i] + PF[i]);
      grid[i] = belief[i] > 0 ? FILLED : EMPTY;
    }
    const bad = violations(p, grid);
    if (bad < bestBad) { bestBad = bad; bestGrid.set(grid); bestBelief.set(belief); }
    if (bad === 0) return { sol: grid, bestGrid, bestBelief, bestBad, iters: work.bpIters };
    if (bestBad <= earlyBad) return { sol: null, bestGrid, bestBelief, bestBad, iters: work.bpIters, early: true };
    if (fixedCount === N) return { sol: null, bestGrid, bestBelief, bestBad, iters: work.bpIters };
    const K = Math.max(1, Math.floor(N * batchFrac));
    const cands = [];
    for (let i = 0; i < N; i++) if (!fixed[i]) cands.push(i);
    cands.sort((a, b) => Math.abs(belief[b]) - Math.abs(belief[a]));
    for (const i of cands.slice(0, K)) {
      const v = belief[i] > 0 ? FILLED : EMPTY;
      fixed[i] = v;
      if (v === FILLED) { PF[i] = 0; PE[i] = BIG; }
      else { PF[i] = BIG; PE[i] = 0; }
    }
  }
  return { sol: null, bestGrid, bestBelief, bestBad, iters: work.bpIters };
}

// Residual exact search: unfix the cells of the violated lines plus the `extra`
// least-confident cells of a close decode, then run the exact DFS on them.
function residualSearch(p, bestGrid, bestBelief, extra, budget) {
  const W = p.width, H = p.height, N = W * H;
  const badRows = [], badCols = [];
  for (let y = 0; y < H; y++) if (!sameClue(lineClue(bestGrid.subarray(y * W, (y + 1) * W)), p.rows[y])) badRows.push(y);
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = bestGrid[y * W + x];
    if (!sameClue(lineClue(col), p.cols[x])) badCols.push(x);
  }
  const unfix = new Uint8Array(N);
  for (const y of badRows) for (let x = 0; x < W; x++) unfix[y * W + x] = 1;
  for (const x of badCols) for (let y = 0; y < H; y++) unfix[y * W + x] = 1;
  if (extra > 0) {
    const order = [...Array(N).keys()].sort((a, b) => Math.abs(bestBelief[a]) - Math.abs(bestBelief[b]));
    let n = 0;
    for (const i of order) { if (n >= extra) break; if (!unfix[i]) { unfix[i] = 1; n++; } }
  }
  const grid = new Int8Array(N);
  for (let i = 0; i < N; i++) grid[i] = unfix[i] ? UNKNOWN : bestGrid[i];
  const s = new ExactSolver(p, budget);
  const sol = s.search(grid);
  return { sol, work: s.work, complete: !s.out };
}

// ------------------------------------------------------------- per-puzzle
// Work budgets (deterministic, counted in line solves and BP iterations).
const EXACT_BUDGET = 150000;      // line solves for probing + DFS, per small puzzle
const RESIDUAL_BUDGET = 50000;    // line solves per residual attempt
const LARGE_CELLS = 2500;         // above this, exact search is hopeless: BP only
const BP_SEEDS = [1, 2, 3, 4];
const BP_OPTS = { ipr: 30, batchFrac: 0.01, field: 0.5, maxRounds: 60, earlyBad: 8, maxIters: 600 };
const RESIDUAL_EXTRAS = [0, 100, 300, 800, 2000];

function solvePuzzle(p, work) {
  const N = p.width * p.height;
  // 1. Exact: propagation, then (small puzzles only) probing + DFS.
  if (N <= LARGE_CELLS) {
    const s = new ExactSolver(p, EXACT_BUDGET);
    const grid = new Int8Array(N);
    const st = s.probe(grid);
    if (st === 'solved') return grid;
    if (st === 'stuck' && !s.out) {
      const sol = s.search(grid);
      if (sol) return sol;
    }
    work.exact += s.work;
  } else {
    const s = new ExactSolver(p, 10000);
    const grid = new Int8Array(N);
    if (s.propagate(grid, null, null) === 'solved') return grid;
    work.exact += s.work;
  }
  // 2. BP decimation, several seeds; after each, residual exact search.
  for (const seed of BP_SEEDS) {
    if (work.bpIters >= work.bpCap) break;
    const r = bpDecimate(p, seed, work, BP_OPTS);
    if (r.sol) return r.sol;
    if (r.bestBad > 40) continue; // decode too far off: next seed
    for (const extra of RESIDUAL_EXTRAS) {
      if (work.exact >= work.exactCap) break;
      const res = residualSearch(p, r.bestGrid, r.bestBelief, extra, RESIDUAL_BUDGET);
      work.exact += res.work;
      if (res.sol) return res.sol;
      if (!res.complete) break; // budget out: larger residual will not help
    }
  }
  // 3. Best effort: the closest decode seen (valid format, likely 0 points),
  //    else an all-empty grid.
  return null;
}

// ------------------------------------------------------------------- main
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const work = { bpIters: 0, bpCap: 2500, exact: 0, exactCap: 600000 };
const ids = readdirSync(I).sort();
const puzzles = [];
for (const id of ids) {
  puzzles.push({ id, p: readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) });
}
// Pass 1: exact phase for every puzzle is inside solvePuzzle; run puzzles in
// order, smallest first so the cheap wins land before the heavy BP work.
puzzles.sort((a, b) => (a.p.width * a.p.height) - (b.p.width * b.p.height));
const answers = new Map();
for (const { id, p } of puzzles) {
  const sol = solvePuzzle(p, work);
  answers.set(id, sol ?? new Int8Array(p.width * p.height).fill(EMPTY));
}
for (const { id, p } of puzzles) {
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, answers.get(id)));
}
