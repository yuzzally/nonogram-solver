// Nonogram solver: exact line DP + propagation to a fixed point, guided by loopy belief
// propagation (BP). Each row/column is a factor; its message to a cell is the exact
// marginal from a weighted forward-backward DP over the line's placements, with the
// cell's own incoming message divided out (cavity). BP beliefs order the depth-first
// search: branch on the most certain unknown cell, most likely value first.
// Deterministic: budgets are counted in work units, never the clock.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const U = 0, F = 1, E = 2; // unknown, filled, empty
const BIG = 1e9; // placement-count cap
const SOLVED = 0, STUCK = 1, CONTRA = 2, OUTB = 3;
const TOTAL = 2200000; // work units for the whole set; the driver hands each puzzle a share
const PERPUZ = 700000; // no single puzzle may burn more than this many work units
const EPS = 1e-4; // message clamp

let work = 0; // work spent so far
let limit = TOTAL; // work ceiling for the puzzle currently being solved

// Scratch buffers, grown on demand. FW/BW hold the placement-count DP tables of the last
// line solved: FW[j*(L+1)+i] counts ways to place blocks 0..j-1 in cells [0,i), and
// BW[j*(L+2)+i] counts ways to place blocks j..k-1 in cells [i,L). LN/LO hold the line
// being solved and its forced cells; RD/CD the dirty rows/columns.
let FW = new Int32Array(1 << 17);
let BW = new Int32Array(1 << 17);
let PE = new Int32Array(1024);
let PF = new Int32Array(1024);
let MK = new Int32Array(1024);
let LN = new Int8Array(1024);
let LO = new Int8Array(1024);
let RD = new Uint8Array(1024);
let CD = new Uint8Array(1024);
// Weighted-DP scratch (BP): FWd/BWd the weighted forward/backward tables, PL the prefix
// sums of log filled-weights, WP the per-cell filled probability, WE = 1 - WP, MG the
// marginals of the current line, MD the difference array for the fill marginals.
let FWd = new Float64Array(1 << 17);
let BWd = new Float64Array(1 << 17);
let PL = new Float64Array(1024);
let WP = new Float64Array(1024);
let WE = new Float64Array(1024);
let MG = new Float64Array(1024);
let MD = new Float64Array(1024);
// BP messages, allocated per puzzle: RM row message, CM column message, BL belief.
let RM = new Float64Array(0);
let CM = new Float64Array(0);
let BL = new Float64Array(0);
let ORDER: Int32Array = new Int32Array(0); // cells by certainty, most certain first
let OVAL: Int8Array = new Int8Array(0); // their most likely values
let bpUnk = 0; // unknown cells when BP last ran

function prep(L: number, k: number): void {
  if (LN.length < L) {
    const n = 1 << Math.ceil(Math.log2(L + 1));
    const oN = LN, oO = LO, oE = PE, oF = PF, oM = MK;
    LN = new Int8Array(n); LO = new Int8Array(n);
    PE = new Int32Array(n); PF = new Int32Array(n); MK = new Int32Array(n);
    LN.set(oN); LO.set(oO); PE.set(oE); PF.set(oF); MK.set(oM);
    const oP = PL, oW = WP, oWe = WE, oG = MG, oD = MD;
    PL = new Float64Array(n); WP = new Float64Array(n); WE = new Float64Array(n);
    MG = new Float64Array(n); MD = new Float64Array(n);
    PL.set(oP); WP.set(oW); WE.set(oWe); MG.set(oG); MD.set(oD);
  }
  const need = (k + 1) * (L + 2);
  if (FW.length < need) {
    const n = 1 << Math.ceil(Math.log2(need));
    FW = new Int32Array(n); BW = new Int32Array(n);
    FWd = new Float64Array(n); BWd = new Float64Array(n);
  }
  const m = Math.max(L, k);
  if (RD.length < m) {
    const n = 1 << Math.ceil(Math.log2(m + 1));
    const oR = RD, oC = CD;
    RD = new Uint8Array(n); CD = new Uint8Array(n);
    RD.set(oR); CD.set(oC);
  }
}

// Placement-count DP for the line in LN[0..L). Returns the number of placements consistent
// with the known cells (capped at BIG), or 0 when none fits. Leaves FW/BW/PE/PF filled.
function dp(L: number, clue: number[]): number {
  const k = clue.length, W = L + 1, W2 = L + 2;
  prep(L, k);
  PE[0] = 0; PF[0] = 0;
  for (let i = 0; i < L; i++) {
    PE[i + 1] = PE[i] + (LN[i] === E ? 1 : 0);
    PF[i + 1] = PF[i] + (LN[i] === F ? 1 : 0);
  }
  for (let i = 0; i <= L; i++) FW[i] = PF[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], b = j * W, pb = (j - 1) * W;
    FW[b] = 0; // no block fits in zero cells
    for (let i = 1; i <= L; i++) {
      let v = LN[i - 1] !== F ? FW[b + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && PE[i] - PE[s] === 0) {
        if (j === 1) v += FW[s];
        else if (s >= 1 && LN[s - 1] !== F) v += FW[pb + s - 1];
      }
      FW[b + i] = v >= BIG ? BIG : v;
    }
  }
  const total = FW[k * W + L];
  if (!total) return 0;
  for (let i = 0; i <= L; i++) BW[k * W2 + i] = PF[L] - PF[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], b = j * W2, nb = (j + 1) * W2;
    BW[b + L] = 0; // no block fits past the last cell
    for (let i = L - 1; i >= 0; i--) {
      let v = LN[i] !== F ? BW[b + i + 1] : 0;
      const e = i + len;
      if (e <= L && PE[e] - PE[i] === 0) {
        if (j === k - 1) v += BW[k * W2 + e];
        else if (e < L && LN[e] !== F) v += BW[nb + e + 1];
      }
      BW[b + i] = v >= BIG ? BIG : v;
    }
  }
  return total;
}

// The cells every placement agrees on, written into LO[0..L). False on contradiction.
function forced(L: number, clue: number[]): boolean {
  if (!dp(L, clue)) return false;
  const k = clue.length, W = L + 1, W2 = L + 2;
  for (let i = 0; i <= L; i++) MK[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      if (PE[e] - PE[s] > 0) continue;
      const pre = j === 0 ? FW[s] : (s >= 1 && LN[s - 1] !== F ? FW[j * W + s - 1] : 0);
      if (!pre) continue;
      const suf = j === k - 1 ? BW[k * W2 + e] : (e < L && LN[e] !== F ? BW[(j + 1) * W2 + e + 1] : 0);
      if (!suf) continue;
      MK[s]++; MK[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += MK[c];
    if (LN[c] !== U) { LO[c] = LN[c]; continue; }
    const cf = run > 0;
    let ce = false;
    for (let j = 0; j <= k; j++) {
      if (FW[j * W + c] > 0 && BW[j * W2 + c + 1] > 0) { ce = true; break; }
    }
    if (!cf && !ce) return false;
    LO[c] = cf && ce ? U : cf ? F : E;
  }
  return true;
}

// Line solving to a fixed point, dirty-line queue. Grid is changed in place. RD/CD are
// the dirty flags, set by the caller (all lines, or only the ones a change touched).
// Verify a fully assigned line (LN holds its cells) matches its clue exactly.
function lineOK(L: number, clue: number[]): boolean {
  let bi = 0, run = 0;
  for (let i = 0; i < L; i++) {
    if (LN[i] === F) run++;
    else if (run) { if (bi >= clue.length || clue[bi] !== run) return false; bi++; run = 0; }
  }
  if (run) { if (bi >= clue.length || clue[bi] !== run) return false; bi++; }
  return bi === clue.length;
}

function propagate(g: Int8Array, W: number, H: number, rows: number[][], cols: number[][]): number {
  for (;;) {
    let moved = false;
    for (let y = 0; y < H; y++) {
      if (!RD[y]) continue;
      RD[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { LN[x] = g[y * W + x]; if (LN[x] === U) unk++; }
      if (!unk) { if (!lineOK(W, rows[y])) return CONTRA; continue; }
      if (++work > limit) return OUTB;
      if (!forced(W, rows[y])) return CONTRA;
      for (let x = 0; x < W; x++) {
        if (LO[x] !== LN[x]) { g[y * W + x] = LO[x]; CD[x] = 1; moved = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!CD[x]) continue;
      CD[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { LN[y] = g[y * W + x]; if (LN[y] === U) unk++; }
      if (!unk) { if (!lineOK(H, cols[x])) return CONTRA; continue; }
      if (++work > limit) return OUTB;
      if (!forced(H, cols[x])) return CONTRA;
      for (let y = 0; y < H; y++) {
        if (LO[y] !== LN[y]) { g[y * W + x] = LO[y]; RD[y] = 1; moved = true; }
      }
    }
    if (!moved) break;
  }
  for (let i = 0; i < W * H; i++) if (g[i] === U) return STUCK;
  return SOLVED;
}

function seedAll(W: number, H: number): void {
  for (let y = 0; y < H; y++) RD[y] = 1;
  for (let x = 0; x < W; x++) CD[x] = 1;
}

function seedCell(y: number, x: number, W: number, H: number): void {
  for (let i = 0; i < H; i++) RD[i] = 0;
  for (let i = 0; i < W; i++) CD[i] = 0;
  RD[y] = 1; CD[x] = 1;
}

// Weighted forward-backward DP for the line in LN[0..L) with per-cell filled probabilities
// WP[0..L). Returns the total placement weight, or 0 when no placement fits. Fills
// FWd/BWd/PE/PF/PL/WE. A placement's weight is the product of WP over its filled cells
// and of (1 - WP) over its empty cells; known cells have WP 1 (filled) or 0 (empty).
function wdp(L: number, clue: number[]): number {
  const k = clue.length, W = L + 1, W2 = L + 2;
  prep(L, k);
  PE[0] = 0; PF[0] = 0; PL[0] = 0;
  for (let i = 0; i < L; i++) {
    PE[i + 1] = PE[i] + (LN[i] === E ? 1 : 0);
    PF[i + 1] = PF[i] + (LN[i] === F ? 1 : 0);
    const w = WP[i];
    PL[i + 1] = PL[i] + (w > 0 ? Math.log(w) : 0);
    WE[i] = 1 - w;
  }
  FWd[0] = 1;
  for (let i = 1; i <= L; i++) FWd[i] = FWd[i - 1] * WE[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], b = j * W, pb = (j - 1) * W;
    FWd[b] = 0;
    for (let i = 1; i <= L; i++) {
      let v = FWd[b + i - 1] * WE[i - 1];
      const s = i - len;
      if (s >= 0 && PE[i] - PE[s] === 0) {
        const bw = Math.exp(PL[i] - PL[s]);
        if (j === 1) v += FWd[s] * bw;
        else if (s >= 1 && LN[s - 1] !== F) v += FWd[pb + s - 1] * WE[s - 1] * bw;
      }
      FWd[b + i] = v;
    }
  }
  const Z = FWd[k * W + L];
  if (!(Z > 0)) return 0;
  BWd[k * W2 + L] = 1;
  for (let i = L - 1; i >= 0; i--) BWd[k * W2 + i] = BWd[k * W2 + i + 1] * WE[i];
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], b = j * W2, nb = (j + 1) * W2;
    BWd[b + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let v = BWd[b + i + 1] * WE[i];
      const e = i + len;
      if (e <= L && PE[e] - PE[i] === 0) {
        const bw = Math.exp(PL[e] - PL[i]);
        if (j === k - 1) v += BWd[k * W2 + e] * bw;
        else if (e < L && LN[e] !== F) v += BWd[nb + e + 1] * WE[e] * bw;
      }
      BWd[b + i] = v;
    }
  }
  return Z;
}

// The marginal P(cell filled) of every cell of the line in LN[0..L), into MG[0..L).
// False when no placement fits. Assumes WP holds the incoming filled probabilities.
function wMarg(L: number, clue: number[]): boolean {
  const Z = wdp(L, clue);
  if (!(Z > 0)) return false;
  const k = clue.length, W = L + 1, W2 = L + 2;
  for (let i = 0; i <= L; i++) MD[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      if (PE[e] - PE[s] > 0) continue;
      const pre = j === 0 ? FWd[s] : (s >= 1 && LN[s - 1] !== F ? FWd[j * W + s - 1] * WE[s - 1] : 0);
      if (!pre) continue;
      const suf = j === k - 1 ? BWd[k * W2 + e] : (e < L && LN[e] !== F ? BWd[(j + 1) * W2 + e + 1] * WE[e] : 0);
      if (!suf) continue;
      const c = pre * Math.exp(PL[e] - PL[s]) * suf;
      MD[s] += c; MD[e] -= c;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += MD[c];
    MG[c] = run / Z;
  }
  return true;
}

const clampP = (p: number): number => (p < EPS ? EPS : p > 1 - EPS ? 1 - EPS : p);
const lodds = (p: number): number => Math.log(p / (1 - p));
const fromLodds = (lo: number): number => {
  const c = lo > 9 ? 9 : lo < -9 ? -9 : lo;
  return 1 / (1 + Math.exp(-c));
};

// One BP sweep: update row messages from column messages, then column messages from row
// messages (damped in log-odds). Returns false on contradiction.
function bpSweep(g: Int8Array, W: number, H: number, rows: number[][], cols: number[][]): boolean {
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) { LN[x] = g[y * W + x]; WP[x] = CM[y * W + x]; }
    if (!wMarg(W, rows[y])) return false;
    work += 4;
    if (work > limit) return false;
    for (let x = 0; x < W; x++) {
      const cell = y * W + x;
      if (g[cell] !== U) continue;
      const m = clampP(MG[x]);
      const lo = lodds(m) - lodds(CM[cell]);
      RM[cell] = fromLodds(lo);
    }
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) { LN[y] = g[y * W + x]; WP[y] = RM[y * W + x]; }
    if (!wMarg(H, cols[x])) return false;
    work += 4;
    if (work > limit) return false;
    for (let y = 0; y < H; y++) {
      const cell = y * W + x;
      if (g[cell] !== U) continue;
      const m = clampP(MG[y]);
      const lo = lodds(m) - lodds(RM[cell]);
      CM[cell] = fromLodds(lo);
    }
  }
  return true;
}

// Run BP on the current grid; fills BL with cell beliefs and ORDER/OVAL with the cells
// sorted by certainty. Returns false on contradiction or budget exhaustion.
function runBP(g: Int8Array, W: number, H: number, rows: number[][], cols: number[][]): boolean {
  const N = W * H;
  for (let i = 0; i < N; i++) {
    if (g[i] === F) { RM[i] = 1; CM[i] = 1; }
    else if (g[i] === E) { RM[i] = 0; CM[i] = 0; }
    else if (!(RM[i] > 0 && RM[i] < 1)) { RM[i] = 0.5; CM[i] = 0.5; }
  }
  for (let t = 0; t < 40; t++) {
    if (!bpSweep(g, W, H, rows, cols)) return false;
    // convergence: max belief move under 0.002
    let ch = 0;
    for (let i = 0; i < N; i++) {
      if (g[i] !== U) continue;
      const r = RM[i], c = CM[i];
      const b = (r * c) / (r * c + (1 - r) * (1 - c));
      if (Math.abs(b - BL[i]) > ch) ch = Math.abs(b - BL[i]);
      BL[i] = b;
    }
    if (ch < 0.002) break;
  }
  let n = 0;
  for (let i = 0; i < N; i++) if (g[i] === U) n++;
  bpUnk = n;
  // sort unknown cells by certainty, most certain first (insertion into ORDER)
  const idx: number[] = [];
  for (let i = 0; i < N; i++) if (g[i] === U) idx.push(i);
  idx.sort((a, b) => Math.abs(BL[b] - 0.5) - Math.abs(BL[a] - 0.5));
  ORDER = new Int32Array(idx);
  OVAL = new Int8Array(idx.length);
  for (let k = 0; k < idx.length; k++) OVAL[k] = BL[idx[k]] > 0.5 ? F : E;
  return true;
}

// Adaptive decimation (BP-guided): propagate, run BP, fix the K most certain unknown
// cells, repeat. K shrinks on contradiction (200, 100, 50, 20, 5, 1); if even one cell
// contradicts, flip it (sound: the other value must hold). Returns the solved grid, or
// null when it stalls or contradicts (caller falls back to DFS). Operates on g in place.
function decimate(g: Int8Array, W: number, H: number, rows: number[][], cols: number[][]): Int8Array | null {
  let rounds = 0;
  for (;;) {
    seedAll(W, H);
    const st = propagate(g, W, H, rows, cols);
    if (st === SOLVED) return g;
    if (st !== STUCK) return null;
    if (!runBP(g, W, H, rows, cols)) return null;
    if (++rounds > 80) return null;
    const snap = g.slice();
    let accepted = false;
    for (const K of [200, 100, 50, 20, 5, 1]) {
      g.set(snap);
      let fixed = 0;
      for (let k = 0; k < ORDER.length && fixed < K; k++) {
        const cell = ORDER[k]!;
        if (g[cell] !== U) continue;
        g[cell] = OVAL[k]!;
        fixed++;
      }
      if (fixed === 0) break;
      seedAll(W, H);
      const s = propagate(g, W, H, rows, cols);
      if (s === OUTB) return null;
      if (s === SOLVED) return g;
      if (s === STUCK) { accepted = true; break; }
    }
    if (!accepted) {
      g.set(snap);
      const cell = ORDER[0];
      if (cell === undefined || g[cell] !== U) return null;
      g[cell] = OVAL[0] === F ? E : F;
      seedAll(W, H);
      const s = propagate(g, W, H, rows, cols);
      if (s === SOLVED) return g;
      if (s !== STUCK) return null;
    }
  }
}

// Reset BP messages/beliefs to a given initial value (the BP fixed point depends on the
// start; different inits explore different trees, and a hard puzzle may need a non-0.5 one).
function setInit(init: number, W: number, H: number): void {
  for (let i = 0; i < W * H; i++) { RM[i] = init; CM[i] = init; BL[i] = init; }
}

// Solve one puzzle: decimation first (fast path), then BP-guided DFS across a portfolio
// of BP inits until one solves it or the budget runs out.
function solvePuzzle(W: number, H: number, rows: number[][], cols: number[][]): Int8Array | null {
  const d = decimate(new Int8Array(W * H), W, H, rows, cols);
  if (d) return d;
  for (const init of [0.8, 0.2, 0.5, 0.65, 0.35]) {
    if (work > limit) return null;
    setInit(init, W, H);
    ORDER = new Int32Array(0);
    OVAL = new Int8Array(0);
    bpUnk = 0;
    const r = dfs(new Int8Array(W * H), W, H, rows, cols, false);
    if (r) return r;
  }
  return null;
}

// Depth-first search, BP-guided. The grid is propagated to a fixed point first (unless
// `settled`, when the caller already did). Returns a solved grid, or null when the budget
// runs out or the grid has no solution.
function dfs(g: Int8Array, W: number, H: number, rows: number[][], cols: number[][], settled: boolean): Int8Array | null {
  if (!settled) {
    seedAll(W, H);
    const st = propagate(g, W, H, rows, cols);
    if (st === SOLVED) return g;
    if (st !== STUCK) return null;
  }
  // Branch cell: first still-unknown cell of the BP order; refresh BP when the order is
  // spent or the grid has shrunk a lot since it was computed.
  let unk = 0;
  for (let i = 0; i < W * H; i++) if (g[i] === U) unk++;
  let cell = -1, val = F;
  for (let k = 0; k < ORDER.length; k++) {
    const c = ORDER[k]!;
    if (g[c] === U) { cell = c; val = OVAL[k]!; break; }
  }
  if (cell < 0 || unk * 2 < bpUnk) {
    if (!runBP(g, W, H, rows, cols)) return null;
    for (let k = 0; k < ORDER.length; k++) {
      const c = ORDER[k]!;
      if (g[c] === U) { cell = c; val = OVAL[k]!; break; }
    }
    if (cell < 0) return null;
  }
  const y = (cell / W) | 0, x = cell % W;
  for (const v of [val, val === F ? E : F]) {
    const h = g.slice();
    h[cell] = v;
    seedCell(y, x, W, H);
    // propagate the child from its single changed cell, then recurse (already settled)
    const s = propagate(h, W, H, rows, cols);
    if (s === SOLVED) return h;
    if (s === CONTRA || s === OUTB) continue;
    const r = dfs(h, W, H, rows, cols, true);
    if (r) return r;
    if (work > limit) return null;
  }
  return null;
}

const ids = readdirSync(IN).sort();
const n = ids.length;
for (let t = 0; t < n; t++) {
  const id = ids[t]!;
  const text = readFileSync(join(IN, id, 'puzzle.txt'), 'utf8').trim().split('\n');
  const [W, H] = text[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  const rows = text.slice(1, 1 + H!).map(clue);
  const cols = text.slice(1 + H!, 1 + H! + W!).map(clue);
  // This puzzle may spend the remaining budget except a 3% reserve per puzzle still to come,
  // and never more than PERPUZ work units, so one hard puzzle cannot starve the rest.
  const reserve = Math.floor(TOTAL * 0.03) * (n - t - 1);
  limit = Math.min(Math.max(work + 1000, TOTAL - reserve), work + PERPUZ);
  RM = new Float64Array(W! * H!);
  CM = new Float64Array(W! * H!);
  BL = new Float64Array(W! * H!);
  ORDER = new Int32Array(0);
  OVAL = new Int8Array(0);
  bpUnk = 0;
  const g = solvePuzzle(W!, H!, rows, cols);
  const lines: string[] = [];
  for (let y = 0; y < H!; y++) {
    let s = '';
    for (let x = 0; x < W!; x++) s += g && g[y * W! + x] === F ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), lines.join('\n') + '\n');
}
