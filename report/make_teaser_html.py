"""
Opening animation for the blog post, as a self-contained web page: self-speculative decoding with
the latent dynamics model as drafter, on the pretrained model (W0) and after post hoc NextLat, side
by side. SVG drawn by plain JavaScript, crisp at any size, following the page's light/dark theme.
Click to pause or play; it starts paused on the final frame for readers who prefer reduced motion.
#t=<ms> in the URL renders one moment, paused (for checking).

An illustration: the 2D latent space is a cartoon and the sentence is an example. What is measured:
the drafts accepted in each verification pass follow our averages (stage1-speculative.json, checked
below), the next-state errors are the runs' validation values, and the end card gives the measured
tokens per verification pass. Both models produce the same sentence, as greedy speculative
decoding must.

    uv run python report/make_teaser_html.py <out.html>
"""

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "artifacts" / "analysis" / "stage1-speculative.json").read_text())["results"]

PROMPT = "In biology class we learned that"
WORDS = ("Plants use sunlight to turn water and air into sugar, and they give off the oxygen "
         "that people and animals need to breathe every day.").split()
WRONG = ["the", "light", "food", "it", "more", "energy", "is", "of", "air", "for", "a", "them", "rain", "be"]
GAMMA = 6
# drafts accepted per verification pass, after position 1 (the model's own token); the
# sequences match the measured means (frozen 1.16, NextLat 2.16)
ROUNDS = {"frozen": [1, 2, 0, 1, 2, 1], "nextlat": [3, 2, 1, 3, 2, 2]}
for arm in ROUNDS:
    measured = SPEC[arm]["avg_accepted_tokens_per_step"]
    assert abs(statistics.mean(ROUNDS[arm]) - measured) < 0.02, (arm, statistics.mean(ROUNDS[arm]), measured)
FPSI_ERROR = {"frozen": 0.553, "nextlat": 0.296}  # validation smooth-L1 error at the end of training (Table 1)

CONFIG = {
    "words": WORDS, "prompt": PROMPT, "wrong": WRONG, "rounds": ROUNDS, "gamma": GAMMA,
    "fpsi": FPSI_ERROR,
    "tpp": {arm: SPEC[arm]["tokens_per_verification"] for arm in ROUNDS},
    "mean": {arm: SPEC[arm]["avg_accepted_tokens_per_step"] for arm in ROUNDS},
}

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Self-speculative decoding with the latent dynamics model as drafter, before and after post hoc NextLat</title>
<style>
  html, body { margin: 0; padding: 0; overflow: hidden; height: 100%; background: transparent; }
  svg { width: 100%; height: 100%; display: block; user-select: none; -webkit-user-select: none;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
        font-variant-numeric: tabular-nums; }
  .control { cursor: pointer; outline: none; }
  .control:focus-visible .focus-ring { opacity: 1; }
</style></head>
<body>
<svg id="scene" viewBox="0 0 1000 456" preserveAspectRatio="xMidYMid meet" role="img"
     aria-label="Animation: self-speculative decoding on the pretrained model and after post hoc NextLat. The drafter, a latent dynamics model, rolls the hidden state forward and proposes words, one pass of the model accepts or rejects them, and after NextLat more drafts are accepted per pass, so the same sentence is finished in fewer passes.">
  <defs>
    <linearGradient id="fade-x" x1="0" x2="1" y1="0" y2="0">
      <stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset="0.12" stop-color="#fff" stop-opacity="1"/>
      <stop offset="0.88" stop-color="#fff" stop-opacity="1"/><stop offset="1" stop-color="#fff" stop-opacity="0"/>
    </linearGradient>
    <linearGradient id="fade-y" x1="0" x2="0" y1="0" y2="1">
      <stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset="0.16" stop-color="#fff" stop-opacity="1"/>
      <stop offset="0.84" stop-color="#fff" stop-opacity="1"/><stop offset="1" stop-color="#fff" stop-opacity="0"/>
    </linearGradient>
    <linearGradient id="fade-left" x1="0" x2="1" y1="0" y2="0">
      <stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset="0.1" stop-color="#fff" stop-opacity="1"/>
      <stop offset="1" stop-color="#fff" stop-opacity="1"/>
    </linearGradient>
  </defs>
  <g id="static"></g>
  <g id="dyn"></g>
  <g id="controls"></g>
  <text id="probe" x="-9999" y="-9999" visibility="hidden"></text>
</svg>
<script>
"use strict";
const C = /*CONFIG*/;
const THEMES = {
  light: {ink: "#191919", ink2: "#6b6b6b", faint: "#d9d9d9", mesh: "#191919", meshAlpha: 0.13, gray: "#9a9a9a",
          frozen: "#00b894", nextlat: "#f47230", tint: 0.16, tintStrong: 0.3},
  dark:  {ink: "#efefef", ink2: "#9c9c9c", faint: "#3d3d3d", mesh: "#efefef", meshAlpha: 0.14, gray: "#7a7a7a",
          frozen: "#00a888", nextlat: "#e76624", tint: 0.24, tintStrong: 0.4},
};
let T = THEMES.light;
const GAMMA = C.gamma, N_PROMPT = 3, TOTAL = N_PROMPT + C.words.length, N_STATES = TOTAL + GAMMA;
const A_RUGGED = 0.07, A_SMOOTH = 0.01, TOL = 0.04;
const FIELD = {w: 455, h: 230, top: 32, x: {frozen: 24, nextlat: 521}};
const Y_HALF = 0.5 * FIELD.h / FIELD.w;  // equal x and y scales
const LANE = {base: 297, status: 322, stat: 354, size: 15};
const TRACK = {x0: 64, x1: 976, y: 396};
const ARMS = ["frozen", "nextlat"];
const BASE = Array.from({length: N_STATES}, (_, i) => {
  const t = i / TOTAL;
  return [0.06 + 0.9 * t, 0.5 + 0.13 * Math.sin(2 * Math.PI * 1.1 * t + 0.35)];
});

// ----------------------------------------------------------------------------- model of the story
function warp(p, a) {
  const [x, y] = p;
  return [x + 0.3 * a * Math.sin(6 * y + 2 * Math.sin(5 * x)),
          y + a * (Math.sin(12 * x + 1.2) * Math.cos(4 * y) + 0.5 * Math.sin(27 * x + 0.6))];
}
const clamp01 = v => Math.min(1, Math.max(0, v));
const ease = s => 0.5 - 0.5 * Math.cos(Math.PI * clamp01(s));
const easeOut = s => 1 - Math.pow(1 - clamp01(s), 3);
const px = (arm, p) => [FIELD.x[arm] + p[0] * FIELD.w, FIELD.top + (0.5 + Y_HALF - p[1]) / (2 * Y_HALF) * FIELD.h];
const esc = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const f1 = v => (Math.round(v * 10) / 10).toString();

function roundPlan(arm, r) {
  const ks = C.rounds[arm];
  let before = 0;
  for (let i = 0; i < r; i++) before += ks[i] + 2;
  const k = ks[r], slots = [];
  for (let s = 0; s < GAMMA; s++) {
    if (s === 0) slots.push(["own", C.words[before]]);
    else if (s <= k) slots.push(["good", C.words[before + s]]);
    else if (s === k + 1) {  // the rejected draft: never the true word, nor a word already shown this pass
      let j = (3 * r + s + (arm === "nextlat" ? 1 : 0)) % C.wrong.length;
      while (C.wrong[j] === C.words[before + s] || slots.some(x => x[1] === C.wrong[j])) j = (j + 1) % C.wrong.length;
      slots.push(["bad", C.wrong[j]]);
    } else {  // a discarded draft: any word not already shown this pass
      let j = (5 * r + 2 * s + 1) % C.wrong.length;
      while (slots.some(x => x[1] === C.wrong[j])) j = (j + 1) % C.wrong.length;
      slots.push(["discard", C.wrong[j]]);
    }
  }
  return {before, k, slots, bonus: C.words[before + k + 1]};
}

function predicted(states, i0, k, r) {
  // the dynamics model's rollout: close to the true states for the accepted drafts, then off
  const out = [];
  for (let s = 1; s < GAMMA; s++) {
    const i = i0 + s, a = states[Math.min(i + 1, N_STATES - 1)], b = states[Math.max(i - 1, 0)];
    const n = Math.hypot(a[0] - b[0], a[1] - b[1]) + 1e-9;
    let nx = -(a[1] - b[1]) / n, ny = (a[0] - b[0]) / n;
    let sg = -Math.sign(ny * (states[i][1] - 0.5)); if (sg === 0) sg = 1;  // drift toward the middle
    nx *= sg; ny *= sg;
    const m = s <= k ? TOL * (0.2 + 0.08 * s) * ((r + s) % 2 ? 1 : -1) : TOL * Math.min(1.9 + 0.6 * (s - k - 1), 3.2);
    out.push([states[i][0] + m * nx, states[i][1] + m * ny]);
  }
  return out;
}

// timeline (ms)
const SEG = [];
const seg = (kind, d, extra = {}) => SEG.push(Object.assign({kind, d}, extra));
seg("intro", 1400); seg("morph", 1800); seg("ready", 700);
for (let r = 0; r < C.rounds.frozen.length; r++) { seg("draft", r === 0 ? 1100 : 760, {r}); seg("verify", r === 0 ? 1000 : 680, {r}); seg("commit", 560, {r}); }
seg("end", 4600);
let acc = 0; for (const s of SEG) { s.t0 = acc; acc += s.d; }
const LOOP = acc;
const TICKS = [{t: 0, label: "start"}, {t: SEG[1].t0, label: "NextLat"}]
  .concat(SEG.filter(s => s.kind === "draft").map(s => ({t: s.t0, label: String(s.r + 1)})))
  .concat([{t: SEG[SEG.length - 1].t0, label: "result"}]);
function stateAt(t) {
  t = Math.min(Math.max(t, 0), LOOP - 1);
  const s = SEG.find(x => t < x.t0 + x.d) || SEG[SEG.length - 1];
  return Object.assign({p: clamp01((t - s.t0) / s.d), t}, s);
}
const inRound = f => f.kind === "draft" || f.kind === "verify" || f.kind === "commit";
function committed(arm, f) {
  if (f.kind === "intro" || f.kind === "morph" || f.kind === "ready") return 0;
  if (f.kind === "end") return C.rounds[arm].reduce((a, k) => a + k + 2, 0);
  const {before, k} = roundPlan(arm, f.r);
  return before + (f.kind === "commit" && f.p > 0.7 ? k + 2 : 0);
}
function amplitude(arm, f) {
  if (arm === "frozen" || f.kind === "intro") return A_RUGGED;
  if (f.kind === "morph") return A_RUGGED + (A_SMOOTH - A_RUGGED) * ease(f.p);
  return A_SMOOTH;
}

// ----------------------------------------------------------------------------- drawing helpers
const el = (tag, attrs, inner = "") =>
  `<${tag} ${Object.entries(attrs).filter(([, v]) => v !== undefined && v !== null).map(([k, v]) => `${k}="${v}"`).join(" ")}>${inner}</${tag}>`;
const txt = (x, y, s, size, fill, extra = {}) => el("text", Object.assign({x: f1(x), y: f1(y), "font-size": size, fill, style: "white-space: pre"}, extra), esc(s));
function smooth(P) {  // Catmull-Rom through the points, as cubic Beziers
  if (P.length < 2) return "";
  let d = `M${f1(P[0][0])},${f1(P[0][1])}`;
  for (let i = 0; i < P.length - 1; i++) {
    const p0 = P[Math.max(i - 1, 0)], p1 = P[i], p2 = P[i + 1], p3 = P[Math.min(i + 2, P.length - 1)];
    d += `C${f1(p1[0] + (p2[0] - p0[0]) / 6)},${f1(p1[1] + (p2[1] - p0[1]) / 6)} ${f1(p2[0] - (p3[0] - p1[0]) / 6)},${f1(p2[1] - (p3[1] - p1[1]) / 6)} ${f1(p2[0])},${f1(p2[1])}`;
  }
  return d;
}
const widths = new Map();
function measure(s, size, weight = 400) {
  const key = `${s}|${size}|${weight}`;
  if (!widths.has(key)) {
    const probe = document.getElementById("probe");
    probe.setAttribute("font-size", size); probe.setAttribute("font-weight", weight);
    probe.textContent = s;
    widths.set(key, probe.getComputedTextLength());
  }
  return widths.get(key);
}

// ----------------------------------------------------------------------------- the latent field
const meshCache = {};
function meshPath(arm, a) {
  const key = arm + a.toFixed(4);
  if (meshCache[key]) return meshCache[key];
  const u = Array.from({length: 97}, (_, i) => -0.04 + 1.08 * i / 96);
  const line = pts => "M" + pts.map(p => px(arm, warp(p, a)).map(f1).join(",")).join("L");
  let d = "";
  for (let i = 0; i <= 18; i++) d += line(u.map(v => [i / 18, 0.5 - Y_HALF + 2 * Y_HALF * v]));
  for (let j = 0; j <= 9; j++) d += line(u.map(v => [v, 0.5 - Y_HALF + 2 * Y_HALF * j / 9]));
  if (Object.keys(meshCache).length > 300) for (const k in meshCache) delete meshCache[k];
  return (meshCache[key] = d);
}

function drawField(arm, f) {
  const a = amplitude(arm, f), states = BASE.map(p => warp(p, a)), color = T[arm];
  let out = el("g", {mask: `url(#field-fy-${arm})`},
    el("path", {d: meshPath(arm, a), fill: "none", stroke: T.mesh, "stroke-opacity": T.meshAlpha, "stroke-width": 0.8, mask: `url(#field-fx-${arm})`}));
  const n = committed(arm, f);
  let i0 = N_PROMPT - 1 + n, extra = 0, plan = null, pred = null;
  if (inRound(f)) {
    plan = roundPlan(arm, f.r);
    i0 = N_PROMPT - 1 + plan.before;
    pred = predicted(states, i0, plan.k, f.r);
    if (f.kind === "commit") extra = f.p > 0.7 ? plan.k + 2 : Math.round((plan.k + 2) * ease(f.p / 0.7) * 100) / 100;
  }
  // the hidden states so far: a smooth path, small dots, the current state with a halo
  const whole = Math.floor(i0 + extra), P = states.slice(0, whole + 1).map(p => px(arm, p));
  if (extra % 1 > 0 && whole + 1 < N_STATES) {  // the path grows smoothly into the next state
    const q = px(arm, states[whole + 1]), w = extra % 1, last = P[P.length - 1];
    P.push([last[0] + (q[0] - last[0]) * w, last[1] + (q[1] - last[1]) * w]);
  }
  out += el("path", {d: smooth(P), fill: "none", stroke: T.ink, "stroke-opacity": 0.55, "stroke-width": 1.6, "stroke-linecap": "round"});
  for (let i = 0; i <= whole; i++) out += el("circle", {cx: f1(P[i][0]), cy: f1(P[i][1]), r: 2.1, fill: T.ink2});
  const cur = P[P.length - 1];
  out += el("circle", {cx: f1(cur[0]), cy: f1(cur[1]), r: 10, fill: T.ink, "fill-opacity": 0.09});
  out += el("circle", {cx: f1(cur[0]), cy: f1(cur[1]), r: 4, fill: T.ink});

  if (f.kind === "draft" || f.kind === "verify") {
    const shownF = f.kind === "draft" ? easeOut(f.p) * GAMMA * 1.05 : GAMMA;
    const checked = f.kind === "verify" ? Math.min(GAMMA, Math.floor(f.p * GAMMA * 1.05) + 1) : 0;
    const ghost = states.slice(i0, i0 + GAMMA).map(p => px(arm, p));
    out += el("path", {d: smooth(ghost), fill: "none", stroke: T.ink2, "stroke-width": 1.1, "stroke-dasharray": "1 4", "stroke-linecap": "round", opacity: 0.8});
    const visible = Math.max(0, Math.min(GAMMA - 1, Math.ceil(shownF) - 1));
    if (visible > 0) {
      const R = [px(arm, states[i0]), ...pred.slice(0, visible).map(p => px(arm, p))];
      out += el("path", {d: smooth(R), fill: "none", stroke: color, "stroke-width": 1.6, "stroke-dasharray": "5 4", "stroke-linecap": "round"});
    }
    if (f.kind === "verify" && checked - 1 >= 1 && checked - 1 <= visible) {  // the region a draft must land in
      const q = px(arm, states[i0 + checked - 1]);
      out += el("circle", {cx: f1(q[0]), cy: f1(q[1]), r: f1(0.8 * TOL * FIELD.w), fill: color, "fill-opacity": 0.14, stroke: color, "stroke-opacity": 0.35, "stroke-width": 0.8});
    }
    for (let s = 1; s <= visible; s++) {
      const p = px(arm, pred[s - 1]), kind = plan.slots[s][0], appear = easeOut(shownF - s);
      if (s < checked && kind === "good") out += el("circle", {cx: f1(p[0]), cy: f1(p[1]), r: 4.2, fill: color});
      else if (s < checked) {
        out += el("circle", {cx: f1(p[0]), cy: f1(p[1]), r: 3.6, fill: "none", stroke: T.gray, "stroke-width": 1.3});
        if (kind === "bad") {
          const c = 4;
          out += el("path", {d: `M${f1(p[0] - c)},${f1(p[1] - 11 - c)}L${f1(p[0] + c)},${f1(p[1] - 11 + c)}M${f1(p[0] + c)},${f1(p[1] - 11 - c)}L${f1(p[0] - c)},${f1(p[1] - 11 + c)}`,
                             stroke: T.ink2, "stroke-width": 1.4, "stroke-linecap": "round"});
        }
      } else out += el("circle", {cx: f1(p[0]), cy: f1(p[1]), r: f1(1.5 + 2.7 * appear), fill: "none", stroke: color, "stroke-width": 1.6, opacity: appear.toFixed(2)});
    }
    if (f.r === 0) out += firstRoundNotes(arm, f, states, pred, i0, visible);
  } else if (f.kind === "commit" && f.p <= 0.7) {
    const t = ease(f.p / 0.7);
    for (let s = 1; s <= plan.k; s++) {  // accepted predictions settle onto the true states
      const q = pred[s - 1], r = states[i0 + s], p = px(arm, [q[0] + (r[0] - q[0]) * t, q[1] + (r[1] - q[1]) * t]);
      out += el("circle", {cx: f1(p[0]), cy: f1(p[1]), r: f1(4.2 - 2 * t), fill: color, opacity: (1 - 0.5 * t).toFixed(2)});
    }
  }
  if (arm === "nextlat" && (f.kind === "morph" || f.kind === "ready")) {
    const alpha = f.kind === "morph" ? clamp01(3 * (f.p - 0.1)) : 1;
    out += txt(FIELD.x[arm] + FIELD.w / 2, FIELD.top + FIELD.h - 14, "post hoc NextLat makes the next state easier to roll forward", 12.5, T.ink2,
               {"text-anchor": "middle", opacity: alpha.toFixed(2), "font-style": "italic"});
  }
  return out;
}

function note(x, y, tx, ty, label, anchor, alpha) {  // a quiet annotation with a hairline leader
  return el("g", {opacity: alpha.toFixed(2)},
    el("path", {d: `M${f1(x)},${f1(y)}L${f1(tx)},${f1(ty)}`, stroke: T.ink2, "stroke-width": 0.8, fill: "none"}) +
    el("circle", {cx: f1(x), cy: f1(y), r: 1.6, fill: T.ink2}) +
    txt(tx + (anchor === "start" ? 4 : -4), ty + 4, label, 12, T.ink2, {"text-anchor": anchor}));
}
function firstRoundNotes(arm, f, states, pred, i0, visible) {
  const alpha = f.kind === "draft" ? clamp01(2.5 * (f.p - 0.45)) : f.kind === "verify" ? clamp01(1.2 - f.p) : 0;
  if (alpha <= 0 || visible < 4) return "";
  const k = C.rounds[arm][0], top = FIELD.top + 16, bottom = FIELD.top + FIELD.h - 12;
  if (arm === "frozen") {
    const r = px(arm, pred[Math.min(k, 3)]), g = px(arm, states[i0 + 3]);  // the first rejected draft; the true path ahead
    return note(r[0], r[1], r[0] + 54, Math.min(bottom, r[1] + 34), "the drafter drifts off the path", "start", alpha)
         + note(g[0], g[1], g[0] + 44, Math.max(top, g[1] - 22), "where the model actually goes", "start", alpha);
  }
  const r = px(arm, pred[k - 1]);  // the last accepted draft
  return note(r[0], r[1], r[0] + 54, Math.min(bottom, r[1] + 38), `it stays on the path for ${k} drafts`, "start", alpha);
}

// ----------------------------------------------------------------------------- the running text
function laneTokens(arm, f) {
  const toks = C.prompt.split(" ").map(w => ({w, kind: "prompt"}));
  const n = committed(arm, f);
  for (const w of C.words.slice(0, n)) toks.push({w, kind: "done"});
  if (!inRound(f) || (f.kind === "commit" && f.p > 0.7)) return toks;
  const {slots, bonus} = roundPlan(arm, f.r);
  const shownF = f.kind === "draft" ? easeOut(f.p) * GAMMA * 1.05 : GAMMA;
  const checked = f.kind === "verify" ? Math.min(GAMMA, Math.floor(f.p * GAMMA * 1.05) + 1) : f.kind === "commit" ? GAMMA : 0;
  slots.forEach(([kind, w], s) => {
    if (s >= Math.ceil(shownF)) return;
    const appear = easeOut(shownF - s), done = s < checked;
    if (f.kind === "commit") {
      const t = ease(f.p / 0.7);
      if (kind === "own" || kind === "good") toks.push({w, own: s === 0, kind: "settling", t});
      else if (kind === "bad") toks.push({w: bonus, kind: "fix", t});
      else toks.push({w, kind: "leaving", t});
    } else toks.push({w, own: s === 0, kind: done ? (kind === "own" || kind === "good" ? "ok" : kind) : "draft", appear});
  });
  return toks;
}

function drawLane(arm, f) {
  const color = T[arm], x0 = FIELD.x[arm], width = FIELD.w, size = LANE.size, space = measure("a a", size) - 2 * measure("a", size);
  const toks = laneTokens(arm, f);
  let x = 0;
  const marked = t => t.kind !== "prompt" && t.kind !== "done";
  toks.forEach((t, i) => {
    t.width = measure(t.w, size);
    t.scale = t.kind === "leaving" ? 1 - t.t : 1;   // discarded drafts collapse out of the line
    const gap = space + (marked(t) || (toks[i + 1] && marked(toks[i + 1])) ? 4 : 0);
    t.x = x;
    x += (t.width + gap) * t.scale;
  });
  const offset = Math.max(0, x - width + 6);
  let out = "";
  for (const t of toks) {
    const tx = x0 + t.x - offset, y = LANE.base;
    if (tx + t.width < x0 - 40) continue;
    let fill = T.ink, opacity = 1, pill = 0, strike = false, under = 0;
    if (t.kind === "prompt") fill = T.ink2;
    else if (t.kind === "draft") { pill = T.tint * t.appear; opacity = t.appear; }
    else if (t.kind === "ok") pill = T.tintStrong;
    else if (t.kind === "bad") { fill = T.ink2; strike = true; }
    else if (t.kind === "discard") { fill = T.gray; opacity = 0.6; }
    else if (t.kind === "settling") pill = T.tintStrong * (1 - t.t);
    else if (t.kind === "fix") under = 1 - 0.6 * t.t;
    else if (t.kind === "leaving") { fill = T.gray; opacity = 0.6 * (1 - t.t); }
    const pillColor = t.own ? T.ink2 : color;
    if (pill > 0.005) out += el("rect", {x: f1(tx - 2.5), y: f1(y - 15), width: f1(t.width + 5), height: 21, rx: 4, fill: pillColor, "fill-opacity": pill.toFixed(3)});
    out += txt(tx, y, t.w, size, fill, {opacity: opacity.toFixed(2)});
    if (strike) out += el("path", {d: `M${f1(tx - 1)},${f1(y - 5)}L${f1(tx + t.width + 1)},${f1(y - 5)}`, stroke: T.ink2, "stroke-width": 1.2});
    if (under > 0) out += el("path", {d: `M${f1(tx)},${f1(y + 4)}L${f1(tx + t.width)},${f1(y + 4)}`, stroke: color, "stroke-width": 1.6, opacity: under.toFixed(2)});
  }
  return el("g", {mask: offset > 0 ? `url(#lane-mask-${arm})` : undefined}, out);
}

function drawStatus(arm, f) {
  const x0 = FIELD.x[arm], n = committed(arm, f);
  if (f.kind === "end") {
    const p = easeOut(f.p * 4), tpp = C.tpp[arm], color = T[arm];
    const gain = arm === "nextlat" ? `  +${Math.round(100 * (C.tpp.nextlat / C.tpp.frozen - 1))}%` : "";
    return el("g", {opacity: p.toFixed(2)},
      txt(x0, LANE.status, `${C.rounds[arm].length} passes, ${n} words, identical text`, 12, T.ink2) +
      el("rect", {x: x0, y: LANE.stat - 6, width: f1(FIELD.w * 0.4 * tpp / 4.5 * p), height: 4, rx: 2, fill: color}) +
      txt(x0 + FIELD.w * 0.4 * tpp / 4.5 + 10, LANE.stat, tpp.toFixed(2), 20, T.ink, {"font-weight": 600}) +
      txt(x0 + FIELD.w * 0.4 * tpp / 4.5 + 10 + measure(tpp.toFixed(2), 20, 600) + 8, LANE.stat, `tokens per verification pass${gain}`, 12, T.ink2));
  }
  const passes = !inRound(f) ? 0 : f.r + (f.kind === "draft" ? 0 : 1);
  const phase = f.kind === "draft" ? "the drafter proposes the next words" : f.kind === "verify" ? "one pass of the model checks them"
    : f.kind === "commit" ? "accepted words join the text" : "";
  return txt(x0, LANE.status, `pass ${passes}`, 12, T.ink2, {"font-weight": 600}) + txt(x0 + 48, LANE.status, `${n} words`, 12, T.ink2)
       + (phase ? txt(x0 + FIELD.w, LANE.status, phase, 12, T.ink2, {"text-anchor": "end", opacity: (inRound(f) ? 1 : 0)}) : "");
}

function drawLabels(arm, f) {
  const x0 = FIELD.x[arm];
  const after = arm === "nextlat" && f.kind !== "intro" && (f.kind !== "morph" || f.p > 0.5);
  const label = arm === "frozen" ? "PRETRAINED MODEL (W0)" : after ? "AFTER POST HOC NEXTLAT" : "PRETRAINED MODEL (W0)";
  const err = arm === "nextlat" && after ? C.fpsi.nextlat : C.fpsi.frozen;
  let fade = 1;
  if (arm === "nextlat" && f.kind === "morph") fade = Math.abs(f.p - 0.5) * 2;  // crossfade the label
  return txt(x0, 18, label, 11.5, T.ink, {"font-weight": 600, "letter-spacing": "0.08em", opacity: fade.toFixed(2)})
       + txt(x0 + FIELD.w, 18, `next-state error ${err.toFixed(3)}`, 11.5, T.ink2, {"text-anchor": "end", opacity: fade.toFixed(2)});
}

// ----------------------------------------------------------------------------- controls (play, scrubber)
const xOf = t => TRACK.x0 + (TRACK.x1 - TRACK.x0) * t / LOOP;
function drawControls() {
  let out = "";
  out += el("g", {id: "play", class: "control", role: "button", tabindex: 0, "aria-label": playing ? "Pause animation" : "Play animation"},
    el("circle", {class: "focus-ring", cx: 36, cy: TRACK.y, r: 15, fill: "none", stroke: T.ink2, "stroke-width": 1, opacity: 0}) +
    el("circle", {cx: 36, cy: TRACK.y, r: 12, fill: "transparent", stroke: T.faint, "stroke-width": 1}) +
    (playing ? el("path", {d: `M32.5,${TRACK.y - 4.5}V${TRACK.y + 4.5}M39.5,${TRACK.y - 4.5}V${TRACK.y + 4.5}`, stroke: T.ink2, "stroke-width": 2, "stroke-linecap": "round"})
             : el("path", {d: `M33.5,${TRACK.y - 5}L41,${TRACK.y}L33.5,${TRACK.y + 5}Z`, fill: T.ink2})));
  const x = xOf(Math.min(clock, LOOP - 1));
  out += el("g", {id: "track", class: "control", role: "slider", tabindex: 0, "aria-label": "Animation time",
                  "aria-valuemin": 0, "aria-valuemax": LOOP, "aria-valuenow": Math.round(clock)},
    el("rect", {x: TRACK.x0 - 8, y: TRACK.y - 14, width: TRACK.x1 - TRACK.x0 + 16, height: 34, fill: "transparent"}) +
    el("line", {x1: TRACK.x0, y1: TRACK.y, x2: TRACK.x1, y2: TRACK.y, stroke: T.faint, "stroke-width": 2, "stroke-linecap": "round"}) +
    el("line", {x1: TRACK.x0, y1: TRACK.y, x2: f1(x), y2: TRACK.y, stroke: T.ink2, "stroke-width": 2, "stroke-linecap": "round"}) +
    TICKS.map(k => el("line", {x1: f1(xOf(k.t)), y1: TRACK.y + 5, x2: f1(xOf(k.t)), y2: TRACK.y + 9, stroke: T.ink2, "stroke-width": 1}) +
                   txt(xOf(k.t), TRACK.y + 22, k.label, 10.5, T.ink2, {"text-anchor": k.t === 0 ? "start" : "middle"})).join("") +
    el("circle", {cx: f1(x), cy: TRACK.y, r: 6, fill: T.ink}) +
    el("circle", {class: "focus-ring", cx: f1(x), cy: TRACK.y, r: 9, fill: "none", stroke: T.ink2, "stroke-width": 1, opacity: 0}));
  out += txt(24, 448, `Schematic: a cartoon latent space and an example sentence. Drafts accepted per pass follow our measured averages (${C.mean.frozen.toFixed(2)} vs ${C.mean.nextlat.toFixed(2)}).`,
             10.5, T.ink2);
  return out;
}

// ----------------------------------------------------------------------------- render loop
const dyn = document.getElementById("dyn"), controls = document.getElementById("controls");
function render() {
  const f = stateAt(clock);
  let out = "";
  for (const arm of ARMS) out += drawLabels(arm, f) + drawField(arm, f) + drawLane(arm, f) + drawStatus(arm, f);
  dyn.innerHTML = out;
  controls.innerHTML = drawControls();
}
function buildStatic() {
  // masks that fade the mesh at the field's edges and the running text at its left edge
  let defs = "";
  for (const arm of ARMS) {
    const x = FIELD.x[arm];
    for (const [axis, grad] of [["fx", "fade-x"], ["fy", "fade-y"]])
      defs += el("mask", {id: `field-${axis}-${arm}`, maskUnits: "userSpaceOnUse", x, y: FIELD.top, width: FIELD.w, height: FIELD.h},
        el("rect", {x, y: FIELD.top, width: FIELD.w, height: FIELD.h, fill: `url(#${grad})`}));
    defs += el("mask", {id: `lane-mask-${arm}`, maskUnits: "userSpaceOnUse", x: x - 10, y: LANE.base - 24, width: FIELD.w + 20, height: 34},
      el("rect", {x: x - 10, y: LANE.base - 24, width: FIELD.w + 20, height: 34, fill: "url(#fade-left)"}));
  }
  document.querySelector("defs").insertAdjacentHTML("beforeend", defs);
}

// theme: the blog page's toggle (same origin), else the reader's OS setting
function theme() {
  const forced = /theme=(light|dark)/.exec(location.hash);
  if (forced) return forced[1];
  try { const t = window.parent.document.documentElement.getAttribute("data-theme"); if (t === "dark" || t === "light") return t; } catch (e) {}
  return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}
function applyTheme() {
  T = THEMES[theme()];
  // an iframe whose color-scheme differs from its page gets an opaque canvas: match the page, stay transparent
  let scheme = theme();
  try { if (window.parent !== window) scheme = getComputedStyle(window.parent.document.documentElement).colorScheme || scheme; } catch (e) {}
  document.documentElement.style.colorScheme = scheme;
  render();
}

const hash = /t=(\d+)/.exec(location.hash);
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
let playing = !hash && !reduced, visible = true, lastFrame = null, dragging = false;
let clock = hash ? +hash[1] : reduced ? SEG[SEG.length - 1].t0 + 1500 : 0;
function setPlaying(v) { playing = v; lastFrame = null; render(); }
const svg = document.getElementById("scene");
function svgX(e) { const pt = svg.createSVGPoint(); pt.x = e.clientX; pt.y = e.clientY; return pt.matrixTransform(svg.getScreenCTM().inverse()).x; }
function scrubTo(e) { clock = clamp01((svgX(e) - TRACK.x0) / (TRACK.x1 - TRACK.x0)) * (LOOP - 1); render(); }
svg.addEventListener("pointerdown", e => {
  const target = e.target.closest(".control");
  if (target && target.id === "play") { setPlaying(!playing); return; }
  if (target && target.id === "track") { dragging = true; svg.setPointerCapture(e.pointerId); setPlaying(false); scrubTo(e); return; }
  setPlaying(!playing);
});
svg.addEventListener("pointermove", e => { if (dragging) scrubTo(e); });
svg.addEventListener("pointerup", () => { dragging = false; });
svg.addEventListener("keydown", e => {
  const id = document.activeElement && document.activeElement.id;
  if (e.key === " " || e.key === "Enter") { e.preventDefault(); setPlaying(!playing); }
  else if (id === "track" && (e.key === "ArrowRight" || e.key === "ArrowLeft")) {
    e.preventDefault();
    const next = e.key === "ArrowRight" ? TICKS.find(k => k.t > clock + 1) : [...TICKS].reverse().find(k => k.t < clock - 1);
    clock = next ? next.t + 1 : clock; setPlaying(false);
    document.getElementById("track").focus();
  }
});
new IntersectionObserver(entries => { visible = entries[0].isIntersecting; lastFrame = null; }).observe(svg);
buildStatic();
applyTheme();
try { new MutationObserver(applyTheme).observe(window.parent.document.documentElement, {attributes: true, attributeFilter: ["data-theme"]}); } catch (e) {}
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", applyTheme);
function frame(now) {
  if (playing && visible && !dragging) {
    if (lastFrame !== null) clock = (clock + Math.min(now - lastFrame, 100)) % LOOP;
    lastFrame = now;
    render();
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
</script>
</body></html>
"""


def main() -> None:
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(PAGE.replace("/*CONFIG*/", json.dumps(CONFIG, ensure_ascii=False)), encoding="utf-8")
    print(f"{out}: {out.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
