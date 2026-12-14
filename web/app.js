/* Neume Singer Flash: the page. Notes live in beats ({id, s, e, p, w, br}); w is the word on the note, "~" holds the
   word before it, br starts a new sung line. Lines also break at a rest of one beat or more. */
const $ = id => document.getElementById(id);
const NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
const LW = 64, TOP = 34, LEAD = 0.3, MINLEN = 0.05, HOLD = '~';
let BW = 110, RH = 26;                               // zoom: pixels per beat and per semitone
try { const z = JSON.parse(localStorage.sfZoom2 || 'null'); if (z && z.bw > 0 && z.rh > 0) { BW = z.bw; RH = z.rh; } } catch (e) { /* defaults */ }
const name = p => NAMES[((p % 12) + 12) % 12] + (Math.floor(p / 12) - 1), sharp = p => NAMES[((p % 12) + 12) % 12].includes('#');
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

const DEF = () => ({ bpm: 112, notes: [], lang: 'ne', fit: false, len: 1, quant: false, grid: 0.25, loop: false, metro: false });
let S = DEF(), pid = null, pname = 'Untitled', projects = [], saveT = null, voicesOk = [];
let sel = new Set(), cur = 0, nextId = 1, undo = [], redo = [], takes = [], curTake = null, busy = false, maxLine = 12, clip = [], kbOct = 0;
let lo = 47, hi = 85;
const spb = () => 60 / S.bpm;                       // seconds per beat
const byTime = () => S.notes.sort((a, b) => a.s - b.s || a.p - b.p);
const endBeat = () => S.notes.length ? Math.max(...S.notes.map(n => n.e)) : 0;
const gstep = () => S.grid || 0.25, snap = (b, free) => free ? b : Math.round(b / gstep()) * gstep();
const picked = () => S.notes.filter(n => sel.has(n.id));

// ---------------------------------------------------------------- state
function save() { localStorage.singerFlash = JSON.stringify(S); if (pid) { clearTimeout(saveT); saveT = setTimeout(pushProject, 600); } }
function load() {
  try { const d = JSON.parse(localStorage.singerFlash || 'null'); if (d && Array.isArray(d.notes)) S = Object.assign(S, d); } catch (e) { /* start empty */ }
  S.notes.forEach(n => { n.id = nextId++; }); cur = endBeat();
}
function mark() { undo.push(JSON.stringify(S.notes)); if (undo.length > 200) undo.shift(); redo = []; }
function restore(from, to) {
  if (!from.length) return; to.push(JSON.stringify(S.notes)); S.notes = JSON.parse(from.pop()); sel.clear(); changed(false);
}
function changed(fixOverlap = true) {
  byTime();
  if (fixOverlap) S.notes.forEach((a, i) => {          // a small overlap is a slip and gets trimmed; a big one is a chord and stays
    for (let j = i + 1; j < S.notes.length && S.notes[j].s < a.e - 1e-6; j++) {
      const b = S.notes[j], o = Math.min(a.e, b.e) - b.s; if ((a.v || '') === (b.v || '') && b.s > a.s + 1e-6 && o < 0.5 * Math.min(a.e - a.s, b.e - b.s)) { a.e = Math.max(a.s + MINLEN, b.s); break; }
    }
  });
  save(); render();
}

// ---------------------------------------------------------------- lines (sung phrases) and voices (notes that sound together are sung as separate voices and mixed)
const vidOf = n => voicesOk.includes(n.v) ? n.v : '';      // a note's singer, or '' when it has none (or that voice was deleted)
const vcol = id => { const i = voicesOk.indexOf(id); return i < 0 ? 0 : i % 5 + 1; };
const vname = id => { const v = voiceInfo.find(q => q.id === id); return !v ? 'No singer' : v.name !== v.id ? v.name : 'Singer ' + (voiceInfo.filter(q => q.name === q.id).indexOf(v) + 1); };
function analyse() {
  const ns = S.notes.slice().sort((a, b) => a.s - b.s || b.p - a.p), vs = [], order = [];
  ns.forEach(n => { n._s = vidOf(n); if (!order.includes(n._s)) order.push(n._s); });
  order.forEach(k => {                                // each singer's notes on their own; within one singer the first free voice, top note of a chord first
    const ends = [], base = vs.length;
    ns.forEach(n => {
      if (n._s !== k) return; let v = ends.findIndex(e => e <= n.s + 1e-6); if (v < 0) { v = ends.length; const a = []; a.singer = k; vs.push(a); }
      ends[v] = n.e; const t = base + v; n._v = t; n._prev = vs[t][vs[t].length - 1] || null; vs[t].push(n); n._w = n.w; n._inh = false; n._real = '';
    });
  });
  vs.forEach((notes, v) => {                          // a harmony note with no word of its own sings the word it sounds with
    let last = '';
    notes.forEach(n => {
      if (!n._w && v > 0) {
        let best = null, bo = 0; ns.forEach(m => { if (m._v < v && m._w) { const o = Math.min(m.e, n.e) - Math.max(m.s, n.s); if (o > bo + 1e-9) { bo = o; best = m; } } });
        if (best) { n._w = best._w; n._real = best._real; n._inh = true; }
      }
      if (!n._real) n._real = n._w === HOLD ? last : n._w; if (n._real) last = n._real;
    });
  });
  const lines = [], probs = []; let needWords = 0;
  vs.forEach(notes => {
    let cur = null;
    notes.forEach(n => {
      if (!cur || n.br || n.s - n._prev.e >= 1 - 1e-6) { cur = { notes: [], words: [], singer: notes.singer }; lines.push(cur); }
      n._line = lines.length - 1; cur.notes.push(n);
      if (!n._w) needWords++;
      else if (n._w === HOLD) { if (cur.words.length) cur.words[cur.words.length - 1].n++; else if (n._inh && n._real) cur.words.push({ w: n._real, n: 1 }); else probs.push(`A line starts with a held note (${name(n.p)}). Give its first note a word.`); }
      else cur.words.push({ w: n._w, n: 1 });
    });
  });
  lines.forEach(l => {
    const d = (l.notes[l.notes.length - 1].e - l.notes[0].s) * spb();
    if (d > maxLine) probs.push(`A line is ${d.toFixed(1)} s long (the limit is ${maxLine} s). Add a rest, or press L on a note to start a new line.`);
  });
  if (needWords) probs.unshift(`${needWords} ${needWords === 1 ? 'note needs a word' : 'notes need words'}`);
  return { lines, probs, needWords, voices: vs.length, unassigned: ns.filter(n => !n._s).length };
}

// ---------------------------------------------------------------- drawing
const lane = $('lane'), grid = $('grid'), roll = $('roll');
const x = b => b * BW, y = p => (hi - p) * RH;
function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
function render() {
  const ps = S.notes.map(n => n.p); lo = Math.min(47, ...ps) - 1; hi = Math.max(85, ...ps) + 1;
  const rows = hi - lo + 1, bars = Math.max(4, Math.ceil(Math.max(endBeat(), cur) / 4) + 2), W = bars * 4 * BW, H = rows * RH, g = gstep();
  grid.style.width = LW + W + 'px'; grid.style.height = TOP + H + 'px';
  lane.style.left = LW + 'px'; lane.style.top = TOP + 'px'; lane.style.width = W + 'px'; lane.style.height = H + 'px';
  const ln = (c, w) => `repeating-linear-gradient(to right, ${c} 0, ${c} 1px, transparent 1px, transparent ${w}px)`;
  const layers = [ln('var(--c-line-strong)', 4 * BW)]; if (BW >= 14) layers.push(ln('var(--c-line)', BW));
  if (g < 1 && g * BW >= 12) layers.push(ln('color-mix(in srgb, var(--c-line) 55%, transparent)', g * BW));
  lane.style.backgroundImage = layers.join(',');
  const barsEl = $('bars'); barsEl.replaceChildren(); barsEl.style.width = LW + W + 'px';
  const every = 4 * BW >= 46 ? 1 : 4 * BW >= 23 ? 2 : 4;
  for (let b = 0; b < bars; b += every) { const t = el('div', 'pointer-events-none absolute top-2 text-[13px] font-medium text-muted', b + 1); t.style.left = LW + b * 4 * BW + Math.min(7, BW) + 'px'; barsEl.appendChild(t); }
  const lab = $('labels'); lab.replaceChildren(); lab.style.width = LW + 'px'; lab.style.height = H + 'px';
  lane.replaceChildren();
  for (let p = hi; p >= lo; p--) {
    const sh = sharp(p), show = sh ? RH >= 22 : RH >= 15 || p % 12 === 0;
    const l = el('div', 'flex items-center justify-end pr-3 ' + (sh ? 'text-dim' : 'font-medium text-muted'), show ? name(p) : ''); l.style.height = RH + 'px'; l.dataset.p = p; l.dataset.t = show ? name(p) : '';
    l.style.fontSize = (sh ? Math.min(10, RH * 0.45) : clamp(RH * 0.5, 9, 13)) + 'px'; lab.appendChild(l);
    const r = el('div', 'pointer-events-none absolute left-0 right-0 border-b border-line'); r.style.top = y(p) + 'px'; r.style.height = RH + 'px'; if (RH < 15) r.style.borderBottomWidth = p % 12 === 0 ? '1px' : '0';
    r.style.background = sh ? 'var(--c-row-alt)' : ''; lane.appendChild(r);
  }
  Object.keys(held).forEach(p => litKey(+p, true));
  const { probs, lines, voices, unassigned } = analyse(), ns = byTime(), pad = RH >= 22 ? 2 : 1, nh = RH - 2 * pad, fs = clamp(nh * 0.58, 9, 15);
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); svg.setAttribute('class', 'pointer-events-none absolute left-0 top-0 overflow-visible'); svg.setAttribute('width', W); svg.setAttribute('height', H); lane.appendChild(svg);
  ns.forEach((n, i) => {
    const w = Math.max(5, x(n.e - n.s) - 3), d = el('div', 'note absolute flex items-center cursor-grab' + (sel.has(n.id) ? ' sel' : '') + (n._w ? '' : ' empty'));
    d.dataset.id = n.id; d.dataset.c = vcol(n._s); d.style.left = x(n.s) + 1.5 + 'px'; d.style.top = y(n.p) + pad + 'px'; d.style.width = w + 'px'; d.style.height = nh + 'px'; d.style.borderRadius = Math.min(7, nh * 0.3, w / 2) + 'px';
    if (w > 14) { const word = el('span', 'pointer-events-none min-w-0 flex-1 overflow-hidden whitespace-nowrap font-[family-name:var(--font-lyric)] font-semibold leading-[1.5]', n._w || '?'); if (n._inh) word.style.opacity = '0.55'; word.style.fontSize = fs + 'px'; word.style.paddingLeft = clamp(w * 0.1, 2, 9) + 'px'; d.appendChild(word); }
    if (w > 90 && RH >= 22) d.appendChild(el('span', 'pointer-events-none pr-2 text-[11px] font-medium' + (n._w ? ' text-on-note-dim' : ''), name(n.p)));
    d.appendChild(el('span', 'absolute bottom-0 right-0 top-0 cursor-ew-resize')).style.width = Math.min(12, w / 3) + 'px';
    lane.appendChild(d);
    const prev = n._prev;
    if (n._w === HOLD && prev && prev._line === n._line && prev.p !== n.p) {     // the tie from the held word to its next note
      const x0 = x(prev.e) - 2, y0 = y(prev.p) + RH / 2, x1 = x(n.s) + 2, y1 = y(n.p) + RH / 2, mx = (x0 + x1) / 2 + 8;
      const pth = document.createElementNS(svg.namespaceURI, 'path'); pth.setAttribute('d', `M${x0} ${y0} C ${mx + 14} ${y0}, ${mx - 6} ${y1}, ${x1} ${y1}`);
      pth.setAttribute('fill', 'none'); pth.setAttribute('stroke', `var(--c-n${vcol(n._s)})`); pth.setAttribute('stroke-width', '2'); svg.appendChild(pth);
    }
  });
  const c = el('div', 'pointer-events-none absolute top-0 bottom-0 w-0 border-l-2 border-dashed border-teal/70'); c.id = 'cursor'; c.style.left = x(cur) + 'px'; lane.appendChild(c);
  const ph = el('div', 'pointer-events-none absolute top-0 bottom-0 hidden w-[2px] bg-ink'); ph.id = 'playhead'; lane.appendChild(ph);
  if (drag && drag.kind === 'marq' && drag.moved) {
    const m = el('div', 'pointer-events-none absolute rounded-sm border border-teal bg-teal/15'); m.style.left = Math.min(drag.x0, drag.x1) + 'px'; m.style.top = Math.min(drag.y0, drag.y1) + 'px';
    m.style.width = Math.abs(drag.x1 - drag.x0) + 'px'; m.style.height = Math.abs(drag.y1 - drag.y0) + 'px'; lane.appendChild(m);
  }
  const f = $('fit');
  if (!S.notes.length) { f.textContent = 'Click the grid to add notes, or press Record and play.'; f.className = 'ml-auto text-right text-[13px] text-muted'; }
  else if (probs.length) { f.textContent = probs[0]; f.className = 'ml-auto max-w-[40%] text-right text-[13px] text-danger'; }
  else { const n = lines.length; f.textContent = `${S.notes.length} notes, ${n} ${n === 1 ? 'line' : 'lines'}` + (voices > 1 ? `, ${voices} voices` : ''); f.className = 'ml-auto text-right text-[13px] text-muted'; }
  $('sing').disabled = busy; $('singGo').disabled = busy || !S.notes.length || probs.length > 0 || unassigned > 0;
  $('singWhy').textContent = !S.notes.length ? 'Add some notes first.' : unassigned ? '' : probs[0] || ''; $('singWhy').classList.toggle('hidden', !$('singWhy').textContent);
  const ps_ = picked(), ids = [...new Set(ps_.map(vidOf))], ns_ = $('noteSinger'); ns_.replaceChildren();
  ns_.appendChild(new Option(!ps_.length ? 'Singer: select notes' : ids.length > 1 ? 'Singer: mixed' : 'Singer: none', '')); voiceInfo.forEach(v => ns_.appendChild(new Option('Singer: ' + vname(v.id), v.id)));
  if (ps_.length && ids[0]) ns_.appendChild(new Option('Remove singer', '-')); ns_.value = ps_.length && ids.length === 1 ? ids[0] : ''; ns_.disabled = !ps_.length;
  if (!$('singPop').classList.contains('hidden')) renderVoices();
  $('bpmLabel').textContent = S.bpm + ' BPM'; [['loop', S.loop], ['metro', S.metro], ['rec', !!rec]].forEach(([id, on]) => { $(id).classList.toggle('border-teal', !!on); $(id).classList.toggle('text-teal', !!on && id !== 'rec'); $(id).classList.toggle('bg-raise', !!on); }); $('audio').loop = !!S.loop;
  $('hint').textContent = sel.size > 1 ? `${sel.size} notes selected. Drag to move them, Cmd or Ctrl + C to copy, Delete to remove.`
    : 'Click the grid to add a note. Double-click a note to type its word. Right-click removes it. Hold Alt to ignore the grid.';
}
function zoom(kx, ky, cx, cy) {                      // keeps the point under (cx, cy) where it is
  const r = roll.getBoundingClientRect(); if (cx == null) { cx = r.left + LW + (r.width - LW) / 2; cy = r.top + TOP + (r.height - TOP) / 2; }
  const bx = (roll.scrollLeft + cx - r.left - LW) / BW, by = (roll.scrollTop + cy - r.top - TOP) / RH;
  BW = clamp(BW * kx, 10, 1200); RH = clamp(RH * ky, 10, 72); localStorage.sfZoom2 = JSON.stringify({ bw: BW, rh: RH }); render();
  roll.scrollLeft = bx * BW - (cx - r.left - LW); roll.scrollTop = by * RH - (cy - r.top - TOP);
}
roll.addEventListener('wheel', ev => {               // Cmd/Ctrl + wheel (or pinch) zooms time, Alt + wheel zooms pitch
  if (!(ev.ctrlKey || ev.metaKey || ev.altKey)) return; ev.preventDefault(); const k = Math.exp(-clamp(ev.deltaY, -60, 60) * 0.01);
  if (ev.altKey) zoom(1, k, ev.clientX, ev.clientY); else zoom(k, 1, ev.clientX, ev.clientY);
}, { passive: false });
[['zxOut', 1 / 1.25, 1], ['zxIn', 1.25, 1], ['zyOut', 1, 1 / 1.2], ['zyIn', 1, 1.2]].forEach(([id, kx, ky]) => { $(id).onclick = () => zoom(kx, ky); });
$('bars').addEventListener('pointerdown', ev => { cur = Math.max(0, snap((ev.clientX - lane.getBoundingClientRect().left) / BW, ev.altKey)); sel.clear(); render(); });

// ---------------------------------------------------------------- sound
let ac = null;
function audioCtx() { if (!ac) ac = new (window.AudioContext || window.webkitAudioContext)(); if (ac.state === 'suspended') ac.resume(); return ac; }
function tone(p, t, d, g = 0.16) {
  const a = audioCtx(), o = a.createOscillator(), v = a.createGain(); o.type = 'triangle'; o.frequency.value = 440 * 2 ** ((p - 69) / 12);
  v.gain.setValueAtTime(0, t); v.gain.linearRampToValueAtTime(g, t + 0.015); v.gain.setValueAtTime(g, t + Math.max(0.03, d - 0.04)); v.gain.linearRampToValueAtTime(0, t + d);
  o.connect(v).connect(a.destination); o.start(t); o.stop(t + d + 0.03); return o;
}
const blip = p => tone(p, audioCtx().currentTime, 0.22);
function tick(t, hi_) { const a = audioCtx(), o = a.createOscillator(), v = a.createGain(); o.frequency.value = hi_ ? 1600 : 1000; v.gain.setValueAtTime(0.22, t); v.gain.exponentialRampToValueAtTime(0.001, t + 0.05); o.connect(v).connect(a.destination); o.start(t); o.stop(t + 0.06); return o; }

let playing = null;   // {kind: 'notes'|'take', oscs, t0 (audio clock time of beat 0)}
const ICON_PLAY = 'M7 4.5v15a1 1 0 0 0 1.5.86l12.5-7.5a1 1 0 0 0 0-1.72L8.5 3.64A1 1 0 0 0 7 4.5z', ICON_STOP = 'M7 6h10a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1H7a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1z';
function setIcons() {
  $('playIcon').firstElementChild.setAttribute('d', playing && playing.kind === 'notes' ? ICON_STOP : ICON_PLAY);
  const ti = $('takeIcon'); if (ti) ti.firstElementChild.setAttribute('d', !$('audio').paused ? BARS : TRI);
}
function stopNotes() { if (playing && playing.kind === 'notes') { playing.oscs.forEach(o => { try { o.stop(); } catch (e) { /* ended */ } }); playing = null; } hidePlayhead(); setIcons(); }
function schedule(b0, t) {                           // one pass from beat b0 starting at audio time t; returns the beat it ends on
  const k = spb(), end = S.loop ? Math.max(b0 + 1, Math.ceil(endBeat() / 4 - 1e-6) * 4) : endBeat();
  S.notes.forEach(n => { if (n.s >= b0 - 1e-6) playing.oscs.push(tone(n.p, t + (n.s - b0) * k, (n.e - n.s) * k)); });
  if (S.metro) for (let b = Math.ceil(b0 - 1e-6); b < end - 1e-6; b++) playing.oscs.push(tick(t + (b - b0) * k, b % 4 === 0));
  return end;
}
function playNotes() {
  if (rec) return toggleRec();
  if (playing && playing.kind === 'notes') return stopNotes();
  if (!S.notes.length) return; $('audio').pause();
  const a = audioCtx(), first = byTime()[0].s, b0 = cur > first && cur < endBeat() - 1e-6 ? cur : first, t = a.currentTime + 0.08;
  playing = { kind: 'notes', oscs: [], b0, t0: t - b0 * spb(), end: 0 }; playing.end = schedule(b0, t); setIcons(); frame();
}
function hidePlayhead() { const p = $('playhead'); if (p) p.classList.add('hidden'); }
function showPlayhead(beat) {
  const p = $('playhead'); if (!p) return; p.classList.remove('hidden'); p.style.left = x(beat) + 'px';
  const vx = LW + x(beat) - roll.scrollLeft; if (vx > roll.clientWidth - 80 || vx < LW) roll.scrollLeft = Math.max(0, x(beat) - 120);
}
function frame() {
  const au = $('audio');
  if (playing && playing.kind === 'notes') {
    const k = spb(); let beat = (ac.currentTime - playing.t0) / k;
    if (S.loop && beat > playing.end - 0.15 / k) {                // line up the next time round just before this one ends
      const t = playing.t0 + playing.end * k; playing.oscs = playing.oscs.slice(-300); playing.t0 = t - playing.b0 * k; playing.end = schedule(playing.b0, t); beat = playing.b0;
    }
    if (beat > playing.end + 0.3) stopNotes(); else { showPlayhead(Math.max(beat, playing.b0)); requestAnimationFrame(frame); }
  } else if (!au.paused && S.notes.length) {
    showPlayhead(byTime()[0].s + (au.currentTime - LEAD) / spb()); requestAnimationFrame(frame);
  }
}

// ---------------------------------------------------------------- playing keys (computer keys, MIDI keyboard): they only sound and light up; Record writes them in at the dashed cursor
const held = {}, live = {}; let rec = null, metro = null;
// When a key event really happened, on the audio clock: the event's own timestamp, minus the delay between the audio clock and what is heard
// (the player follows the clicks they hear, which come out late by the output latency).
function heardAt(ts) {
  const a = audioCtx(); let t = a.currentTime;
  if (ts != null && a.getOutputTimestamp) { const o = a.getOutputTimestamp(); if (o && o.performanceTime > 0) t = o.contextTime + (ts - o.performanceTime) / 1000; }
  else t -= (a.outputLatency || 0) + (a.baseLatency || 0);
  return t;
}
function noteOn(p, ts) {
  if (p in held) return; const a = audioCtx(); held[p] = heardAt(ts);
  const o = a.createOscillator(), v = a.createGain(); o.type = 'triangle'; o.frequency.value = 440 * 2 ** ((p - 69) / 12); v.gain.value = 0.15; o.connect(v).connect(a.destination); o.start(); live[p] = [o, v];
  litKey(p, true);                                    // only sounds and lights its key; notes are written only while recording
}
function noteOff(p, ts) {
  if (!(p in held)) return; const t = held[p]; delete held[p]; litKey(p, false); const a = audioCtx(), lv = live[p];
  if (lv) { lv[1].gain.setTargetAtTime(0, a.currentTime, 0.02); lv[0].stop(a.currentTime + 0.12); delete live[p]; }
  if (rec) {
    let s = (t - rec.t0) / spb() + rec.base, e = (heardAt(ts) - rec.t0) / spb() + rec.base; if (e <= rec.base) return;
    if (s < rec.base) s = rec.base - s < 0.25 ? rec.base : s;                 // a note hit a touch early on the first beat belongs to it
    if (s < rec.base) return;
    if (S.quant) { const len = e - s; s = snap(s); e = s + Math.max(gstep(), snap(len)); }      // only when asked: start and length to the grid
    if (!rec.marked) { mark(); rec.marked = true; }
    const n = { id: nextId++, s, e: Math.max(e, s + MINLEN), p, w: '' }; S.notes.push(n); cur = Math.max(cur, n.e); changed(); reveal(n);
  }
}
function toggleRec() {                               // record what is played, in time, starting at the bar after the cursor
  const a = audioCtx();
  if (rec) { clearInterval(metro); rec = null; $('recLabel').textContent = 'Record'; hidePlayhead(); $('countdown').classList.add('hidden'); flash('Recording stopped.'); return render(); }
  stopNotes(); $('audio').pause();
  const k = spb(), start = a.currentTime + 0.1, base = Math.ceil(cur / 4 - 1e-6) * 4; rec = { t0: start + 3 * k, base };
  $('recLabel').textContent = 'Stop'; flash('3, 2, 1, then play. Press R or Stop when you are done.'); render();
  let i = 0; const run = () => { while (start + i * k < a.currentTime + 0.3) { tick(start + i * k, i % 4 === 3); i++; } }; run(); metro = setInterval(run, 100);
  const cd = $('countdown'), show = () => {                 // 3, 2, 1 on the beat, then the playhead runs
    if (!rec) return; const left = (rec.t0 - a.currentTime) / spb(), b = rec.base + (a.currentTime - rec.t0) / spb();
    if (left > 0) { cd.textContent = Math.min(3, Math.ceil(left)); cd.classList.remove('hidden'); } else { cd.classList.add('hidden'); showPlayhead(b); }
    requestAnimationFrame(show);
  }; show();
}
function litKey(p, on) {
  const l = $('labels').querySelector(`[data-p="${p}"]`); if (!l) return; l.style.background = on ? 'var(--c-sel)' : ''; l.style.color = on ? 'var(--c-on-note)' : ''; if (on && !l.textContent) l.textContent = name(p); else if (!on) l.textContent = l.dataset.t;
  const vy = TOP + y(p) - roll.scrollTop; if (on && (vy < TOP || vy > roll.clientHeight - RH)) roll.scrollTop = Math.max(0, y(p) - roll.clientHeight / 2 + TOP);
}
function reveal(n) {
  const vx = LW + x(n.e) - roll.scrollLeft; if (vx > roll.clientWidth - 40) roll.scrollLeft = x(n.e) - roll.clientWidth + LW + 200; else if (LW + x(n.s) - roll.scrollLeft < LW) roll.scrollLeft = Math.max(0, x(n.s) - 60);
  const vy = TOP + y(n.p) - roll.scrollTop; if (vy < TOP || vy > roll.clientHeight - RH) roll.scrollTop = Math.max(0, y(n.p) - roll.clientHeight / 2 + TOP);
}
const KB = { a: 57, w: 58, s: 59, d: 60, e: 61, f: 62, t: 63, g: 64, h: 65, y: 66, j: 67, u: 68, k: 69 }, keyDown = {};
const typing = () => ['TEXTAREA', 'INPUT', 'SELECT'].includes(document.activeElement.tagName);

// ---------------------------------------------------------------- mouse editing: drag a note (or the selection) to move, its right edge to resize, empty space for a box selection
let drag = null, lastDown = { id: 0, t: 0, x: 0, y: 0 };
const find = id => S.notes.find(n => n.id === id);
const lanePos = ev => { const r = lane.getBoundingClientRect(); return [ev.clientX - r.left, ev.clientY - r.top]; };
lane.addEventListener('pointerdown', ev => {
  if (ev.button !== 0 || editing) return; closePops();
  const [px, py] = lanePos(ev), tgt = ev.target.closest('.note'), now = performance.now(), g = gstep(), id = tgt ? +tgt.dataset.id : 'bg';
  const twice = lastDown.id === id && now - lastDown.t < 400 && Math.abs(px - lastDown.x) < 6 && Math.abs(py - lastDown.y) < 6;
  lastDown = { id, t: twice ? 0 : now, x: px, y: py }; lane.setPointerCapture(ev.pointerId);
  if (tgt) {
    const n = find(id);
    if (twice) { sel = new Set([id]); drag = { kind: 'edit', n }; return; }
    if (ev.shiftKey) { if (sel.has(id)) sel.delete(id); else sel.add(id); return render(); }
    if (!sel.has(id)) sel = new Set([id]); blip(n.p);
    const b = tgt.getBoundingClientRect(), edge = ev.clientX > b.right - Math.min(12, b.width / 3);
    drag = { kind: edge ? 'size' : 'move', px, py, anchor: n, orig: picked().map(m => ({ n: m, s: m.s, e: m.e, p: m.p })), before: JSON.stringify(S.notes), moved: false };
  } else drag = { kind: 'marq', x0: px, y0: py, x1: px, y1: py, keep: ev.shiftKey ? new Set(sel) : new Set(), moved: false };
  render();
});
let lastMove = null, autoT = null;
function autoScroll() {                              // while dragging near an edge of the roll, scroll that way and keep the drag going
  autoT = null; if (!drag || !lastMove || drag.kind === 'edit') return;
  const r = roll.getBoundingClientRect(), m = 36, sp = d => Math.ceil(Math.min(1, d / m) * 22);
  const dx = lastMove.clientX > r.right - m ? sp(lastMove.clientX - (r.right - m)) : lastMove.clientX < r.left + LW + m ? -sp(r.left + LW + m - lastMove.clientX) : 0;
  const dy = lastMove.clientY > r.bottom - m ? sp(lastMove.clientY - (r.bottom - m)) : lastMove.clientY < r.top + TOP + m ? -sp(r.top + TOP + m - lastMove.clientY) : 0;
  if (!dx && !dy) return; const x0 = roll.scrollLeft, y0 = roll.scrollTop; roll.scrollLeft += dx; roll.scrollTop += dy;
  if (roll.scrollLeft !== x0 || roll.scrollTop !== y0 || dx > 0) dragMove(lastMove);
  autoT = requestAnimationFrame(autoScroll);
}
lane.addEventListener('pointermove', ev => { if (!drag) return; lastMove = { clientX: ev.clientX, clientY: ev.clientY, altKey: ev.altKey }; dragMove(lastMove); if (!autoT) autoT = requestAnimationFrame(autoScroll); });
function dragMove(ev) {
  if (!drag || drag.kind === 'edit') return; const [px, py] = lanePos(ev), free = ev.altKey, g = gstep();
  if (drag.kind === 'marq') {
    drag.x1 = px; drag.y1 = py; if (Math.abs(px - drag.x0) > 4 || Math.abs(py - drag.y0) > 4) drag.moved = true; if (!drag.moved) return;
    const xa = Math.min(drag.x0, px) / BW, xb = Math.max(drag.x0, px) / BW, ya = Math.min(drag.y0, py), yb = Math.max(drag.y0, py);
    sel = new Set(drag.keep); S.notes.forEach(n => { if (n.s < xb && n.e > xa && y(n.p) < yb && y(n.p) + RH > ya) sel.add(n.id); }); return render();
  }
  if (!drag.moved && Math.abs(px - drag.px) < 4 && Math.abs(py - drag.py) < 4) return; drag.moved = true;
  const d = (px - drag.px) / BW;
  if (drag.kind === 'size') drag.orig.forEach(o => { o.n.e = Math.max(o.s + (free ? MINLEN : Math.min(g, o.e - o.s)), snap(o.e + d, free)); });
  else {
    const ds = Math.max(snap(d, free), -Math.min(...drag.orig.map(o => o.s))), dp = -Math.round((py - drag.py) / RH), was = drag.anchor.p;
    drag.orig.forEach(o => { o.n.s = o.s + ds; o.n.e = o.e + ds; o.n.p = clamp(o.p + dp, 24, 108); });
    if (drag.anchor.p !== was) blip(drag.anchor.p);
  }
  render();
}
const dragEnd = ev => {
  if (!drag) return; const d = drag; drag = null; lastMove = null;
  if (d.kind === 'edit') return edit(d.n.id);
  if (d.kind === 'marq') {
    if (d.moved || ev.type !== 'pointerup') return render();
    if (ev.shiftKey) { sel = new Set(d.keep); return render(); }
    const g = gstep(), p = hi - Math.floor(d.y0 / RH), s0 = Math.max(0, ev.altKey ? d.x0 / BW : Math.floor(d.x0 / BW / g + 1e-6) * g);      // a plain click on empty grid adds a note
    mark(); const n = { id: nextId++, s: s0, e: s0 + S.len, p, w: '' }; S.notes.push(n); sel = new Set([n.id]); cur = n.e; blip(p);
    lastDown = { id: n.id, t: performance.now(), x: d.x0, y: d.y0 }; return changed();            // a second click right away opens its word
  }
  if (d.moved) { if (d.before) { undo.push(d.before); redo = []; } if (d.kind === 'size' && d.orig.length === 1) cur = Math.max(cur, d.anchor.e); changed(); } else render();
};
lane.addEventListener('contextmenu', ev => {          // right-click removes the note (or the whole selection if it is part of one)
  ev.preventDefault(); const t = ev.target.closest('.note'); if (!t || editing) return; const id = +t.dataset.id;
  mark(); if (sel.has(id) && sel.size > 1) removeSel(); else { S.notes = S.notes.filter(n => n.id !== id); sel.delete(id); } changed(false);
});
lane.addEventListener('pointerup', dragEnd); lane.addEventListener('pointercancel', dragEnd);

// ---------------------------------------------------------------- words on notes
let editing = null;
function edit(id) {
  const n = find(id), d = lane.querySelector(`.note[data-id="${id}"]`); if (!n || !d) return; sel = new Set([id]); reveal(n);
  const inp = el('input', 'absolute z-10 rounded-md border-2 border-[var(--c-sel)] bg-surface px-2 font-[family-name:var(--font-lyric)] text-[15px] font-semibold text-ink outline-none');
  inp.style.left = d.style.left; inp.style.top = d.style.top; inp.style.height = d.style.height; inp.style.width = Math.max(110, parseFloat(d.style.width)) + 'px';
  inp.value = (n.w || '').replace(/ /g, '\u00A0'); inp.spellcheck = false; inp.autocapitalize = 'off'; lane.appendChild(inp); editing = inp; inp.focus(); inp.select();
  let done = false;
  const commit = go => {
    if (done) return; done = true; editing = null;
    const toks = inp.value.split(/[ \t\n]+/).map(t => t.replace(/\u00A0/g, ' ').trim()).filter(Boolean), ns = byTime().filter(m => m._v === n._v), i0 = ns.indexOf(n), before = JSON.stringify(S.notes); let i = i0;
    if (!toks.length) n.w = '';
    for (const t of toks) {                                     // "word__" = the word, then two held notes; several words fill the notes after this one
      const holds = (t.match(/[_~]+$/) || [''])[0].length, w = t.replace(/[_~]+$/, '');
      if (w && ns[i]) ns[i++].w = w; else if (!w && ns[i]) { ns[i++].w = HOLD; continue; }
      for (let k = 0; k < holds && ns[i]; k++) ns[i++].w = HOLD;
    }
    if (before !== JSON.stringify(S.notes)) { undo.push(before); redo = []; }
    inp.remove(); const nxt = ns[Math.max(i, i0 + 1)], prv = ns[i0 - 1];
    changed(false); if (go === 1 && nxt) edit(nxt.id); else if (go === -1 && prv) edit(prv.id);
  };
  inp.addEventListener('keydown', e => {
    e.stopPropagation();
    if (e.key === 'Enter') { e.preventDefault(); commit(0); }
    else if (e.key === 'Tab') { e.preventDefault(); commit(e.shiftKey ? -1 : 1); }
    else if (e.key === ' ' && e.shiftKey) { e.preventDefault(); inp.setRangeText('\u00A0', inp.selectionStart, inp.selectionEnd, 'end'); }      // Shift + Space: a space inside this note's words
    else if (e.key === ' ' && inp.selectionStart === inp.value.length) { e.preventDefault(); commit(1); }
    else if (e.key === 'Escape') { done = true; editing = null; inp.remove(); render(); }
  });
  inp.addEventListener('blur', () => commit(0));
  inp.addEventListener('pointerdown', e => e.stopPropagation());
}

// ---------------------------------------------------------------- keyboard
function copySel() { const ns = picked().sort((a, b) => a.s - b.s); if (!ns.length) return false; const s0 = ns[0].s; clip = ns.map(n => ({ ds: n.s - s0, len: n.e - n.s, p: n.p, w: n.w, br: !!n.br, v: n.v || '' })); return true; }
function removeSel() { S.notes = S.notes.filter(n => !sel.has(n.id)); sel.clear(); }
function pasteAt(b) {
  if (!clip.length) return; mark(); sel = new Set();
  clip.forEach(c => { const n = { id: nextId++, s: b + c.ds, e: b + c.ds + c.len, p: c.p, w: c.w, br: c.br, v: c.v }; S.notes.push(n); sel.add(n.id); });
  cur = b + Math.max(...clip.map(c => c.ds + c.len)); changed(); reveal(picked().sort((a, c) => c.e - a.e)[0]);
}
addEventListener('keydown', e => {
  if (typing()) return; const k = e.key.toLowerCase(), mod = e.metaKey || e.ctrlKey, st = e.altKey ? gstep() / 4 : gstep(), ps = picked().sort((a, b) => a.s - b.s);
  if (mod && k === 'z') { e.preventDefault(); return e.shiftKey ? restore(redo, undo) : restore(undo, redo); }
  if (mod && k === 'enter') { e.preventDefault(); return sing(); }
  if (mod && k === 'a') { e.preventDefault(); sel = new Set(S.notes.map(n => n.id)); return render(); }
  if (mod && k === 'c') { if (copySel()) { e.preventDefault(); flash(`Copied ${clip.length} ${clip.length === 1 ? 'note' : 'notes'}. Paste goes in at the dashed cursor.`); } return; }
  if (mod && k === 'x') { if (copySel()) { e.preventDefault(); mark(); removeSel(); changed(false); } return; }
  if (mod && k === 'v') { e.preventDefault(); return pasteAt(cur); }
  if (mod && k === 'd') { e.preventDefault(); if (copySel()) pasteAt(Math.max(...ps.map(n => n.e))); return; }
  if (mod) return;
  if (k === ' ') { e.preventDefault(); return playNotes(); }
  if (k === 'r') return toggleRec();
  if (k === 'm') { S.metro = !S.metro; save(); return render(); }
  if (k === 'o') { S.loop = !S.loop; save(); return render(); }
  if (k === 'escape') { closePops(); sel.clear(); return render(); }
  if (k === 'z' || k === 'x') { kbOct = clamp(kbOct + (k === 'x' ? 1 : -1), -2, 2); return flash(`Computer keys now start at ${name(57 + 12 * kbOct)}.`); }
  if (k === 'l' && ps.length) { mark(); ps[0].br = !ps[0].br; return changed(false); }
  if (KB[k]) { if (!e.repeat && !e.altKey) { keyDown[k] = KB[k] + 12 * kbOct; noteOn(keyDown[k], e.timeStamp); } return; }
  const before = JSON.stringify(S.notes); let hit = true;
  if (!ps.length) {
    if (k === 'arrowleft') cur = Math.max(0, cur - st); else if (k === 'arrowright') cur += st;
    else if (k === 'backspace' || k === 'delete') { const n = S.notes.find(m => Math.abs(m.e - cur) < 1e-6); if (n) { S.notes.splice(S.notes.indexOf(n), 1); cur = n.s; } }
    else hit = false;
  }
  else if (k === 'enter') { e.preventDefault(); return edit(ps[0].id); }
  else if (k === 'arrowup' || k === 'arrowdown') { const d = (k === 'arrowup' ? 1 : -1) * (e.shiftKey ? 12 : 1); ps.forEach(n => { n.p = clamp(n.p + d, 24, 108); }); blip(ps[0].p); }
  else if (k === 'arrowleft' && e.shiftKey) ps.forEach(n => { n.e = Math.max(n.s + Math.min(st, n.e - n.s), n.e - st); });
  else if (k === 'arrowright' && e.shiftKey) ps.forEach(n => { n.e += st; });
  else if (k === 'arrowleft') { const d = Math.min(st, ps[0].s); ps.forEach(n => { n.s -= d; n.e -= d; }); }
  else if (k === 'arrowright') ps.forEach(n => { n.s += st; n.e += st; });
  else if (k === 'delete' || k === 'backspace') removeSel();
  else if (k === 'tab') { const ns = byTime(), nx = e.shiftKey ? ns[ns.indexOf(ps[0]) - 1] : ns[ns.indexOf(ps[ps.length - 1]) + 1]; if (nx) { sel = new Set([nx.id]); reveal(nx); } }
  else hit = false;
  if (hit) { e.preventDefault(); if (before !== JSON.stringify(S.notes)) { undo.push(before); redo = []; changed(); } else render(); }
});
addEventListener('keyup', e => { const k = e.key.toLowerCase(); if (keyDown[k] != null) { noteOff(keyDown[k], e.timeStamp); delete keyDown[k]; } });

// ---------------------------------------------------------------- MIDI keyboard and files
let midiNames = [], midiT = null;
function midiChip(text, tone_) { const c = $('midiChip'); c.textContent = text; c.className = 'ml-2 shrink-0 rounded-md border px-2 py-0.5 not-italic ' + (tone_ === 'ok' ? 'border-teal text-teal' : tone_ === 'bad' ? 'border-danger text-danger' : 'border-line-strong text-muted hover:bg-raise'); }
function midiIdle() { midiChip(midiNames.length ? 'MIDI: ' + midiNames.join(', ') : 'MIDI: no keyboard found', midiNames.length ? 'ok' : ''); }
async function connectMidi() {
  const st = $('midiState'), say = (t, tone_) => { st.textContent = t; midiChip(tone_ === 'bad' ? (window.isSecureContext ? 'MIDI blocked here' : 'MIDI needs localhost') : 'MIDI: click to connect', tone_); };
  if (!window.isSecureContext) return say(`Browsers only allow MIDI on a localhost address. You opened ${location.host}; on the computer the keyboard is plugged into, open http://localhost:${location.port || 8766} instead.`, 'bad');
  if (!navigator.requestMIDIAccess) return say('This browser has no MIDI support. Chrome and Edge have it.', 'bad');
  let m; try { m = await navigator.requestMIDIAccess(); } catch (e) { return say('This browser does not allow MIDI on this page. Open this page in Chrome or Edge on localhost and allow MIDI when it asks.', 'bad'); }
  const hook = () => {
    const ins = [...m.inputs.values()].filter(i => i.state === 'connected'); midiNames = ins.map(i => i.name);
    ins.forEach(i => {
      i.onmidimessage = ev => {
        const [s0, p, v] = ev.data, c = s0 & 0xf0; if (c !== 0x90 && c !== 0x80) return;
        if (ac && ac.state !== 'running') ac.resume();
        if (c === 0x90 && v > 0) { noteOn(p, ev.timeStamp); midiChip('MIDI: ' + name(p) + (ac && ac.state !== 'running' ? ' (click the page once for sound)' : ''), 'ok'); clearTimeout(midiT); midiT = setTimeout(midiIdle, 1500); } else noteOff(p, ev.timeStamp);
      };
      if (i.connection !== 'open') i.open().catch(() => {});
    });
    st.textContent = ins.length ? 'Connected: ' + midiNames.join(', ') : 'No MIDI keyboard found. Plug one in and it will appear here.'; midiIdle();
  };
  hook(); m.onstatechange = hook;
}
$('midiChip').onclick = connectMidi;
$('midiBtn').onclick = connectMidi;
if (navigator.permissions && navigator.requestMIDIAccess) navigator.permissions.query({ name: 'midi' }).then(st => { if (st.state === 'granted') connectMidi(); }).catch(() => {});
$('openMidi').onclick = () => $('file').click();
$('file').onchange = async e => {
  const f = e.target.files[0]; if (!f) return;
  try {
    const got = parseMidi(new Uint8Array(await f.arrayBuffer())); if (!got.notes.length) throw new Error('there are no notes in it');
    mark(); if (got.bpm) S.bpm = Math.round(got.bpm); const k = spb(), s0 = got.notes[0].s;
    S.notes = got.notes.map(n => ({ id: nextId++, s: snap((n.s - s0) / k), e: Math.max(snap((n.s - s0) / k) + gstep(), snap((n.e - s0) / k)), p: n.p, w: '' })); sel.clear(); cur = endBeat(); changed();
    flash(`Opened ${f.name}: ${S.notes.length} notes.`);
  } catch (err) { flash('Could not read this MIDI file: ' + err.message, true); }
  e.target.value = '';
};
function parseMidi(b) {
  let i = 0; const u32 = () => (b[i++] << 24 | b[i++] << 16 | b[i++] << 8 | b[i++]) >>> 0, u16 = () => b[i++] << 8 | b[i++], str = n => String.fromCharCode(...b.slice(i, i += n));
  const vlq = () => { let d = 0, c; do { c = b[i++]; d = d << 7 | c & 127; } while (c & 128); return d; };
  if (str(4) !== 'MThd') throw new Error('it is not a MIDI file'); u32(); u16(); const ntr = u16(), div = u16(); if (div & 0x8000) throw new Error('SMPTE timing is not supported');
  const ev = [], tempo = [];
  for (let t = 0; t < ntr; t++) {
    if (str(4) !== 'MTrk') throw new Error('a track is damaged'); const end = u32() + i; let tk = 0, run = 0; const on = {};
    while (i < end) {
      tk += vlq(); let st = b[i]; if (st & 128) { i++; if (st < 0xf0) run = st; } else st = run;
      if (st === 0xff) { const ty = b[i++], l = vlq(); if (ty === 0x51) tempo.push([tk, b[i] << 16 | b[i + 1] << 8 | b[i + 2]]); i += l; }
      else if (st === 0xf0 || st === 0xf7) { i += vlq(); }
      else { const c0 = st & 0xf0, d1 = b[i++], d2 = (c0 === 0xc0 || c0 === 0xd0) ? 0 : b[i++];
        if (c0 === 0x90 && d2 > 0) on[d1] = tk; else if ((c0 === 0x80 || c0 === 0x90) && on[d1] !== undefined) { ev.push([on[d1], tk, d1]); delete on[d1]; } }
    }
    i = end;
  }
  tempo.sort((a, c) => a[0] - c[0]); if (!tempo.length || tempo[0][0] > 0) tempo.unshift([0, 500000]);
  const sec = tk => { let s = 0; for (let k = 0; k < tempo.length; k++) { const a = tempo[k][0], z = k + 1 < tempo.length ? Math.min(tempo[k + 1][0], tk) : tk; if (z > a) s += (z - a) * tempo[k][1] / 1e6 / div; if (k + 1 < tempo.length && tempo[k + 1][0] >= tk) break; } return s; };
  const notes = ev.map(([a, z, p]) => ({ s: sec(a), e: sec(z), p })).sort((m, n) => m.s - n.s || n.p - m.p).filter((n, k, arr) => !k || n.s - arr[k - 1].s > 0.02);
  return { notes, bpm: 6e7 / tempo[0][1] };
}

// ---------------------------------------------------------------- singing and takes
let flashT = null;
function flash(msg, bad) { const s = $('status'); s.textContent = msg; s.className = 'ml-4 text-[13px] ' + (bad ? 'text-danger' : 'text-muted'); clearTimeout(flashT); if (!bad) flashT = setTimeout(() => { if (!busy) s.textContent = ''; }, 6000); }
const lineLang = l => /[\u0900-\u097F]/.test(l.words.map(w => w.w).join('')) ? (S.lang === 'hi' ? 'hi' : 'ne') : 'en';      // the script says the language; Settings picks Nepali or Hindi
const contentKey = () => JSON.stringify([S.bpm, S.lang, S.fit, byTime().map(n => [n.s, n.e, n.p, n.w, !!n.br, vidOf(n)])]);
async function sing() {
  const { lines, probs, unassigned } = analyse(); if (busy || !S.notes.length) return;
  if (unassigned || probs.length) { if ($('singPop').classList.contains('hidden')) singPanel('sing'); return; }      // the panel says what is missing
  const key = contentKey(), k = spb(), seed = 2 + takes.filter(t => t.request.key === key).length;
  busy = true; render(); $('singLabel').textContent = 'Singing'; flash('Sending');
  const body = { notes: byTime().map(n => [+(n.s * k).toFixed(4), +(n.e * k).toFixed(4), n.p]), lines: lines.map(l => l.words),
    parts: lines.map(l => { let i = 0; return l.words.map(w => [w.w, l.notes.slice(i, i += w.n).map(n => [+(n.s * k).toFixed(4), +(n.e * k).toFixed(4), n.p])]); }), part_voices: lines.map(l => l.singer), part_langs: lines.map(lineLang), lang: S.lang === 'hi' ? 'hi' : 'ne', fit_octave: S.fit, seed, project: pid,
    key, editor: { bpm: S.bpm, notes: byTime().map(({ s, e, p, w, br, v }) => ({ s, e, p, w, br: !!br, v: v || '' })) } };
  try {
    const r = await fetch('/api/sing', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }), d = await r.json();
    if (!r.ok) throw new Error(d.error || 'The server refused the request.');
    const t0 = Date.now();
    for (;;) {
      await new Promise(res => setTimeout(res, 1000)); let j;
      try { j = await (await fetch('/api/job/' + d.id)).json(); } catch (e) { continue; }
      const el_ = Math.round((Date.now() - t0) / 1000), mm = `${Math.floor(el_ / 60)}:${String(el_ % 60).padStart(2, '0')}`;
      if (j.state === 'failed') throw new Error(j.msg);
      flash(j.msg === 'Loading the singer' ? `Loading the singer, about a minute and a half the first time (${mm})` : `${j.msg} (${mm})`);
      if (j.state === 'done') { await loadTakes(d.id); flash(`Sung in ${mm}.`); playTake(); break; }
    }
  } catch (err) { flash(err.message, true); }
  busy = false; $('singLabel').textContent = 'Sing'; render();
}
async function loadTakes(pick) {
  try { takes = await (await fetch('/api/takes?project=' + pid)).json(); } catch (e) { takes = []; }
  curTake = pick || (curTake && takes.some(t => t.id === curTake) ? curTake : takes[0] && takes[0].id) || null; setSrc(); renderTakes();
}
function setSrc() { const t = takes.find(q => q.id === curTake), au = $('audio'); if (t) { if (!au.src.endsWith(t.v1)) au.src = t.v1; } else au.removeAttribute('src'); }
function pickTake(id) { if (id === curTake) return; $('audio').pause(); hidePlayhead(); curTake = id; setSrc(); renderTakes(); }
const TRI = 'M7 4.5v15a1 1 0 0 0 1.5.86l12.5-7.5a1 1 0 0 0 0-1.72L8.5 3.64A1 1 0 0 0 7 4.5z', BARS = 'M7 5h3.5v14H7zM13.5 5H17v14h-3.5z';
const takeLen = t => { const ns = t.request.notes || []; return ns.length ? Math.max(...ns.map(n => n[1])) - Math.min(...ns.map(n => n[0])) + LEAD + 1 : 0; };
function renderTakes() {
  const box = $('takeList'); box.replaceChildren();
  if (!takes.length) { box.appendChild(el('div', 'px-5 py-3 text-[13px] leading-relaxed text-muted', 'Nothing sung yet. Add notes and words, then press Sing.')); return; }
  takes.forEach((t, i) => {
    const on = t.id === curTake, words = (t.request.lines || []).map(l => l.map(w => w.w).filter(w => w !== HOLD).join(' ')).join(' / '), no = String(takes.length - i).padStart(2, '0');
    const row = el('div', 'relative flex cursor-pointer gap-3 px-5 ' + (on ? 'bg-raise py-3' : 'py-2.5 hover:bg-raise/50'));
    const btn = el('button', 'flex h-[22px] w-4 shrink-0 items-center justify-center ' + (on ? 'text-teal' : 'text-dim hover:text-ink')); btn.title = 'Play this take';
    btn.innerHTML = `<svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor"><path d="${TRI}"/></svg>`; if (on) btn.firstElementChild.id = 'takeIcon';
    const mid = el('div', 'min-w-0 flex-1'); mid.appendChild(el('div', 'text-[14px] font-medium leading-[22px] text-ink', 'Take ' + no));
    const tm = el('span', 'shrink-0 text-[13px] leading-[22px] tabular-nums text-muted', fmt(takeLen(t))); if (on) { tm.id = 'takeTime'; tm.dataset.len = takeLen(t); }
    if (on) {
      mid.appendChild(el('div', 'mt-0.5 truncate font-[family-name:var(--font-lyric)] text-[13px] leading-snug text-muted', words));
      const acts = el('div', 'mt-1.5 flex gap-4 text-[12.5px] text-dim'), ld = el('button', 'hover:text-ink', 'Load'), dl = el('a', 'hover:text-ink', 'Download');
      ld.title = "Put this take's notes and words back in the editor"; ld.onclick = e => { e.stopPropagation(); loadTakeNotes(t); }; dl.href = t.v1; dl.download = `singer-flash-${t.id}.wav`; dl.onclick = e => e.stopPropagation();
      acts.append(ld, dl); mid.appendChild(acts);
      const bar = el('div', 'absolute bottom-0 left-0 right-0 h-[3px] cursor-pointer'), fill = el('div', 'h-full w-0 bg-teal'); fill.id = 'takeFill'; bar.appendChild(fill); bar.title = 'Click to jump';
      bar.onclick = e => { e.stopPropagation(); const au = $('audio'), r = bar.getBoundingClientRect(); if (isFinite(au.duration)) au.currentTime = au.duration * (e.clientX - r.left) / r.width; timeText(); };
      row.appendChild(bar);
    }
    row.append(btn, mid, tm);
    btn.onclick = e => { e.stopPropagation(); pickTake(t.id); playTake(); }; row.onclick = () => pickTake(t.id); box.appendChild(row);
  });
  timeText(); setIcons();
}
function loadTakeNotes(t) {
  if (!t.request.editor) return flash('This take has no saved notes.', true);
  mark(); S.bpm = t.request.editor.bpm; S.notes = t.request.editor.notes.map(n => Object.assign({ id: nextId++ }, n)); sel.clear(); cur = endBeat(); changed(false); flash('Notes and words loaded from this take.');
}
const fmt = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
function timeText() {
  const au = $('audio'), tt = $('takeTime'), f = $('takeFill'); if (!tt) return; const d = isFinite(au.duration) ? au.duration : +tt.dataset.len || 0, at = au.currentTime || 0, mid = at > 0.05 && at < d - 0.05;
  tt.textContent = mid ? `${fmt(at)} / ${fmt(d)}` : fmt(d); if (f) f.style.width = (d && mid ? 100 * at / d : 0) + '%';
}
function playTake() { const au = $('audio'); if (!curTake) return; stopNotes(); if (au.paused) { if (au.ended || au.currentTime >= au.duration - 0.05) au.currentTime = 0; au.play(); } else au.pause(); }
(() => {
  const au = $('audio');
  au.addEventListener('timeupdate', timeText); au.addEventListener('loadedmetadata', timeText);
  au.addEventListener('play', () => { setIcons(); frame(); }); ['pause', 'ended'].forEach(e => au.addEventListener(e, () => { setIcons(); hidePlayhead(); }));
})();

// ---------------------------------------------------------------- toolbar, pop-ups, settings
function closePops(except) { ['bpmPop', 'settingsPop', 'projPop', 'singPop'].forEach(p => { if (p !== except) $(p).classList.add('hidden'); }); }
$('bpmBtn').onclick = e => { e.stopPropagation(); closePops('bpmPop'); $('bpmPop').classList.toggle('hidden'); $('bpm').value = S.bpm; if (!$('bpmPop').classList.contains('hidden')) $('bpm').select(); };
$('settingsBtn').onclick = e => { e.stopPropagation(); closePops('settingsPop'); $('settingsPop').classList.toggle('hidden'); };
['bpmPop', 'settingsPop', 'projPop', 'singPop'].forEach(p => $(p).addEventListener('pointerdown', e => e.stopPropagation()));
addEventListener('pointerdown', e => { if (!e.target.closest('#bpmBtn, #settingsBtn, #projBtn, #sing, #singersBtn')) closePops(); });
const setBpm = v => { v = Math.max(40, Math.min(220, Math.round(+v) || S.bpm)); S.bpm = v; $('bpm').value = v; save(); render(); };
$('bpm').onchange = () => setBpm($('bpm').value); $('bpm').onkeydown = e => { if (e.key === 'Enter') { setBpm($('bpm').value); closePops(); } };
[72, 90, 100, 112, 120, 128, 140].forEach(v => { const b = el('button', 'rounded-full border border-line-strong px-3 py-1 text-sm text-muted hover:bg-raise', v); b.onclick = () => setBpm(v); $('bpmPresets').appendChild(b); });
$('loop').onclick = () => { S.loop = !S.loop; save(); render(); }; $('metro').onclick = () => { S.metro = !S.metro; save(); render(); };
$('play').onclick = playNotes; $('rec').onclick = toggleRec;
const bind = (id, key, cast = v => v, prop = 'value') => { $(id)[prop] = S[key]; $(id).onchange = () => { S[key] = cast($(id)[prop]); save(); render(); }; };
function bindSettings() { if (S.lang !== 'hi') S.lang = 'ne'; bind('lang', 'lang'); bind('len', 'len', Number); bind('fitoct', 'fit', Boolean, 'checked'); bind('snap', 'quant', Boolean, 'checked'); bind('gridSel', 'grid', Number); $('len').value = String(S.len); $('gridSel').value = String(gstep()); }
$('down8').onclick = () => { mark(); S.notes.forEach(n => n.p -= 12); changed(false); }; $('up8').onclick = () => { mark(); S.notes.forEach(n => n.p += 12); changed(false); };
$('clear').onclick = () => { if (!S.notes.length) return; mark(); S.notes = []; sel.clear(); cur = endBeat(); changed(false); flash('Cleared. Cmd or Ctrl + Z brings it back.'); };

// ---------------------------------------------------------------- singers (the panel under Sing)
let voiceInfo = [], voiceFile = null;
async function loadVoices() { try { voiceInfo = await (await fetch('/api/voices')).json(); } catch (e) { voiceInfo = []; } voicesOk = voiceInfo.map(v => v.id); renderVoices(); }
function assign(ns, id) { if (!ns.length) return; mark(); ns.forEach(n => { n.v = id; }); changed(false); }
function renderVoices() {
  const box = $('voiceList'), au = $('voiceAudio'); box.replaceChildren();
  const un = S.notes.filter(n => !vidOf(n)), ps = picked(), head = $('voiceHead');
  head.textContent = !voiceInfo.length ? 'There are no singers yet. Add a voice clip with New voice, then give your notes to it.' : !S.notes.length ? 'Add some notes first.' : un.length ? `${un.length} ${un.length === 1 ? 'note has' : 'notes have'} no singer yet. Click a singer to give ${un.length === 1 ? 'it' : 'them'} to that singer.`
    : 'Every note has a singer. To change some, select the notes and use the Singer menu in the toolbar' + (ps.length ? `, or click a singer here to give the ${ps.length} selected to them.` : '.');
  head.className = 'mt-2 text-[13px] leading-relaxed ' + (un.length ? 'text-danger' : 'text-muted');
  voiceInfo.forEach(v => {
    const cnt = S.notes.filter(n => vidOf(n) === v.id).length, row = el('div', 'flex cursor-pointer items-center gap-3 rounded-xl px-3 py-2 hover:bg-raise');
    const dot = el('span', 'h-3 w-3 shrink-0 rounded-[4px]'); dot.style.background = `var(--c-n${vcol(v.id)})`;
    const nm = el('div', 'min-w-0 flex-1'); nm.append(el('div', 'truncate text-ink', vname(v.id)), el('div', 'text-[12px] text-dim', (cnt ? cnt + (cnt === 1 ? ' note' : ' notes') : 'No notes') + (v.secs ? '  ·  ' + v.secs + ' s clip' : '') + (v.own ? '' : '  ·  built in')));
    const playing_ = !au.paused && au.dataset.id === v.id, pl = el('button', 'flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-line-strong text-muted hover:text-ink'); pl.title = 'Hear the reference clip';
    pl.innerHTML = `<svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><path d="${playing_ ? BARS : TRI}"/></svg>`;
    pl.onclick = e => { e.stopPropagation(); if (playing_) au.pause(); else { $('audio').pause(); stopNotes(); au.src = v.url; au.dataset.id = v.id; au.play(); } };
    row.append(dot, nm, pl);
    if (v.own) {
      const del = el('button', 'flex h-7 w-7 shrink-0 items-center justify-center rounded-full text-dim hover:text-danger'); del.title = 'Delete this voice';
      del.innerHTML = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 12a1 1 0 0 0 1 1h8a1 1 0 0 0 1-1l1-12M9 7V4h6v3"/></svg>';
      del.onclick = async e => { e.stopPropagation(); if (!confirm(`Delete the voice "${v.name}"? Its clip is removed from this computer, and notes it sings will need a new singer.`)) return; au.pause(); await post('/api/voices/' + v.id + '/delete', {}); await loadVoices(); render(); };
      row.appendChild(del);
    }
    row.title = un.length ? 'Give the notes without a singer to this one' : ps.length ? 'Give the selected notes to this singer' : '';
    row.onclick = () => assign(un.length ? un : ps, v.id); box.appendChild(row);
  });
}
$('noteSinger').onchange = () => { const v = $('noteSinger').value; if (v) assign(picked(), v === '-' ? '' : v); else render(); };
['play', 'pause', 'ended'].forEach(e => $('voiceAudio').addEventListener(e, renderVoices));
function voiceForm(show) { $('voiceForm').classList.toggle('hidden', !show); $('voiceNew').classList.toggle('hidden', show); if (show) { voiceFile = null; $('voiceName').value = ''; $('voiceFileName').textContent = 'No file chosen'; $('voiceMsg').classList.add('hidden'); $('voiceSave').disabled = true; $('voiceSave').textContent = 'Save voice'; $('voiceName').focus(); } }
$('voiceNew').onclick = () => voiceForm(true); $('voiceCancel').onclick = () => voiceForm(false); $('voicePick').onclick = () => $('voiceFile').click();
$('voiceFile').onchange = e => { voiceFile = e.target.files[0] || null; $('voiceFileName').textContent = voiceFile ? voiceFile.name : 'No file chosen'; $('voiceSave').disabled = !voiceFile; if (voiceFile && !$('voiceName').value) $('voiceName').value = voiceFile.name.replace(/\.[^.]+$/, ''); e.target.value = ''; };
$('voiceSave').onclick = async () => {
  if (!voiceFile) return; const msg = $('voiceMsg'), btn = $('voiceSave'); msg.classList.add('hidden'); btn.disabled = true; btn.textContent = 'Preparing';
  try {
    const ext = (voiceFile.name.match(/\.([^.]+)$/) || [, 'wav'])[1], r = await fetch(`/api/voices?name=${encodeURIComponent($('voiceName').value.trim() || 'My voice')}&ext=${encodeURIComponent(ext)}`, { method: 'POST', body: voiceFile }), d = await r.json();
    if (!r.ok) throw new Error(d.error || 'The voice could not be saved.');
    await loadVoices(); render(); voiceForm(false);
  } catch (err) { msg.textContent = err.message; msg.classList.remove('hidden'); btn.disabled = false; btn.textContent = 'Save voice'; }
};
function singPanel(from) {                           // one panel, opened under Sing or under Singers in the header
  const pop = $('singPop'), same = pop.dataset.from === from && !pop.classList.contains('hidden'); closePops(); if (same) return; pop.dataset.from = from;
  if (from === 'header') { pop.style.left = 'auto'; pop.style.right = '24px'; pop.style.top = '-4px'; } else { pop.style.right = 'auto'; pop.style.top = ''; pop.style.left = Math.max(8, $('sing').offsetLeft - 100) + 'px'; }
  pop.classList.remove('hidden'); voiceForm(false); loadVoices();
}
$('singersBtn').onclick = e => { e.stopPropagation(); singPanel('header'); };
$('sing').onclick = e => { e.stopPropagation(); if (!S.notes.length) return flash('Add some notes first.', true); $('voiceAudio').pause(); sing(); };      // sings at once; the panel only opens when something is missing
$('singGo').onclick = () => { closePops(); $('voiceAudio').pause(); sing(); };

// ---------------------------------------------------------------- projects
const post = (u, b) => fetch(u, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(b), keepalive: true }).then(r => r.json());
function pushProject() { clearTimeout(saveT); saveT = null; return pid ? post('/api/project/' + pid, { name: pname, state: S }).catch(() => {}) : Promise.resolve(); }
async function listProjects() { try { projects = await (await fetch('/api/projects')).json(); } catch (e) { projects = []; } renderProjects(); }
function renderProjects() {
  $('projLabel').textContent = pname; if (document.activeElement !== $('projName')) $('projName').value = pname;
  const box = $('projList'); box.replaceChildren();
  projects.forEach(p => {
    const on = p.id === pid, row = el('button', 'flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left ' + (on ? 'bg-raise' : 'hover:bg-raise'));
    const dot = el('span', 'h-2 w-2 shrink-0 rounded-full ' + (on ? 'bg-teal' : 'bg-transparent'));
    row.append(dot, el('span', 'min-w-0 flex-1 truncate text-[14px] text-ink', on ? pname : p.name), el('span', 'shrink-0 text-[13px] tabular-nums text-dim', p.takes + (p.takes === 1 ? ' take' : ' takes')));
    row.onclick = () => { closePops(); if (!on) openProject(p.id); }; box.appendChild(row);
  });
}
async function openProject(id) {
  if (busy) return flash('Wait for the singing to finish before switching projects.', true);
  if (saveT) await pushProject(); $('audio').pause(); stopNotes();
  let p; try { const r = await fetch('/api/project/' + id); if (!r.ok) throw 0; p = await r.json(); } catch (e) { return flash('Could not open that project.', true); }
  pid = id; pname = p.name || 'Untitled'; localStorage.sfProject = id; S = Object.assign(DEF(), p.state || {}); S.notes.forEach(n => { n.id = nextId++; });
  undo = []; redo = []; sel.clear(); cur = endBeat(); curTake = null; localStorage.singerFlash = JSON.stringify(S);
  bindSettings(); render(); roll.scrollLeft = 0; await loadTakes(); await listProjects();
}
async function newProject(name, state) {
  if (busy) return flash('Wait for the singing to finish first.', true);
  if (saveT) await pushProject();
  const r = await post('/api/projects', { name, state: state || Object.assign(DEF(), { lang: S.lang, bpm: S.bpm }) }); await openProject(r.id);
}
$('projBtn').onclick = e => { e.stopPropagation(); closePops('projPop'); $('projPop').classList.toggle('hidden'); listProjects(); };
$('projName').onchange = async () => { pname = $('projName').value.trim() || 'Untitled'; await pushProject(); listProjects(); };
$('projName').onkeydown = e => { if (e.key === 'Enter') $('projName').blur(); };
$('projNew').onclick = async () => { await newProject('Project ' + (projects.length + 1)); $('projPop').classList.remove('hidden'); $('projName').focus(); $('projName').select(); };
$('projDel').onclick = async () => {
  if (busy || !pid || !confirm(`Delete the project "${pname}"? Its sung takes stay on disk in the jobs folder.`)) return;
  clearTimeout(saveT); saveT = null; await post('/api/project/' + pid + '/delete', {}); pid = null; await listProjects(); closePops();
  if (projects.length) openProject(projects[0].id); else newProject('Project 1', DEF());
};
addEventListener('pagehide', () => { if (saveT) pushProject(); });

// ---------------------------------------------------------------- start
load();
(async () => {
  let info = { voices: [] }; try { info = await (await fetch('/api/info')).json(); } catch (e) { flash('The singing server is not answering.', true); }
  maxLine = info.maxline || 12; await loadVoices();
  bindSettings(); render(); roll.scrollTop = Math.max(0, y(68));
  await listProjects(); const want = localStorage.sfProject;
  if (!projects.length) await newProject('Project 1', S);          // first run: what was on the page becomes the first project
  else await openProject(projects.some(p => p.id === want) ? want : projects[0].id);
})();
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', render);
