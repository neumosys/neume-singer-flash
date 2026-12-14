"""Notes -> realistic pitch line. A pitch line drawn by rule sounds robotic and a real singer's line sounds human,
so it is learned: a flow model samples the pitch deviation from the written note, frame by frame (100 per second),
given only the notes. This file is the model and its sampler; training code is not part of this repository."""
import math
import numpy as np
import torch
import torch.nn as nn

FPS = 100
NCOND = 13
SCALE = 2.0  # residual (semitones) * SCALE = model target


def cond_from_notes(notes, T):
    """Per-frame conditioning from notes only . Returns (T, NCOND) float32, in-note mask, note midi."""
    c = np.zeros((T, NCOND), np.float32); inn = np.zeros(T, bool); pm = np.zeros(T, np.float32)
    if not notes: return c, inn, pm
    ref = np.median([p for _, _, p in notes])
    for k, (s, e, p) in enumerate(notes):
        s, e = max(0, s), min(T, e)
        if e <= s: continue
        prev = notes[k - 1] if k else None; nxt = notes[k + 1] if k + 1 < len(notes) else None
        gb = (s - prev[1]) / FPS if prev else 2.0; ga = (nxt[0] - e) / FPS if nxt else 2.0
        ib = (p - prev[2]) / 12 if prev and gb < 0.3 else 0.0; ia = (nxt[2] - p) / 12 if nxt and ga < 0.3 else 0.0
        d = (e - s) / FPS; t = np.arange(e - s) / FPS
        c[s:e, 0] = 1
        c[s:e, 1] = (p - ref) / 12
        c[s:e, 2] = (p - 60) / 24
        c[s:e, 3] = ib; c[s:e, 4] = ia
        c[s:e, 5] = min(gb, 2.0) / 2; c[s:e, 6] = min(ga, 2.0) / 2
        c[s:e, 7] = np.minimum(t, 2.0) / 2; c[s:e, 8] = np.minimum(d - t, 2.0) / 2
        c[s:e, 9] = min(d, 3.0) / 3
        c[s:e, 10] = float(gb >= 0.25); c[s:e, 11] = float(ga >= 0.25)
        c[s:e, 12] = np.minimum(t, 0.15) / 0.15
        inn[s:e] = True; pm[s:e] = p
    return c, inn, pm


class TEmb(nn.Module):
    def __init__(self, d):
        super().__init__(); self.d = d; self.mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))

    def forward(self, t):
        h = self.d // 2; f = torch.exp(-math.log(10000) * torch.arange(h, device=t.device) / h)
        a = t[:, None] * 1000 * f[None]; return self.mlp(torch.cat([a.sin(), a.cos()], -1))


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1 = nn.LayerNorm(d); self.att = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n2 = nn.LayerNorm(d); self.conv = nn.Conv1d(d, d, 9, padding=4, groups=d)
        self.n3 = nn.LayerNorm(d); self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.mod = nn.Linear(d, 3 * d)

    def forward(self, x, te):
        g1, g2, g3 = self.mod(te)[:, None].chunk(3, -1)
        h = self.n1(x) * (1 + g1); x = x + self.att(h, h, h, need_weights=False)[0]
        h = self.n2(x) * (1 + g2); x = x + self.conv(h.transpose(1, 2)).transpose(1, 2)
        h = self.n3(x) * (1 + g3); return x + self.ff(h)


class CurveFlow(nn.Module):
    """Velocity field v(x_t, t | note conditioning) over a window of frames; x = SCALE * (pitch - written note)."""
    def __init__(self, d=256, layers=8, heads=4):
        super().__init__()
        self.inp = nn.Linear(1 + NCOND, d); self.pos = nn.Conv1d(d, d, 31, padding=15, groups=d)
        self.te = TEmb(d); self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(self, xt, t, cond):
        h = self.inp(torch.cat([xt[..., None], cond], -1)); h = h + self.pos(h.transpose(1, 2)).transpose(1, 2)
        te = self.te(t)
        for b in self.blocks: h = b(h, te)
        return self.out(h)[..., 0]


@torch.no_grad()
def sample(model, cond, steps=32, seed=0, temp=1.0):
    """cond (B, T, NCOND) -> residual in semitones (B, T)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn(cond.shape[:2], generator=g) * temp).to(cond.device)
    for i in range(steps):
        t = torch.full((cond.shape[0],), i / steps, device=cond.device)
        x = x + model(x, t, cond) / steps
    return x / SCALE


def curve_for_notes(model, notes, T, seed=0, win=512, hop=384, dev="cpu", temp=1.0):
    """Full pitch line (Hz, 100 fps, 0 outside notes) for notes over T frames; long inputs go in overlapping windows
    (cross-faded). Same noise seed per window offset, so a song is one consistent sample."""
    c, inn, pm = cond_from_notes(notes, T)
    res = np.zeros(T, np.float32); wsum = np.zeros(T, np.float32)
    starts = list(range(0, max(1, T - win) + 1, hop))
    if starts[-1] + win < T: starts.append(T - win)
    for k, s in enumerate(starts):
        cc = c[s:s + win]; n = len(cc)
        if n < win: cc = np.pad(cc, ((0, win - n), (0, 0)))
        r = sample(model, torch.from_numpy(cc)[None].to(dev), seed=seed * 1000 + k, temp=temp)[0].cpu().numpy()[:n]
        w = np.minimum(1, np.minimum(np.arange(n) + 1, n - np.arange(n)) / 32.0)
        res[s:s + n] += r * w; wsum[s:s + n] += w
    res = res / np.maximum(wsum, 1e-6)
    hz = np.where(inn, 440 * 2 ** ((pm + res - 69) / 12), 0).astype(np.float32)
    return hz, inn
