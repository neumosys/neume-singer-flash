"""Words model: lyrics (phonemes) + word timing windows + smooth melody -> the Whisper-small features a singer would
make, drawn with a flow head (rectified flow), plus a tone on/off head.

  cond:  phoneme encoder (transformer) ; frame encoder: melody + position-in-word features, cross-attention to
         the phonemes of ITS OWN word only (frames between words see a <gap> token) -> h [T, d]
  heads: voiced = Linear(h) ; flow net: transformer over frames on (x_t, t, h) -> velocity (768)
This file is the model and its sampler; training code is not part of this repository."""
import math
import torch, torch.nn as nn

D_FEAT = 768


class Block(nn.Module):
    def __init__(self, d, heads, cross=False):
        super().__init__()
        self.n1 = nn.LayerNorm(d); self.sa = nn.MultiheadAttention(d, heads, batch_first=True)
        self.cross = cross
        if cross: self.n2 = nn.LayerNorm(d); self.ca = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n3 = nn.LayerNorm(d); self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, pad=None, mem=None, mem_mask=None):
        h = self.n1(x); x = x + self.sa(h, h, h, key_padding_mask=pad, need_weights=False)[0]
        if self.cross:
            h = self.n2(x); x = x + self.ca(h, mem, mem, attn_mask=mem_mask, need_weights=False)[0]
        return x + self.ff(self.n3(x))


class WordsModel(nn.Module):
    def __init__(self, n_phon, n_lang=32, d=512, heads=8, l_phon=4, l_cond=4, l_flow=8):
        super().__init__()
        self.heads = heads
        self.phon = nn.Embedding(n_phon, d); self.ppos = nn.Embedding(64, d); self.lang = nn.Embedding(n_lang, d)
        self.penc = nn.ModuleList([Block(d, heads) for _ in range(l_phon)])
        self.fin = nn.Linear(7, d)
        self.cenc = nn.ModuleList([Block(d, heads, cross=True) for _ in range(l_cond)])
        self.voiced = nn.Linear(d, 1)
        self.xin = nn.Linear(D_FEAT, d); self.tin = nn.Sequential(nn.Linear(64, d), nn.SiLU(), nn.Linear(d, d))
        self.flow = nn.ModuleList([Block(d, heads) for _ in range(l_flow)])
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, D_FEAT))
        self.null = nn.Parameter(torch.zeros(d))

    def cond(self, b):
        P = self.phon(b["ph"]) + self.ppos(b["ph_pos"].clamp(max=63)) + self.lang(b["lang"])[:, None]
        for blk in self.penc: P = blk(P, pad=b["ph_pad"])
        x = self.fin(b["frame_in"]) + self.lang(b["lang"])[:, None]
        # each frame sees only its own word's phonemes (frames between words: the <gap> slot, index 0)
        m = ~b["allow"]  # [B, T, Np] True = blocked
        m = m.repeat_interleave(self.heads, 0)
        for blk in self.cenc: x = blk(x, pad=b["pad"], mem=P, mem_mask=m)
        return x

    def velocity(self, xt, t, h, pad):
        te = self.tin(timestep_emb(t))[:, None]
        x = self.xin(xt) + h + te
        for blk in self.flow: x = blk(x, pad=pad)
        return self.out(x)


def timestep_emb(t, dim=64):
    f = torch.exp(-math.log(1000) * torch.arange(dim // 2, device=t.device) / (dim // 2))
    a = t[:, None] * 1000 * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


LANGS = {"en": 1, "hi": 2, "ne": 3, "es": 4, "pt": 5, "ar": 6, "ru": 7, "ko": 8, "tr": 9, "fr": 10,
         "id": 11, "it": 12, "zh": 13, "de": 14, "he": 15, "pa": 16}  # ids stay fixed; others -> 0 (n_lang 32)


def batchify(lines, stats, dev, max_t=600):
    """lines: [{"feats" [T, 768], "lf0" [T] log Hz (0 = no pitch), "voiced" [T], "words" [(start, end, phoneme ids)] in frames (50/s), "lang"}]."""
    B = len(lines); T = min(max_t, max(l["feats"].shape[0] for l in lines))
    Np = 1 + max(sum(len(w[2]) for w in l["words"]) for l in lines)
    mu, sd = stats
    feats = torch.zeros(B, T, D_FEAT); fin = torch.zeros(B, T, 7); voiced = torch.zeros(B, T); pad = torch.ones(B, T, dtype=torch.bool)
    ph = torch.zeros(B, Np, dtype=torch.long); ph_pos = torch.zeros(B, Np, dtype=torch.long); ph_pad = torch.ones(B, Np, dtype=torch.bool)
    allow = torch.zeros(B, T, Np, dtype=torch.bool); lang = torch.zeros(B, dtype=torch.long)
    for i, l in enumerate(lines):
        n = min(T, l["feats"].shape[0])
        feats[i, :n] = (l["feats"][:n].float() - mu) / sd
        lf = l["lf0"][:n].float(); has = (lf > 0).float()
        fin[i, :n, 0] = torch.where(has > 0, (lf - 5.3) / 0.5, torch.zeros_like(lf)); fin[i, :n, 1] = has
        voiced[i, :n] = l["voiced"][:n].float(); pad[i, :n] = False; lang[i] = LANGS.get(l["lang"], 0)
        ph[i, 0] = 1; ph_pad[i, 0] = False; allow[i, :, 0] = True  # <gap> (also keeps padded frames from an all-blocked row)
        k = 1
        for wi, (s, e, ids) in enumerate(l["words"]):
            s, e = max(0, min(s, n)), max(0, min(e, n))  # a few aligned words start before the line (negative frames)
            for j, q in enumerate(ids):
                ph[i, k] = q; ph_pos[i, k] = j; ph_pad[i, k] = False; k += 1
            if e > s and ids:
                allow[i, s:e, :] = False; allow[i, s:e, k - len(ids):k] = True
                L = e - s; r = torch.arange(L).float()
                fin[i, s:e, 2] = 1; fin[i, s:e, 3] = r / max(1, L - 1); fin[i, s:e, 4] = r / 50; fin[i, s:e, 5] = (L - 1 - r) / 50
                fin[i, s:e, 6] = len(ids) / 10
    b = dict(feats=feats, frame_in=fin, voiced=voiced, pad=pad, ph=ph, ph_pos=ph_pos, ph_pad=ph_pad, allow=allow, lang=lang)
    return {k: v.to(dev) for k, v in b.items()}


@torch.no_grad()
def words_sample(model, b, steps=32, guidance=1.0, seed=0, return_hidden=False):
    g = torch.Generator(device="cpu").manual_seed(seed)       # noise drawn on the CPU: the same take on every device
    h = model.cond(b); x = torch.randn(b["feats"].shape, generator=g).to(h.device)
    for i in range(steps):
        t = torch.full((x.shape[0],), i / steps, device=h.device)
        v = model.velocity(x, t, h, b["pad"])
        if guidance != 1.0:
            v0 = model.velocity(x, t, model.null.expand_as(h), b["pad"]); v = v0 + guidance * (v - v0)
        x = x + v / steps
    voiced = torch.sigmoid(model.voiced(h)[..., 0])
    return (x, voiced, h) if return_hidden else (x, voiced)
