"""The singer: notes + words -> a sung line (44.1 kHz mono).

Fixed settings: learned pitch curve, notes as written, guidance 3, curve low-pass 8 Hz, 40 ms voice pause at word starts.
  words -> phonemes (espeak) -> words model (speech features on the pitch line) -> Seed-VC (44 kHz f0 model)
  in the chosen singer's voice. Models load once; a singer's reference is prepared once and kept.
The words model was trained on lines up to 12 s: one call = one line."""
import argparse, os, sys
import numpy as np, torch, torchaudio, soundfile as sf
from scipy.signal import butter, filtfilt

from . import words_model as tw, words_lite as wl, curves as cv

SR, HOP, FPS, PAD = 44100, 512, 50, 0.3
MAX_LINE_S = 12.0


class Singer:
    def __init__(self, model_dir, seedvc_dir):
        import espeakng_loader
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
        EspeakWrapper.set_library(espeakng_loader.get_library_path()); os.environ["ESPEAK_DATA_PATH"] = espeakng_loader.get_data_path()
        self.model_dir = model_dir; cwd = os.getcwd()
        sys.path.insert(0, seedvc_dir); os.chdir(seedvc_dir)   # Seed-VC resolves its configs and checkpoints from its own folder
        import inference as I
        self.vc, self.semantic_fn, self.f0_fn, self.vocoder_fn, self.campplus, self.mel_fn, _ = I.load_models(
            argparse.Namespace(f0_condition=True, checkpoint=None, config=None, fp16=False))
        os.chdir(cwd); self.dev = I.device
        st = torch.load(f"{model_dir}/w9/stats.pt", weights_only=False); self.voc = st["phonemes"]; self.stats = (st["mu"], st["sd"])
        self.words = tw.WordsModel(len(self.voc) + 8); self.words.load_state_dict(torch.load(f"{model_dir}/w9/model.pt", map_location="cpu")); self.words.eval()
        self.curve = cv.CurveFlow(); self.curve.load_state_dict(torch.load(f"{model_dir}/curve/model_16000.pt", map_location="cpu")); self.curve.eval()
        self.mdev = self.dev if torch.device(self.dev).type == "cuda" else "cpu"   # our two models: on an NVIDIA GPU if there is one
        self.words.to(self.mdev); self.curve.to(self.mdev)
        self._voices, self._backs = {}, {}; self.voice_dirs = [f"{model_dir}/voices"]   # add folders here for user voices

    def voices(self):
        return sorted({f[:-4] for d in self.voice_dirs if os.path.isdir(d) for f in os.listdir(d) if f.endswith(".wav")})

    def _t16(self, y):
        return torchaudio.functional.resample(torch.tensor(y).float()[None].to(self.dev), SR, 16000)

    @torch.no_grad()
    def _voice(self, name):
        if name not in self._voices:
            path = next(f"{d}/{name}.wav" for d in self.voice_dirs if os.path.exists(f"{d}/{name}.wav"))
            yr, sr = sf.read(path, dtype="float32"); assert sr == SR and yr.ndim == 1
            r16 = self._t16(yr); f0r = self.f0_fn(r16[0], thred=0.03); med = float(np.median(f0r[f0r > 1]))
            S_ori = self.semantic_fn(r16); mel2 = self.mel_fn(torch.tensor(yr)[None].float().to(self.dev))
            feat2 = torchaudio.compliance.kaldi.fbank(r16, num_mel_bins=80, dither=0, sample_frequency=16000)
            style2 = self.campplus((feat2 - feat2.mean(0, keepdim=True))[None])
            prompt, *_ = self.vc.length_regulator(S_ori, ylens=torch.LongTensor([mel2.size(2)]).to(self.dev), n_quantizers=3,
                                                  f0=torch.from_numpy(f0r.astype(np.float32)).to(self.dev)[None])
            self._voices[name] = dict(med=med, mel2=mel2, style2=style2, prompt=prompt)
        return self._voices[name]

    def _phonemes(self, words, lang):
        from phonemizer.backend import EspeakBackend
        from phonemizer.separator import Separator
        if lang not in self._backs:
            self._backs[lang] = EspeakBackend(wl.VOICE.get(lang, lang), preserve_punctuation=False, with_stress=False, language_switch="remove-flags")
        clean = [wl.clean_word(w).strip("-'’") or w for w in words]
        ph = self._backs[lang].phonemize(clean, separator=Separator(phone=" ", word=None, syllable=None), strip=True, njobs=1)
        missing = sorted({q for p in ph for q in p.split() if q not in self.voc})
        if missing: raise ValueError(f"these sounds are not in the words model: {' '.join(missing)} (words: {' '.join(words)})")
        return [[self.voc[q] for q in p.split()] for p in ph], ph

    @torch.no_grad()
    def sing_line(self, words, lang, voice, seed=2, fit_octave=False, guidance=3.0, smooth_hz=8, gap_ms=40):
        """words: [[word, [[start_s, end_s, midi], ...]], ...] in seconds. Returns (wav float32 44.1 kHz mono, t0): the
        audio starts at t0 = first note - 0.3 s on the caller's timeline and runs to the last note end + 0.3 s."""
        V = self._voice(voice); notes = [n for _, ns in words for n in ns]
        mid = float(np.median([p for _, _, p in notes])); oct_ = round((12 * np.log2(V["med"] / 440) + 69 - mid) / 12) if fit_octave else 0
        t0 = min(s for s, _, _ in notes) - PAD; t1 = max(e for _, e, _ in notes) + PAD; T = int(round((t1 - t0) * FPS))
        if t1 - t0 - 2 * PAD > MAX_LINE_S: raise ValueError(f"a line can be at most {MAX_LINE_S:.0f} s")
        ids, _ = self._phonemes([w for w, _ in words], lang); fr = lambda t: int(round((t - t0) * FPS)); T2 = 2 * T
        nts = sorted([(int(round((s - t0) * 100)), int(round((e - t0) * 100)), p + 12 * oct_) for s, e, p in notes])
        nts = [(a, nts[k + 1][0] if k + 1 < len(nts) and 0 < nts[k + 1][0] - b < 8 else b, p) for k, (a, b, p) in enumerate(nts)]
        hz, inn = cv.curve_for_notes(self.curve, nts, T2, seed=1, temp=1.0, dev=self.mdev)
        if smooth_hz:   # low-pass each voiced run of the pitch line
            hz = hz.copy(); v = hz > 0; idx = np.flatnonzero(np.diff(np.concatenate([[0], v.astype(int), [0]])))
            for a_, b_ in zip(idx[0::2], idx[1::2]):
                if b_ - a_ >= 16:
                    bb, aa = butter(2, smooth_hz / 50); hz[a_:b_] = 2 ** (filtfilt(bb, aa, 12 * np.log2(hz[a_:b_]), padlen=min(b_ - a_ - 1, 9)) / 12)
        keep = np.zeros(len(hz), bool)   # no voice between words or in the first gap_ms of a word (the consonant)
        for _, ns in words:
            a_ = int(round((ns[0][0] - t0) * 100)) + int(gap_ms / 10); keep[max(0, a_):int(round((ns[-1][1] - t0) * 100))] = True
        hz = np.where(keep, hz, 0).astype(np.float32); inn = inn & keep[:len(inn)]
        v = inn[0::2]; lf = np.where(v, np.log(np.maximum(hz[0::2], 1)), 0).astype(np.float32)
        wd = [(max(0, fr(ns[0][0])), fr(ns[-1][1]), pid) for (_, ns), pid in zip(words, ids)]
        b = tw.batchify([{"feats": torch.zeros(T, 768, dtype=torch.float16), "lf0": torch.from_numpy(lf).half(),
                          "voiced": torch.from_numpy(v.astype(np.uint8)), "words": wd, "lang": lang}], self.stats, self.mdev)
        torch.manual_seed(0); x, vo = tw.words_sample(self.words, b, steps=32, guidance=float(guidance), seed=100 * seed)
        S = (x[0].float().cpu() * self.stats[1] + self.stats[0])[None].to(self.dev)
        vm = np.repeat(vo[0].float().cpu().numpy() > 0.5, 2)
        F0 = torch.from_numpy(np.where(vm[:len(hz)], hz[:len(vm)], 0).astype(np.float32)).to(self.dev)[None]
        cond, *_ = self.vc.length_regulator(S, ylens=torch.LongTensor([int(round(T / FPS * SR / HOP))]).to(self.dev), n_quantizers=3, f0=F0)
        cat = torch.cat([V["prompt"], cond], 1); torch.manual_seed(seed)
        out = self.vc.cfm.inference(cat, torch.LongTensor([cat.size(1)]).to(self.dev), V["mel2"], V["style2"], None, 30, inference_cfg_rate=0.7)
        y = self.vocoder_fn(out[:, :, V["mel2"].size(-1):].float()).squeeze().cpu().numpy().astype(np.float32)
        return y, t0
