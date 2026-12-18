"""Notes and lyrics to one sung line at 44.1 kHz mono."""
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import butter, filtfilt, resample_poly
from torch.nn.functional import pad

from . import curves as cv, words_lite as wl, words_model as tw
from .direct.render import Renderer

SR, FPS, PAD = 44100, 50, 0.3
MAX_LINE_S = 12.0


def paired_controls(features, hidden, frame_inputs, voiced):
    """Map the 50 Hz words track to the 25 Hz acoustic grid used during training."""
    t = features.size(0)
    content = pad(features, (0, 0, 0, t % 2)).reshape(-1, 2, 768).mean(1)
    frames = torch.cat([hidden, frame_inputs, voiced[:, None]], -1)
    frames = pad(frames, (0, 0, 0, t % 2)).reshape(-1, 2, 520)
    # Pool the two feature streams but retain both frames of pitch and timing.
    return torch.cat([content, frames[:, :, :512].mean(1), frames[:, :, 512:].flatten(1)], 1).half().cpu()


class Singer:
    def __init__(self, model_dir, seedvc_dir=None):
        """The second argument is ignored for compatibility with existing Python clients."""
        self.model_dir = Path(model_dir)
        self.dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.mdev = "cuda" if self.dev == "cuda" else "cpu"

        def load(name):
            return torch.load(self.model_dir / name, map_location="cpu", weights_only=True)

        stats = load("w9/stats.pt")
        self.voc = stats["phonemes"]
        self.stats = (stats["mu"], stats["sd"])
        self.words = tw.WordsModel(len(self.voc) + 8)
        self.words.load_state_dict(load("w9/model.pt"))
        self.words.eval().to(self.mdev)
        self.curve = cv.CurveFlow()
        self.curve.load_state_dict(load("curve/model_16000.pt"))
        self.curve.eval().to(self.mdev)
        self.renderer = Renderer(self.model_dir, self.dev)
        self._voices, self._backs = {}, {}
        self.voice_dirs = [str(self.model_dir / "voices")]

    def voices(self):
        return sorted({p.stem for d in self.voice_dirs for p in Path(d).glob("*.wav")})

    def _voice(self, name, fit_octave):
        if name not in self._voices:
            if name not in self.voices():
                raise ValueError(f"Unknown voice: {name}")
            path = next(Path(d) / f"{name}.wav" for d in self.voice_dirs if (Path(d) / f"{name}.wav").is_file())
            with sf.SoundFile(path) as wav:
                sr = wav.samplerate
                audio = wav.read(sr * 15, dtype="float32", always_2d=True).mean(axis=1)
            self._voices[name] = dict(reference=self.renderer.reference(audio, sr), audio=audio, sr=sr)
        voice = self._voices[name]
        if fit_octave and "med" not in voice:
            import librosa
            y = resample_poly(voice["audio"], 16000, voice["sr"])
            pitch, _, _ = librosa.pyin(y, sr=16000, fmin=55, fmax=1100)
            if not np.isfinite(pitch).any():
                raise ValueError("Could not estimate the singer's pitch. Disable fit_octave or use a clearer clip.")
            voice["med"] = float(np.nanmedian(pitch))
        return voice

    def _phonemes(self, words, lang):
        import espeakng_loader
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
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
        notes = [n for _, ns in words for n in ns]
        if not notes or any(not ns for _, ns in words):
            raise ValueError("Each word needs at least one note.")
        t0 = min(s for s, _, _ in notes) - PAD; t1 = max(e for _, e, _ in notes) + PAD; T = int(round((t1 - t0) * FPS))
        if t1 - t0 - 2 * PAD > MAX_LINE_S + 1e-8: raise ValueError(f"a line can be at most {MAX_LINE_S:.0f} s")
        singer = self._voice(voice, fit_octave)
        oct_ = 0
        if fit_octave:
            mid = float(np.median([p for _, _, p in notes]))
            oct_ = round((12 * np.log2(singer["med"] / 440) + 69 - mid) / 12)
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
                          "voiced": torch.from_numpy(v.astype(np.uint8)), "words": wd, "lang": lang}], self.stats, self.mdev, max_t=T)
        x, voiced, hidden = tw.words_sample(
            self.words, b, steps=32, guidance=float(guidance), seed=100 * seed, return_hidden=True
        )
        controls = paired_controls(x[0], hidden[0], b["frame_in"][0], voiced[0])
        text = " ".join(word for word, _ in words)
        audio = self.renderer.render(controls, text, lang, singer["reference"], seed=9 * seed)
        # Discard the extra 20 ms when the 50 Hz grid had an odd length.
        return resample_poly(audio, SR, 48000)[:T * (SR // FPS)].astype(np.float32), t0
