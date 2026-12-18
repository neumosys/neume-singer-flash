"""Render one phrase from aligned W9 controls and a reference voice."""
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderOobleck
from safetensors.torch import load_file
from scipy.signal import resample_poly
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from .guidance import MomentumBuffer, apg_forward
from .modeling import FlashVoice


class Bridge(nn.Module):
    def __init__(self):
        super().__init__()
        self.content = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 320))
        self.aligned = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 192))
        self.melody = nn.Linear(48, 128)
        self.project = nn.Sequential(
            nn.SiLU(), nn.Linear(640, 384), nn.LayerNorm(384), nn.SiLU(), nn.Linear(384, 64)
        )

    def forward(self, controls):
        content, hidden, melody = controls.float().split([768, 512, 16], -1)
        phase = melody[..., :1] * torch.arange(1, 17, device=controls.device) * 2
        gate = melody[..., 1:2]
        pitch = self.melody(torch.cat([melody, phase.cos() * gate, phase.sin() * gate], -1))
        return self.project(torch.cat([self.content(content), self.aligned(hidden), pitch], -1))


def harmonic_guide(controls):
    """Interpolate pitch through gaps for phase continuity, then gate the harmonics."""
    frames = controls[:, 1280:].cpu().float().reshape(-1, 8)
    voiced = frames[:, 1] > 0.5
    freq = torch.where(voiced, torch.exp(5.3 + 0.5 * frames[:, 0]), 0)
    t = torch.arange(len(freq))
    prev = torch.where(voiced, t, -1).cummax(0).values.clamp(min=0)
    nxt = torch.where(voiced, t, len(t)).flip(0).cummin(0).values.flip(0).clamp(max=len(t) - 1)
    interp = torch.lerp(freq[prev], freq[nxt], (t - prev).float() / (nxt - prev).clamp(min=1))
    hz = F.interpolate(interp[None, None], scale_factor=960, mode="linear", align_corners=False)[0, 0]
    phase = (hz.double().cumsum(0) * (2 * torch.pi / 48000)).remainder(2 * torch.pi).float()
    # Smooth the voicing envelope over 700 samples (14.6 ms).
    sums = F.pad(voiced.float().repeat_interleave(960), (350, 350)).cumsum(0)
    amp = (sums[700:] - sums[:-700]) / 700
    return 0.135 * amp * (phase.sin() + 0.5 * (2 * phase).sin()
                          + 0.25 * (3 * phase).sin() + 0.12 * (4 * phase).sin())


class Renderer:
    def __init__(self, model_dir, device):
        self.device = torch.device(device)
        bf16 = self.device.type == "mps" or (self.device.type == "cuda" and torch.cuda.is_bf16_supported())
        self.dtype = torch.bfloat16 if bf16 else torch.float32
        root = Path(model_dir)
        model, info = FlashVoice.from_pretrained(
            root / "direct", attn_implementation="sdpa", dtype=self.dtype,
            output_loading_info=True, local_files_only=True,
        )
        if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError(f"Incompatible Flash checkpoint. Run python setup_models.py --check. {str(info)[:250]}")
        self.model = model.eval().requires_grad_(False).to(device)
        self.bridge = Bridge()
        self.bridge.load_state_dict(load_file(root / "direct/bridge.safetensors"))
        self.bridge.eval().requires_grad_(False).to(device)
        text = root / "Qwen3-Embedding-0.6B"
        self.tokenizer = AutoTokenizer.from_pretrained(text, local_files_only=True)
        self.text = AutoModel.from_pretrained(text, dtype=self.dtype, local_files_only=True).eval().to(device)
        self.codec = AutoencoderOobleck.from_pretrained(root / "vae", local_files_only=True, low_cpu_mem_usage=False).float().eval().to(device)
        self.prompts = {}

    @torch.inference_mode()
    def _audio(self, mono):
        stereo = mono[None, None].repeat(1, 2, 1).to(self.device)
        with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            z = self.codec.encode(stereo).latent_dist.mode().transpose(1, 2).contiguous().half()
        if z.shape != (1, len(mono) // 1920, 64) or not z.isfinite().all():
            raise RuntimeError("Invalid audio encoding")
        return z.to(self.dtype)

    def reference(self, samples, sr):
        audio = resample_poly(samples[:15 * sr], 48000, sr)
        if len(audio) < 3 * 48000 or not np.isfinite(audio).all() or np.max(np.abs(audio)) < 1e-4:
            raise ValueError("Supply at least three seconds of audible solo voice.")
        return self._audio(torch.from_numpy(audio[:len(audio) // 1920 * 1920]))

    def _condition(self, text, lang, seconds, reference):
        if seconds not in self.prompts:
            prompt = ("# Instruction\nGenerate the VOCALS track based on the audio context:\n\n"
                      "# Caption\nsolo singing, isolated voice, a cappella\n\n"
                      "# Metas\n- bpm: N/A\n- timesignature: N/A\n- keyscale: N/A\n"
                      f"- duration: {seconds} seconds\n<|endoftext|>\n")
            tokens = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            self.prompts[seconds] = self.text(tokens.input_ids).last_hidden_state
        description = self.prompts[seconds]
        lyrics = self.tokenizer(f"# Languages\n{lang}\n\n# Lyric\n{text}<|endoftext|>",
                                return_tensors="pt", truncation=True, max_length=512).to(self.device)
        return self.model.encoder(
            text_hidden_states=description,
            text_attention_mask=description.new_ones(description.shape[:2]),
            lyric_hidden_states=self.text.get_input_embeddings()(lyrics.input_ids),
            lyric_attention_mask=lyrics.attention_mask.to(self.dtype),
            refer_audio_acoustic_hidden_states_packed=reference,
            refer_audio_order_mask=torch.zeros(1, device=self.device, dtype=torch.long),
        )

    @torch.inference_mode()
    def render(self, controls, text, lang, reference, seed):
        n = len(controls)
        tone = self._audio(harmonic_guide(controls))
        words = self.bridge(controls[None].to(self.device)).to(self.dtype)
        context = torch.cat([tone, 1 + words], -1).expand(2, -1, -1)
        cond, mask = self._condition(text, lang, n // 25, reference)
        cond = torch.cat([cond, self.model.null_condition_emb.expand_as(cond)])
        valid = torch.ones(2, n, device=self.device, dtype=self.dtype)
        state = torch.randn(1, n, 64, generator=torch.Generator().manual_seed(seed)).to(self.device)
        momentum = MomentumBuffer()
        steps = 50
        for i in range(steps):
            tau = torch.full((2,), 1 - i / steps, dtype=self.dtype, device=self.device)
            velocity = self.model.decoder(
                hidden_states=state.to(self.dtype).expand(2, -1, -1), timestep=tau, timestep_r=tau,
                attention_mask=valid, encoder_hidden_states=cond, encoder_attention_mask=mask.expand(2, -1),
                context_latents=context, use_cache=False,
            )[0]
            y, z = velocity.float().chunk(2)
            state -= apg_forward(y, z, 5.0, momentum_buffer=momentum, dims=[1]) / steps
        audio = self.codec.decode(state.transpose(1, 2).contiguous()).sample[0].mean(0).float().cpu().numpy()
        if len(audio) != n * 1920 or not np.isfinite(audio).all():
            raise RuntimeError("Invalid output from the voice decoder")
        return audio
