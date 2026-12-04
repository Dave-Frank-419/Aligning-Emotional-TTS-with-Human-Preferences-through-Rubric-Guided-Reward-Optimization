"""Unguided evaluation companion to the committed two-column word-marker sampler."""
import numpy as np
from omegaconf import OmegaConf
import torch
from torch import nn
import torch.nn.functional as F
import torchaudio
from torchdiffeq import odeint

from f5_tts.model.modules import MelSpec
from f5_tts.model.utils import convert_char_to_pinyin, get_epss_timesteps, lens_to_mask, list_str_to_idx

import emphasis_inference as native
from emphasis_inference import SAMPLE_RATE, HOP_LENGTH, read_prompt

def tokens_for_request(prompt_text, text, span):
    if span is not None:
        return native.marked_tokens(prompt_text, text, span)
    tokens, template = native.marked_tokens(prompt_text, text, native.word_spans(text)[0])
    return tokens, torch.zeros_like(template)


class GridModel(native.EmphasisModel):
    def sample_with_base_guidance(self, audio, tokens, marker, duration, emotion, controls):
        conditioning = self.mel_spec(audio).permute(0, 2, 1)
        device = conditioning.device
        prompt_frames = conditioning.size(1)
        # DiT enforces at least one new frame beyond the prompt or the text width.
        duration = min(max(duration, max(prompt_frames, tokens.size(1)) + 1), 65536)
        if duration > self.transformer.text_embed.freqs_cis.size(0):
            raise ValueError("Duration exceeds the learned model's text-position table")
        prompt_mask = lens_to_mask(torch.tensor([prompt_frames], device=device))
        prompt_mask = F.pad(prompt_mask, (0, duration - prompt_frames), value=False).unsqueeze(-1)
        conditioning = F.pad(conditioning, (0, 0, 0, duration - prompt_frames), value=0.0)
        prompt = torch.where(prompt_mask, conditioning, torch.zeros_like(conditioning))
        text_cache = {}

        def velocity(time, noise):
            packed = self.transformer(noise, prompt, tokens, time, emotion, controls, marker, guided_cache=text_cache)
            marked, unconditional = packed.chunk(2, dim=0)
            without_emotion = self.transformer(noise, prompt, tokens, time, None, controls, marker)
            prediction = marked + (marked - unconditional) * 2.0
            prediction = prediction + (marked - without_emotion) * 3.0
            return prediction

        initial = torch.randn(duration, conditioning.size(2), device=device, dtype=conditioning.dtype).unsqueeze(0)
        times = get_epss_timesteps(32, device=device, dtype=conditioning.dtype)
        times = times + (-1.0) * (torch.cos(torch.pi / 2 * times) - 1 + times)
        sampled = odeint(velocity, initial, times, method="euler")[-1]
        return torch.where(prompt_mask, conditioning, sampled)


@torch.inference_mode()
def render_without_marker_guidance(model, vocoder, request, prompt_path, vector):
    device = next(model.parameters()).device
    if device.type != "cuda":
        raise RuntimeError("Pool synthesis requires a CUDA device")
    if request["marker_guidance"] != 0 or request["ctrl"] != [3, 3, 3]:
        raise ValueError("Unsupported marker strength or control code")
    audio, sample_rate = read_prompt(prompt_path)
    if audio.size(-1) / sample_rate != request["prompt_seconds"]:
        raise ValueError(f"Prompt duration differs from the issued request: {prompt_path}")
    if audio.size(0) > 1:
        audio = audio.mean(dim=0, keepdim=True)
    if sample_rate != SAMPLE_RATE:
        audio = torchaudio.transforms.Resample(sample_rate, SAMPLE_RATE)(audio)
    tokens, marker = tokens_for_request(request["prompt_text"], request["text"], request["emphasis_span"])
    token_ids = list_str_to_idx([tokens], model.vocabulary).to(device)
    codes = torch.tensor([request["ctrl"]], device=device)
    if vector.shape != (1024,) or vector.dtype != np.float32 or not np.isfinite(vector).all():
        raise ValueError("Expected one finite float32 emotion vector of length 1024")
    emotion = torch.from_numpy(vector).view(1, -1).to(device)
    duration = int(request["total_seconds_budget"] * SAMPLE_RATE / HOP_LENGTH)
    torch.manual_seed(request["seed"])
    generated = model.sample_with_base_guidance(audio.to(device), token_ids, marker.to(device), duration, emotion, codes)
    generated = generated.to(torch.float32)[:, audio.size(-1) // HOP_LENGTH :, :].permute(0, 2, 1)
    return vocoder.decode(generated).squeeze().cpu().numpy()
