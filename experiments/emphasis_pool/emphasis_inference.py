"""Single-utterance F5 inference for the released supervised emphasis model."""
import hashlib
from importlib.resources import files
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch
from torch import nn
import torch.nn.functional as F
import torchaudio
from torchdiffeq import odeint

from f5_tts.model.modules import MelSpec
from f5_tts.model.utils import convert_char_to_pinyin, get_epss_timesteps, lens_to_mask, list_str_to_idx
from emphasis_backbone import WordMarkerDiT


SAMPLE_RATE = 24000
HOP_LENGTH = 256
VOCABULARY_SHA256 = "4e173934be56219eb38759fa8d4c48132d5a34454f0c44abce409bcf6a07ec46"
PUNCTUATION = str.maketrans({";": ",", "“": '"', "”": '"', "‘": "'", "’": "'"})
SAMPLING_SETTINGS = {
    "sample_rate": SAMPLE_RATE, "mel_channels": 100, "hop_length": HOP_LENGTH,
    "win_length": 1024, "n_fft": 1024, "mel_spec_type": "vocos", "output_format": "mono_float32",
    "ode_method": "euler", "steps": 32, "use_epss": True, "sway_sampling_coef": -1.0,
    "cfg_strength": 2.0, "emo_cfg_strength": 3.0, "marker_guidance": 128,
    "ctrl": [3, 3, 3], "ctrl_cfg_strength": 0.0, "length_scale": 1.0, "speed": 1.0,
    "pause_budget_ms": 0, "prompt_trim_dbfs": -42.0, "trim_chunk_ms": 10,
    "prompt_padding_ms": 50, "target_rms": 0.0, "max_duration_frames": 65536,
    "cross_fade_duration": 0.15, "text_chunks": 1, "full_emotion_push_precomputed": True,
}


def word_spans(text):
    """Half-open extents of the whitespace-delimited words, excluding edge punctuation."""
    spans = []
    start = 0
    while start < len(text):
        if text[start].isspace():
            start += 1
            continue
        stop = start
        while stop < len(text) and not text[stop].isspace():
            stop += 1
        letters = [i for i in range(start, stop) if text[i].isalnum()]
        if letters:
            spans.append((letters[0], letters[-1] + 1))
        start = stop
    return spans


def read_vocabulary(path):
    source = Path(path).read_text(encoding="utf-8")
    lines = source.split(chr(10))
    if lines[-1] != "" or len(lines) != 2546:
        raise ValueError("Unexpected token count or missing final newline in vocab.txt")
    lines.pop()
    # The transport format represents the literal reverse solidus at its original index.
    if lines[59] == "U+005C":
        lines[59] = chr(92)
    canonical = (chr(10).join(lines) + chr(10)).encode("utf-8")
    if hashlib.sha256(canonical).hexdigest() != VOCABULARY_SHA256:
        raise ValueError("The token sequence does not match the supervised checkpoint")
    return {token: index for index, token in enumerate(lines)}


def marked_tokens(prompt_text, text, span):
    if tuple(span) not in word_spans(text):
        raise ValueError("The emphasis span must cover a complete target word")
    prefix = prompt_text + (" " if len(prompt_text[-1].encode("utf-8")) == 1 else "")
    combined = prefix + text
    tokens = convert_char_to_pinyin([combined])[0]
    characters = [(i, c) for i, c in enumerate(combined.translate(PUNCTUATION)) if not c.isspace()]
    token_characters = [(i, c) for i, c in enumerate(tokens) if not c.isspace()]
    if [c for _, c in characters] != [c for _, c in token_characters]:
        raise ValueError("Transcript and F5 token positions differ")
    marker = torch.zeros((1, len(tokens), 2), dtype=torch.float32)
    left, right = len(prefix) + span[0], len(prefix) + span[1]
    if (left, right) not in word_spans(combined):
        raise ValueError("The prompt prefix changes a target-word boundary")
    for (index, _), (token_index, _) in zip(characters, token_characters, strict=True):
        if left <= index < right and combined[index].isalnum():
            marker[0, token_index, 0] = 1.0
    return tokens, marker


class EmphasisModel(nn.Module):
    def __init__(self, vocabulary):
        super().__init__()
        config = OmegaConf.load(str(files("f5_tts").joinpath("configs/F5TTS_v1_Base.yaml")))
        mel = OmegaConf.to_container(config.model.mel_spec)
        self.mel_spec = MelSpec(**mel)
        self.transformer = WordMarkerDiT(config.model.arch, len(vocabulary), mel["n_mel_channels"])
        self.vocabulary = vocabulary

    def sample(self, audio, tokens, marker, duration, emotion, controls):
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
        unmarked = torch.zeros_like(marker)
        text_cache = {}

        def velocity(time, noise):
            packed = self.transformer(noise, prompt, tokens, time, emotion, controls, marker, guided_cache=text_cache)
            marked, unconditional = packed.chunk(2, dim=0)
            without_emotion = self.transformer(noise, prompt, tokens, time, None, controls, marker)
            without_marker = self.transformer(noise, prompt, tokens, time, emotion, controls, unmarked)
            prediction = marked + (marked - unconditional) * 2.0
            prediction = prediction + (marked - without_emotion) * 3.0
            return prediction + (marked - without_marker) * 128.0

        initial = torch.randn(duration, conditioning.size(2), device=device, dtype=conditioning.dtype).unsqueeze(0)
        times = get_epss_timesteps(32, device=device, dtype=conditioning.dtype)
        times = times + (-1.0) * (torch.cos(torch.pi / 2 * times) - 1 + times)
        sampled = odeint(velocity, initial, times, method="euler")[-1]
        return torch.where(prompt_mask, conditioning, sampled)


def load_model(checkpoint, vocab):
    model = EmphasisModel(read_vocabulary(vocab))
    saved = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    training = saved.get("training", {})
    if not (saved.get("step") == 16000 and saved.get("marker_schema") == 1
            and training.get("mode") == "emphasis" and training.get("smoke") is False):
        raise ValueError("Expected the released supervised word-marker checkpoint at update 16000")
    model.load_state_dict(saved["model_state_dict"], strict=True)
    return model.eval()


def load_offline_vocoder(device):
    from huggingface_hub import hf_hub_download
    from vocos import Vocos

    repo = "charactr/vocos-mel-24khz"
    config_path = Path(hf_hub_download(repo, "config.yaml", local_files_only=True))
    weights_path = Path(hf_hub_download(repo, "pytorch_model.bin", local_files_only=True))
    if config_path.parent != weights_path.parent:
        raise ValueError("Vocoder configuration and weights come from different snapshots")
    expected = {
        "config.yaml": "da9033922f969a47f0c160010226919e59f27761fd5066f3828d46de6650b0fc",
        "pytorch_model.bin": "97ec976ad1fd67a33ab2682d29c0ac7df85234fae875aefcc5fb215681a91b2a",
    }
    for path in (config_path, weights_path):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected[path.name]:
            raise ValueError(f"Vocoder file differs from the original pool: {path.name}")
    vocoder = Vocos.from_hparams(str(config_path))
    weights = torch.load(weights_path, map_location="cpu", weights_only=True)
    vocoder.load_state_dict(weights, strict=True)
    return vocoder.eval().to(device)


def read_prompt(path):
    audio, sample_rate = torchaudio.load(str(path))
    if not audio.numel() or not torch.isfinite(audio).all():
        raise ValueError(f"Empty or non-finite prompt: {path}")
    chunk = sample_rate * 10 // 1000
    count = audio.size(-1) // chunk
    rms = audio[0, :count * chunk].reshape(count, chunk).pow(2).mean(-1).sqrt()
    active = torch.nonzero(20 * torch.log10(rms.clamp(min=1e-10)) >= -42.0).flatten()
    if not active.numel():
        raise ValueError(f"No voiced-level audio in prompt: {path}")
    audio = audio[:, active[0] * chunk:(active[-1] + 1) * chunk]
    return F.pad(audio, (0, sample_rate * 50 // 1000)), sample_rate


@torch.inference_mode()
def render_clip(model, vocoder, request, prompt_path, vector):
    device = next(model.parameters()).device
    if device.type != "cuda":
        raise RuntimeError("Pool synthesis requires a CUDA device")
    if request["marker_guidance"] != 128 or request["ctrl"] != [3, 3, 3]:
        raise ValueError("Unsupported marker strength or control code")
    audio, sample_rate = read_prompt(prompt_path)
    if audio.size(-1) / sample_rate != request["prompt_seconds"]:
        raise ValueError(f"Prompt duration differs from the issued request: {prompt_path}")
    if audio.size(0) > 1:
        audio = audio.mean(dim=0, keepdim=True)
    if sample_rate != SAMPLE_RATE:
        audio = torchaudio.transforms.Resample(sample_rate, SAMPLE_RATE)(audio)
    tokens, marker = marked_tokens(request["prompt_text"], request["text"], request["emphasis_span"])
    token_ids = list_str_to_idx([tokens], model.vocabulary).to(device)
    codes = torch.tensor([request["ctrl"]], device=device)
    if vector.shape != (1024,) or vector.dtype != np.float32 or not np.isfinite(vector).all():
        raise ValueError("Expected one finite float32 emotion vector of length 1024")
    emotion = torch.from_numpy(vector).view(1, -1).to(device)
    duration = int(request["total_seconds_budget"] * SAMPLE_RATE / HOP_LENGTH)
    torch.manual_seed(request["seed"])
    generated = model.sample(audio.to(device), token_ids, marker.to(device), duration, emotion, codes)
    generated = generated.to(torch.float32)[:, audio.size(-1) // HOP_LENGTH :, :].permute(0, 2, 1)
    return vocoder.decode(generated).squeeze().cpu().numpy()
