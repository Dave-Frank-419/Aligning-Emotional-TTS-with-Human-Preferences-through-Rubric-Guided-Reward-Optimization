"""Inference layers for the supervised F5 word-marker checkpoint.

Adapted from F5-TTS by Yushen Chen and contributors (see F5-TTS/LICENSE).
Attribute names of learned layers follow the saved state dictionary.
"""
import torch
from torch import nn
import torch.nn.functional as F
from x_transformers.x_transformers import RotaryEmbedding

from f5_tts.model.modules import (
    AdaLayerNorm_Final,
    ConvNeXtV2Block,
    ConvPositionEmbedding,
    DiTBlock,
    TimestepEmbedding,
    precompute_freqs_cis,
)


class MarkedCharacters(nn.Embedding):
    def __init__(self, vocabulary_size, width):
        super().__init__(vocabulary_size + 1, width)
        self.marker_vectors = nn.Parameter(torch.zeros(2, width))

    def forward(self, token_ids, marker):
        embedding = super().forward(token_ids)
        width = min(token_ids.size(1), marker.size(1))
        active = marker[:, :width].to(embedding) * token_ids[:, :width].ne(0).unsqueeze(-1)
        addition = active @ self.marker_vectors.to(embedding.dtype)
        return embedding + F.pad(addition, (0, 0, 0, token_ids.size(1) - width))


class ConditionedText(nn.Module):
    def __init__(self, vocabulary_size, width, conv_layers):
        super().__init__()
        self.text_embed = MarkedCharacters(vocabulary_size, width)
        self.emo_proj = nn.Linear(1024, width)
        self.emo_proj_frame = nn.Linear(1024, width)
        self.ctrl_embed = nn.Embedding(5 * 4, width)
        self.ctrl_proj = nn.Linear(width, width, bias=False)
        self.register_buffer("freqs_cis", precompute_freqs_cis(width, 8192), persistent=False)
        self.text_blocks = nn.Sequential(*(ConvNeXtV2Block(width, width * 2) for _ in range(conv_layers)))

    def forward(self, tokens, frame_count, emotion, controls, marker, drop_text):
        shifted = tokens[:, :frame_count] + 1
        shifted = F.pad(shifted, (0, frame_count - shifted.size(1)), value=0)
        # Even the textless branch masks the filler positions of the original text.
        filler = shifted.eq(0).unsqueeze(-1)
        if drop_text:
            shifted = torch.zeros_like(shifted)
        embedding = self.text_embed(shifted, marker)
        if emotion is not None and not drop_text:
            embedding = embedding + self.emo_proj(emotion.to(embedding)).unsqueeze(1)
        embedding = embedding + self.freqs_cis[:frame_count]
        expanded_filler = filler.expand_as(embedding)
        embedding = embedding.masked_fill(expanded_filler, 0.0)
        for block in self.text_blocks:
            embedding = block(embedding)
            embedding = embedding.masked_fill(expanded_filler, 0.0)
        if emotion is not None and not drop_text:
            embedding = embedding + self.emo_proj_frame(emotion.to(embedding)).unsqueeze(1)
        if not drop_text:
            # Codes missing from the three-unit request are unspecified (code 3).
            codes = F.pad(controls, (0, 5 - controls.size(1)), value=3)
            rows = codes + 4 * torch.arange(codes.size(1), device=codes.device)
            requested = codes.ne(3).unsqueeze(-1).to(self.ctrl_embed.weight.dtype)
            frame_control = self.ctrl_proj((self.ctrl_embed(rows) * requested).sum(1))
            embedding = embedding + frame_control.to(embedding.dtype).unsqueeze(1)
        return embedding


class AudioInput(nn.Module):
    def __init__(self, mel_channels, text_width, width):
        super().__init__()
        self.proj = nn.Linear(2 * mel_channels + text_width, width)
        self.conv_pos_embed = ConvPositionEmbedding(dim=width)

    def forward(self, noise, prompt, text):
        projected = self.proj(torch.cat((noise, prompt, text), dim=-1))
        return self.conv_pos_embed(projected, mask=None) + projected


class WordMarkerDiT(nn.Module):
    def __init__(self, config, vocabulary_size, mel_channels):
        super().__init__()
        width = config["dim"]
        text_width = config["text_dim"]
        if not config["text_mask_padding"] or config.get("text_embedding_average_upsampling", False):
            raise ValueError("This checkpoint requires text masking and the original frame layout")
        self.time_embed = TimestepEmbedding(width)
        self.text_embed = ConditionedText(vocabulary_size, text_width, config["conv_layers"])
        self.input_embed = AudioInput(mel_channels, text_width, width)
        head_width = config.get("dim_head", 64)
        self.rotary_embed = RotaryEmbedding(head_width)
        self.transformer_blocks = nn.ModuleList(
            DiTBlock(
                dim=width, heads=config["heads"], dim_head=head_width,
                ff_mult=config["ff_mult"], dropout=config.get("dropout", 0.1),
                qk_norm=config["qk_norm"], pe_attn_head=config["pe_attn_head"],
                attn_backend=config["attn_backend"], attn_mask_enabled=config["attn_mask_enabled"],
            )
            for _ in range(config["depth"])
        )
        self.norm_out = AdaLayerNorm_Final(width)
        self.proj_out = nn.Linear(width, mel_channels)

    def forward(self, noise, prompt, text, time, emotion, controls, marker, *, guided_cache=None):
        """Only the main marked and unconditional calls share cached text embeddings."""
        batch, frames = noise.shape[:2]
        embedding_time = self.time_embed(time.repeat(batch) if time.ndim == 0 else time)
        if guided_cache is None:
            conditional = self.text_embed(text, frames, emotion, controls, marker, False)
            hidden = self.input_embed(noise, prompt, conditional)
        else:
            if "conditional" not in guided_cache:
                guided_cache["conditional"] = self.text_embed(text, frames, emotion, controls, marker, False)
                guided_cache["unconditional"] = self.text_embed(text, frames, emotion, controls, marker, True)
            conditioned = self.input_embed(noise, prompt, guided_cache["conditional"])
            unconditional = self.input_embed(noise, torch.zeros_like(prompt), guided_cache["unconditional"])
            hidden = torch.cat((conditioned, unconditional), dim=0)
            embedding_time = torch.cat((embedding_time, embedding_time), dim=0)
        rotation = self.rotary_embed.forward_from_seq_len(frames)
        for block in self.transformer_blocks:
            hidden = block(hidden, embedding_time, mask=None, rope=rotation)
        return self.proj_out(self.norm_out(hidden, embedding_time))
