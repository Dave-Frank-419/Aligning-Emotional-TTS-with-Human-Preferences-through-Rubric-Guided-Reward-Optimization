"""Training field of the supervised word-marker model, including padding and condition dropout.

The transport changes only the lookup of the tokenizer and the import location of
conditioned F5 layers. The model keys and initialization order match the first fit.
Based on F5-TTS (see F5-TTS/LICENSE).
"""
from __future__ import annotations

import hashlib
from contextlib import contextmanager
from contextvars import ContextVar
from importlib.resources import files
from pathlib import Path
from random import random

from omegaconf import OmegaConf
import torch
from torch import nn
import torch.nn.functional as F
from x_transformers.x_transformers import RotaryEmbedding

from f5_tts.model.cfm import CFM as BaseFlow
from f5_tts.model.backbones.dit import DiT as BaseDiT, InputEmbedding, TextEmbedding as BaseTextEmbedding
from f5_tts.model.modules import AdaLayerNorm_Final, ConvNeXtV2Block, DiTBlock, TimestepEmbedding, precompute_freqs_cis
from f5_tts.model.utils import exists, lens_to_mask, list_str_to_idx, list_str_to_tensor, mask_from_frac_lengths

N_CTRL_UNITS = 5
CTRL_UNSPECIFIED = 3
VOCABULARY_SHA256 = "4e173934be56219eb38759fa8d4c48132d5a34454f0c44abce409bcf6a07ec46"

# marker_model.py, SHA-256 ee7d144ff37173b76ab6e9b3381c6b7e36d808781808672d839117aa63655ef5.
DATASET = "ESD_en_ctrlw_pitchshift"
MEL = dict(n_fft=1024, hop_length=256, win_length=1024, n_mel_channels=100, target_sample_rate=24000, mel_spec_type="vocos")
MARKER_KEY = "transformer.text_embed.text_embed.marker_vectors"
ACTIVE = ContextVar("f5_word_marker_call", default=None)

def digest(path):
    hash_ = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hash_.update(chunk)
    return hash_.hexdigest()

# emphasis_inference.py, SHA-256 5c2f7dd2192cdbf09e63e98d86364b8c9b360a5177ab75ed86b4aa1b77029934.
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

# dit.py, SHA-256 3d9b8b1da96899073201a660f71ad468cfeac54018336cfa110fa7ddbf4dc8eb.
class TextEmbedding(BaseTextEmbedding):
    def __init__(
        self, text_num_embeds, text_dim, mask_padding=True, average_upsampling=False, conv_layers=0, conv_mult=2
    ):
        nn.Module.__init__(self)
        self.text_embed = nn.Embedding(text_num_embeds + 1, text_dim)  # use 0 as filler token
        self.emo_proj = nn.Linear(1024, text_dim)  # utterance-level emotion embedding, emotional-vits style
        nn.init.zeros_(self.emo_proj.weight)  # zero init, starts as the pretrained model
        nn.init.zeros_(self.emo_proj.bias)
        self.emo_proj_frame = nn.Linear(1024, text_dim)  # second emotion input: the same vector at every frame
        nn.init.zeros_(self.emo_proj_frame.weight)  # zero init: weights trained without it give the same output
        nn.init.zeros_(self.emo_proj_frame.bias)
        # Preserve parameter allocation order of the supervised and first preference fits.
        self.ctrl_embed = nn.Embedding(N_CTRL_UNITS * 4, text_dim)
        self.ctrl_proj = nn.Linear(text_dim, text_dim, bias=False)
        nn.init.zeros_(self.ctrl_proj.weight)

        self.mask_padding = mask_padding  # mask filler and batch padding tokens or not
        self.average_upsampling = average_upsampling  # zipvoice-style text late average upsampling (after text encoder)
        if average_upsampling:
            assert mask_padding, "text_embedding_average_upsampling requires text_mask_padding to be True"

        if conv_layers > 0:
            self.extra_modeling = True
            self.precompute_max_pos = 8192  # 8192 is ~87.38s of 24khz audio; 4096 is ~43.69s of 24khz audio
            self.register_buffer("freqs_cis", precompute_freqs_cis(text_dim, self.precompute_max_pos), persistent=False)
            self.text_blocks = nn.Sequential(
                *[ConvNeXtV2Block(text_dim, text_dim * conv_mult) for _ in range(conv_layers)]
            )
        else:
            self.extra_modeling = False

    def forward(self, text, seq_len, drop_text=False, emo=None, ctrl=None):
        text = super().forward(text, seq_len, drop_text=drop_text, emo=emo)
        if ctrl is not None and not drop_text:
            ctrl = ctrl.to(device=text.device, dtype=torch.long)
            if ctrl.shape[1] < N_CTRL_UNITS:  # a request of the first three units: the others unspecified
                ctrl = F.pad(ctrl, (0, N_CTRL_UNITS - ctrl.shape[1]), value=CTRL_UNSPECIFIED)
            rows = ctrl + 4 * torch.arange(ctrl.shape[1], device=text.device)  # b u: the unit's four rows
            asked = (ctrl != CTRL_UNSPECIFIED).unsqueeze(-1).to(self.ctrl_embed.weight.dtype)  # b u 1: unspecified adds nothing
            frame_ctrl = self.ctrl_proj((self.ctrl_embed(rows) * asked).sum(1)).to(text.dtype).unsqueeze(1)  # b 1 d
            if torch.is_tensor(seq_len):
                valid_pos_mask = torch.arange(text.size(1), device=text.device)[None, :] < seq_len.to(text.device)[:, None]  # batch padding stays zero
                frame_ctrl = frame_ctrl * valid_pos_mask.unsqueeze(-1).to(frame_ctrl.dtype)
            text = text + frame_ctrl

        return text

class DiT(BaseDiT):
    def __init__(
        self,
        *,
        dim,
        depth=8,
        heads=8,
        dim_head=64,
        dropout=0.1,
        ff_mult=4,
        mel_dim=100,
        text_num_embeds=256,
        text_dim=None,
        text_mask_padding=True,
        text_embedding_average_upsampling=False,
        qk_norm=None,
        conv_layers=0,
        pe_attn_head=None,
        attn_backend="torch",  # "torch" | "flash_attn"
        attn_mask_enabled=False,
        long_skip_connection=False,
        checkpoint_activations=False,
    ):
        nn.Module.__init__(self)

        self.time_embed = TimestepEmbedding(dim)
        if text_dim is None:
            text_dim = mel_dim
        self.text_embed = TextEmbedding(
            text_num_embeds,
            text_dim,
            mask_padding=text_mask_padding,
            average_upsampling=text_embedding_average_upsampling,
            conv_layers=conv_layers,
        )
        self.input_embed = InputEmbedding(mel_dim, text_dim, dim)

        self.rotary_embed = RotaryEmbedding(dim_head)

        self.dim = dim
        self.depth = depth

        self.transformer_blocks = nn.ModuleList(
            [
                DiTBlock(
                    dim=dim,
                    heads=heads,
                    dim_head=dim_head,
                    ff_mult=ff_mult,
                    dropout=dropout,
                    qk_norm=qk_norm,
                    pe_attn_head=pe_attn_head,
                    attn_backend=attn_backend,
                    attn_mask_enabled=attn_mask_enabled,
                )
                for _ in range(depth)
            ]
        )
        self.long_skip_connection = nn.Linear(dim * 2, dim, bias=False) if long_skip_connection else None

        self.norm_out = AdaLayerNorm_Final(dim)  # final modulation
        self.proj_out = nn.Linear(dim, mel_dim)

        self.checkpoint_activations = checkpoint_activations

        self.initialize_weights()

    def get_input_embed(
        self,
        x,  # b n d
        cond,  # b n d
        text,  # b nt
        drop_audio_cond: bool = False,
        drop_text: bool = False,
        cache: bool = True,
        audio_mask: bool["b n"] | None = None,
        emo=None,  # emotion embedding, b 1024
        ctrl=None,  # control input, b u (u <= N_CTRL_UNITS)
    ):
        if self.text_uncond is None or self.text_cond is None or not cache:
            if audio_mask is None:
                seq_len = x.shape[1]
            else:
                seq_len = audio_mask.sum(dim=1)  # per-sample valid speech length
            text_embed = self.text_embed(text, seq_len=seq_len, drop_text=drop_text, emo=emo, ctrl=ctrl)
            if cache:
                if drop_text:
                    self.text_uncond = text_embed
                else:
                    self.text_cond = text_embed

        if cache:
            if drop_text:
                text_embed = self.text_uncond
            else:
                text_embed = self.text_cond

        x = self.input_embed(x, cond, text_embed, drop_audio_cond=drop_audio_cond, audio_mask=audio_mask)

        return x

    def forward(
        self,
        x: float["b n d"],  # nosied input audio
        cond: float["b n d"],  # masked cond audio
        text: int["b nt"],  # text
        time: float["b"] | float[""],  # time step
        mask: bool["b n"] | None = None,
        drop_audio_cond: bool = False,  # cfg for cond audio
        drop_text: bool = False,  # cfg for text
        cfg_infer: bool = False,  # cfg inference, pack cond & uncond forward
        cache: bool = False,
        emo=None,  # emotion embedding, b 1024
        ctrl=None,  # control input, b u (u <= N_CTRL_UNITS)
    ):
        batch, seq_len = x.shape[0], x.shape[1]
        if time.ndim == 0:
            time = time.repeat(batch)

        # t: conditioning time, text: text, x: noised audio + cond audio + text
        t = self.time_embed(time)
        if cfg_infer:  # pack cond & uncond forward: b n d -> 2b n d
            x_cond = self.get_input_embed(
                x, cond, text, drop_audio_cond=False, drop_text=False, cache=cache, audio_mask=mask, emo=emo, ctrl=ctrl
            )
            x_uncond = self.get_input_embed(
                x, cond, text, drop_audio_cond=True, drop_text=True, cache=cache, audio_mask=mask, emo=emo, ctrl=ctrl
            )
            x = torch.cat((x_cond, x_uncond), dim=0)
            t = torch.cat((t, t), dim=0)
            mask = torch.cat((mask, mask), dim=0) if mask is not None else None
        else:
            x = self.get_input_embed(
                x,
                cond,
                text,
                drop_audio_cond=drop_audio_cond,
                drop_text=drop_text,
                cache=cache,
                audio_mask=mask,
                emo=emo,
                ctrl=ctrl,
            )

        rope = self.rotary_embed.forward_from_seq_len(seq_len)

        if self.long_skip_connection is not None:
            residual = x

        for block in self.transformer_blocks:
            if self.checkpoint_activations:
                # https://pytorch.org/docs/stable/checkpoint.html#torch.utils.checkpoint.checkpoint
                x = torch.utils.checkpoint.checkpoint(self.ckpt_wrapper(block), x, t, mask, rope, use_reentrant=False)
            else:
                x = block(x, t, mask=mask, rope=rope)

        if self.long_skip_connection is not None:
            x = self.long_skip_connection(torch.cat((x, residual), dim=-1))

        x = self.norm_out(x, t)
        output = self.proj_out(x)

        return output

# cfm.py, SHA-256 cdc653d6cddc36364474352c4d201cfb086ea5ef597877838e328c80579334ac.
class TrainingFlow(BaseFlow):
    def __init__(self, *args, ctrl_drop_prob=0., **kwargs):
        super().__init__(*args, **kwargs)
        self.ctrl_drop_prob = ctrl_drop_prob

    def forward(
        self,
        inp: float["b n d"] | float["b nw"],  # mel or raw wave
        text: int["b nt"] | list[str],
        *,
        lens: int["b"] | None = None,
        noise_scheduler: str | None = None,
        emo=None,  # emotion embedding, b 1024
        prompt_frames=None,  # b, length of a separate prompt utterance in front; everything after it is masked
        ctrl=None,  # control input, b u
    ):
        # handle raw wave
        if inp.ndim == 2:
            inp = self.mel_spec(inp)
            inp = inp.permute(0, 2, 1)
            assert inp.shape[-1] == self.num_channels

        batch, seq_len, dtype, device, _σ1 = *inp.shape[:2], inp.dtype, self.device, self.sigma

        # handle text as string
        if isinstance(text, list):
            if exists(self.vocab_char_map):
                text = list_str_to_idx(text, self.vocab_char_map).to(device)
            else:
                text = list_str_to_tensor(text).to(device)
            assert text.shape[0] == batch

        # lens and mask
        if not exists(lens):  # if lens not acquired by trainer from collate_fn
            lens = torch.full((batch,), seq_len, device=device)
        mask = lens_to_mask(lens, length=seq_len)

        # get a random span to mask out for training conditionally
        frac_lengths = torch.zeros((batch,), device=self.device).float().uniform_(*self.frac_lengths_mask)
        rand_span_mask = mask_from_frac_lengths(lens, frac_lengths)
        if exists(prompt_frames):  # mask the whole target, keep the whole prompt
            rand_span_mask = torch.arange(seq_len, device=device)[None, :] >= prompt_frames.to(device)[:, None]

        if exists(mask):
            rand_span_mask &= mask

        # mel is x1
        x1 = inp

        # x0 is gaussian noise
        x0 = torch.randn_like(x1)

        # time step
        time = torch.rand((batch,), dtype=dtype, device=self.device)
        # TODO. noise_scheduler

        # sample xt (φ_t(x) in the paper)
        t = time.unsqueeze(-1).unsqueeze(-1)
        φ = (1 - t) * x0 + t * x1
        flow = x1 - x0

        # only predict what is within the random mask span for infilling
        cond = torch.where(rand_span_mask[..., None], torch.zeros_like(x1), x1)

        # transformer and cfg training with a drop rate
        drop_audio_cond = random() < self.audio_drop_prob  # p_drop in voicebox paper
        if random() < self.cond_drop_prob:  # p_uncond in voicebox paper
            drop_audio_cond = True
            drop_text = True
        else:
            drop_text = False
        if self.emo_drop_prob > 0 and exists(emo) and not drop_text and random() < self.emo_drop_prob:
            emo = None  # no random draw at 0, so runs without it stay unchanged
        if exists(ctrl) and self.ctrl_drop_prob > 0:  # unit by unit, so that partial requests are learned
            ctrl = torch.where(torch.rand(ctrl.shape, device=ctrl.device) < self.ctrl_drop_prob, torch.full_like(ctrl, 3), ctrl)

        # apply mask will use more memory; might adjust batchsize or batchsampler long sequence threshold
        pred = self.transformer(
            x=φ,
            cond=cond,
            text=text,
            time=time,
            drop_audio_cond=drop_audio_cond,
            drop_text=drop_text,
            mask=mask,
            emo=emo,
            ctrl=ctrl,
        )

        # flow matching loss
        loss = F.mse_loss(pred, flow, reduction="none")
        loss = loss[rand_span_mask]

        return loss.mean(), cond, pred

# marker_model.py, SHA-256 ee7d144ff37173b76ab6e9b3381c6b7e36d808781808672d839117aa63655ef5.
class CharacterEmbedding(torch.nn.Embedding):
    """The existing vocabulary weight plus two positional parameters with no bias."""
    def __init__(self, base):
        super().__init__(base.num_embeddings, base.embedding_dim, padding_idx=base.padding_idx, _weight=base.weight)
        self.weight = base.weight
        self.marker_vectors = torch.nn.Parameter(base.weight.new_zeros(2, base.embedding_dim))

    def forward(self, token_ids):
        output = super().forward(token_ids)
        state = ACTIVE.get()
        if state is None or state[0] is not self:
            return output
        mask = state[1]
        if token_ids.shape[0] != mask.shape[0]:
            raise ValueError("Text and marker batch sizes differ")
        n = min(token_ids.shape[1], mask.shape[1])
        if n == 0:
            return output
        # The active DiT replaces every text ID by filler zero for its textless
        # branch. Real token IDs have already been shifted by one.
        mask = mask[:, :n].to(device=token_ids.device, dtype=output.dtype)
        mask = mask * token_ids[:, :n].ne(0).unsqueeze(-1)
        addition = mask @ self.marker_vectors.to(output.dtype)
        if n < token_ids.shape[1]:
            addition = torch.nn.functional.pad(addition, (0, 0, 0, token_ids.shape[1]-n))
        return output + addition

class WordMarkerCFM(TrainingFlow):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        text = self.transformer.text_embed
        text.text_embed = CharacterEmbedding(text.text_embed)

    @contextmanager
    def marker_scope(self, mask):
        embedding = self.transformer.text_embed.text_embed
        token = ACTIVE.set(None if mask is None else (embedding, mask))
        try:
            yield
        finally:
            ACTIVE.reset(token)

    def validate(self, mask, text, lengths=None):
        if mask is None:
            return
        if not torch.is_tensor(mask) or mask.ndim != 3 or mask.shape[2] != 2 or mask.shape[0] != len(text):
            raise ValueError("Expected a batch by token by two marker mask")
        if not torch.all((mask == 0) | (mask == 1)):
            raise ValueError("Marker mask must be binary")
        if isinstance(text, list):
            token_lengths = torch.tensor([len(row) for row in text], device=mask.device)
        elif torch.is_tensor(text) and text.ndim == 2:
            token_lengths = (text != -1).sum(dim=1).to(mask.device)
        else:
            raise ValueError("Missing or invalid text")
        if mask.shape[1] != (text.shape[1] if torch.is_tensor(text) else max(map(len, text))):
            raise ValueError("Marker mask must cover exactly the supplied token width")
        if lengths is not None:
            token_lengths = torch.minimum(token_lengths, torch.as_tensor(lengths, device=mask.device))
        invalid = torch.arange(mask.shape[1], device=mask.device)[None, :] >= token_lengths[:, None]
        if (mask.bool() & invalid.unsqueeze(-1)).any():
            raise ValueError("A marker falls in padding or behind the generated sequence")

    def forward(self, inp, text, *, marker_mask=None, **kwargs):
        self.validate(marker_mask, text, kwargs.get("lens"))
        with self.marker_scope(marker_mask):
            return super().forward(inp, text, **kwargs)

    def field(self, *, marker_mask=None, **kwargs):
        self.validate(marker_mask, kwargs["text"], kwargs["x"].shape[1])
        with self.marker_scope(marker_mask):
            return self.transformer(**kwargs)

def build_model(marked=True, training=False, *, vocab_path):
    cfg = OmegaConf.load(str(files("f5_tts").joinpath("configs/F5TTS_v1_Base.yaml")))
    arch = OmegaConf.to_container(cfg.model.arch)
    arch["checkpoint_activations"] = training
    vocab = read_vocabulary(vocab_path)
    size = len(vocab)
    return (WordMarkerCFM if marked else TrainingFlow)(
        transformer=DiT(**arch, text_num_embeds=size, mel_dim=100), mel_spec_kwargs=MEL, vocab_char_map=vocab,
        emo_drop_prob=0.1, ctrl_drop_prob=0.3)

def build_marked_model(vocab_path):
    return build_model(training=False, vocab_path=vocab_path)

def load_strict(model, state, *, old_checkpoint):
    expected = model.state_dict()
    missing = set(expected) - set(state)
    permitted = {MARKER_KEY} if old_checkpoint and MARKER_KEY in expected else set()
    extra = set(state) - set(expected)
    if missing != permitted or extra:
        raise ValueError(f"Checkpoint key mismatch, missing={sorted(missing)}, unexpected={sorted(extra)}")
    checked = dict(state)
    for name in set(state) & set(expected):
        if state[name].shape != expected[name].shape:
            # The active repository's documented 3-to-5-unit compatibility. Two
            # extra units are permanently unspecified in all marker-stage runs.
            if (old_checkpoint and name == "transformer.text_embed.ctrl_embed.weight"
                and state[name].shape == (12, expected[name].shape[1]) and expected[name].shape[0] == 20):
                checked[name] = torch.cat((state[name], state[name].new_zeros(8,state[name].shape[1])))
            else:
                raise ValueError(f"Checkpoint shape mismatch: {name}")
    if permitted:
        checked[MARKER_KEY] = torch.zeros_like(expected[MARKER_KEY])
    model.load_state_dict(checked, strict=True)

def check_checkpoint(path, *, stage):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(state, dict) or not isinstance(state.get("step"), int):
        raise ValueError("Missing training step in checkpoint")
    if stage == "start" and (state["step"] != 8000 or MARKER_KEY in state["model_state_dict"]):
        raise ValueError("The supervised 8,000-update starting checkpoint is required")
    if stage == "marker" and (MARKER_KEY not in state["model_state_dict"] or state.get("marker_schema") != 1):
        raise ValueError("This is not a recorded two-marker checkpoint")
    return state
