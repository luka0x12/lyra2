# lyra2/model.py - Lyra-2 SPAN
"""Three receptive-field widths in one stack.

Lower layers: causal depthwise conv (span 4) + SwiGLU. No attention.
Upper layers: GQA attention, sliding window on three of every four,
global on the fourth. RoPE, QK-norm.
Every residual branch scaled by a learned gate initialised at 1/sqrt(L).

Local layers use the native FlashAttention window on CUDA. Global layers
stay on causal SDPA.

forward() returns the final hidden state, never logits. At T=8192 and
V=32768 a full logit tensor is 537 MB, so the head belongs in the loss,
chunked over tokens. See train.chunked_lm_loss.

Generation passes a cache dict through forward: conv layers keep their last
k-1 inputs, attention layers append K/V (windowed layers keep only the last
`window` entries). RoPE positions come from cache["offset"].
"""
import math
from dataclasses import dataclass
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from torch.nn.attention.varlen import varlen_attn
except ImportError:  # training-only path; inference never reaches it
    varlen_attn = None
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts


@dataclass
class Lyra2Config:
    vocab_size: int = 32768
    block_size: int = 8192
    n_layer: int = 24
    n_conv: int = 6
    n_embd: int = 1280
    head_dim: int = 128
    n_kv_head: int = 2
    mlp_hidden: int = 3584
    window: int = 512
    conv_kernel: int = 4
    rope_base: float = 10000.0
    norm_eps: float = 1e-5
    ckpt_stride: int = 1

    @property
    def n_head(self):
        assert self.n_embd % self.head_dim == 0
        return self.n_embd // self.head_dim


def _sdpa(q, k, v, **kw):
    return F.scaled_dot_product_attention(q, k, v, enable_gqa=True, **kw)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dt)


class Rotary(nn.Module):
    """base 10000 gives a lowest-frequency period of 62832 tokens, far past
    8192, so no interpolation or NTK scaling is needed at this context."""

    def __init__(self, dim, base, max_len):
        super().__init__()
        inv = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        t = torch.arange(max_len).float()
        f = torch.outer(t, inv)
        self.register_buffer("cos", f.cos(), persistent=False)
        self.register_buffer("sin", f.sin(), persistent=False)

    def forward(self, x, offset=0):
        T = x.size(-2)
        c = self.cos[offset:offset + T].to(x.dtype)
        s = self.sin[offset:offset + T].to(x.dtype)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg, global_attn):
        super().__init__()
        self.nh, self.nkv, self.dh = cfg.n_head, cfg.n_kv_head, cfg.head_dim
        self.window = 0 if global_attn else cfg.window
        self.q = nn.Linear(cfg.n_embd, self.nh * self.dh, bias=False)
        self.k = nn.Linear(cfg.n_embd, self.nkv * self.dh, bias=False)
        self.v = nn.Linear(cfg.n_embd, self.nkv * self.dh, bias=False)
        self.o = nn.Linear(self.nh * self.dh, cfg.n_embd, bias=False)
        self.qn = RMSNorm(self.dh, cfg.norm_eps)
        self.kn = RMSNorm(self.dh, cfg.norm_eps)
        self.rot = Rotary(self.dh, cfg.rope_base, cfg.block_size)

    def _shape(self, t, B, T, heads):
        return t.view(B, T, heads, self.dh).transpose(1, 2)

    def forward(self, x, cache=None, offset=0):
        B, T, _ = x.shape
        q = self.qn(self._shape(self.q(x), B, T, self.nh))
        k = self.kn(self._shape(self.k(x), B, T, self.nkv))
        v = self._shape(self.v(x), B, T, self.nkv)
        q, k = self.rot(q, offset), self.rot(k, offset)

        if cache is not None and "k" in cache:
            k = torch.cat((cache["k"], k), dim=2)
            v = torch.cat((cache["v"], v), dim=2)

        if T == 1:
            # single decode step attends to everything kept in the cache;
            # is_causal here would mask all keys except the first. Trim to
            # the window first: the cache holds `window` keys ending at t-1,
            # so after appending token t the oldest entry is one too far
            if self.window and k.size(2) > self.window:
                k, v = k[:, :, -self.window:], v[:, :, -self.window:]
            y = _sdpa(q, k, v)
        elif (cache is not None and offset > 0) or (not q.is_cuda and self.window and T > self.window):
            # multi-token prefill onto a non-empty cache (a later chat turn):
            # keys are the tail of the absolute sequence, so build the
            # bottom-right aligned band. CPU uses this path for windows too.
            kv = k.size(2)
            a = torch.arange(T, device=x.device)[:, None]
            b = torch.arange(kv, device=x.device)[None, :]
            allow = b <= a + kv - T
            if self.window:
                allow &= b > a + kv - T - self.window
            y = _sdpa(q, k, v, attn_mask=allow)
        elif self.window == 0 or T <= self.window:
            y = _sdpa(q, k, v, is_causal=True)
        else:
            # Flash counts the current key in addition to its left radius.
            ends = torch.arange(B + 1, device=x.device, dtype=torch.int32) * T
            packed = [z.transpose(1, 2).flatten(0, 1) for z in (q, k, v)]
            y = varlen_attn(*packed, ends, ends, T, T,
                            window_size=(self.window - 1, 0), enable_gqa=True)
            y = self._shape(y, B, T, self.nh)

        if cache is not None:
            # trim only after the output is computed: a prefill longer than
            # the window still needs its full K/V under the T-by-T mask
            if self.window and k.size(2) > self.window:
                k, v = k[:, :, -self.window:], v[:, :, -self.window:]
            cache["k"], cache["v"] = k, v
        return self.o(y.transpose(1, 2).reshape(B, T, self.nh * self.dh))


class CausalConv(nn.Module):
    """Depthwise over time, then pointwise over channels. Left pad only,
    so position t never sees t+1. Generation carries the last k-1 inputs
    in the cache instead of zero padding."""

    def __init__(self, cfg):
        super().__init__()
        self.k = cfg.conv_kernel
        self.d = cfg.n_embd
        self.weight = nn.Parameter(torch.randn(self.d, 1, self.k) * 0.02)
        self.proj = nn.Linear(self.d, self.d, bias=False)

    def forward(self, x, cache=None):
        h = x.transpose(1, 2)
        if cache is None:
            h = F.pad(h, (self.k - 1, 0))
        else:
            if "h" in cache:
                h = torch.cat((cache["h"], h), dim=2)
            else:
                h = F.pad(h, (self.k - 1, 0))
            cache["h"] = h[:, :, -(self.k - 1):]
        h = F.conv1d(h, self.weight, groups=self.d)
        return self.proj(h.transpose(1, 2))


class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.w1 = nn.Linear(cfg.n_embd, cfg.mlp_hidden, bias=False)
        self.w2 = nn.Linear(cfg.n_embd, cfg.mlp_hidden, bias=False)
        self.w3 = nn.Linear(cfg.mlp_hidden, cfg.n_embd, bias=False)

    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class Block(nn.Module):
    def __init__(self, cfg, index):
        super().__init__()
        self.ln1 = RMSNorm(cfg.n_embd, cfg.norm_eps)
        if index < cfg.n_conv:
            self.mix = CausalConv(cfg)
        else:
            j = index - cfg.n_conv
            self.mix = Attention(cfg, global_attn=(j % 4 == 3))
        self.ln2 = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.mlp = SwiGLU(cfg)
        s = 1.0 / math.sqrt(cfg.n_layer)
        self.g1 = nn.Parameter(torch.tensor(s))
        self.g2 = nn.Parameter(torch.tensor(s))

    def forward(self, x, cache=None, offset=0):
        if isinstance(self.mix, CausalConv):
            m = self.mix(self.ln1(x), cache)
        else:
            m = self.mix(self.ln1(x), cache, offset)
        x = x + self.g1 * m
        return x + self.g2 * self.mlp(self.ln2(x))


def _save_policy(hidden, ctx, op, *args, **kwargs):
    # A down projection saves only 1280 channels but avoids replaying the
    # 3584-wide product for the residual gate's gradient.
    if op in (torch.ops.aten._scaled_dot_product_flash_attention.default,
              torch.ops.torch_attn._varlen_attn.default):
        return CheckpointPolicy.MUST_SAVE
    if op is torch.ops.aten.mm.default and args[0].size(-1) == hidden:
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


def _train_block(block, x, recompute, context=None):
    if recompute:
        if context is not None:
            return checkpoint(block, x, use_reentrant=False, preserve_rng_state=False,
                              context_fn=context)
        # SPAN blocks have no dropout or other random operations.
        return checkpoint(block, x, use_reentrant=False, preserve_rng_state=False)
    return block(x)


class Lyra2(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layer)])
        self.ln_f = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.apply(self._init)
        self._train_block = _train_block

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def head(self, hidden):
        return hidden @ self.wte.weight.T

    def init_cache(self):
        return {"offset": 0, "layers": [{} for _ in self.blocks]}

    def compile_blocks(self, full_recompute=False, dynamic=False):
        # Return gradients to AccumulateGrad one block at a time. A single
        # compiled backward holds all 24 blocks' outputs until it returns.
        run = _train_block
        if self.wte.weight.is_cuda and not full_recompute:
            policy = partial(_save_policy, self.cfg.mlp_hidden)
            run = partial(run, context=partial(create_selective_checkpoint_contexts, policy))
        self._train_block = torch.compile(run, dynamic=dynamic)

    def forward(self, idx, cache=None):
        # Embedding bypasses autocast, so explicitly match the residual stream.
        x = self.wte(idx)
        if idx.is_cuda and torch.is_autocast_enabled():
            x = x.to(torch.get_autocast_dtype('cuda'))
        T = idx.size(1)
        offset = cache["offset"] if cache is not None else 0
        stride = self.cfg.ckpt_stride
        for i, b in enumerate(self.blocks):
            if self.training and cache is None:
                x = self._train_block(b, x, bool(stride and i % stride == 0))
            elif cache is None:
                x = b(x)
            else:
                x = b(x, cache["layers"][i], offset)
        if cache is not None:
            cache["offset"] += T
        return self.ln_f(x)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())
