"""Single-sequence Neo-Omni v1 inference layers."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

flex = torch.compile(flex_attention)


def angles(position, width, base):
    frequency = 1 / base ** (torch.arange(0, width, 2, device=position.device).float() / width)
    phase = torch.outer(position.float(), frequency)
    return phase.cos(), phase.sin()


def spatial_rotation(x, position, base):
    cos, sin = angles(position, x.size(-1), base)
    even, odd = x.float()[..., ::2], x.float()[..., 1::2]
    return torch.stack((even * cos - odd * sin, odd * cos + even * sin), -1).flatten(-2)


class Vision(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.base = cfg.rope_theta_vision
        self.patch_embedding = nn.Conv2d(3, cfg.hidden_size, 16, stride=16)
        self.dense_embedding = nn.Conv2d(cfg.hidden_size, cfg.llm_hidden_size, 2, stride=2)

    def forward(self, image):
        patches = F.gelu(self.patch_embedding(image)).movedim(0, -1)
        height, width, channels = patches.shape
        index = torch.arange(height * width, device=image.device)
        y, x = index // width, index % width
        left, right = patches.reshape(-1, channels).chunk(2, -1)
        rotated = torch.cat((spatial_rotation(left, x, self.base),
                             spatial_rotation(right, y, self.base)), -1).to(image)
        grid = rotated.view(height, width, channels).movedim(-1, 0)
        return self.dense_embedding(grid).flatten(1).T


class Audio(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        channels = cfg.downsample_hidden_size
        self.conv2d1 = nn.Conv2d(1, channels, 3, stride=(2, 2), padding=1)
        self.conv2d2 = nn.Conv2d(channels, channels, 3, stride=(2, 2), padding=1)
        self.conv2d3 = nn.Conv2d(channels, channels, 3, stride=(2, 1), padding=1)
        self.conv_out = nn.Linear(channels * 16, cfg.hidden_size, bias=False)
        self.proj1 = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.proj2 = nn.Linear(cfg.hidden_size, cfg.llm_hidden_size)

    def forward(self, fbank):
        x = fbank.T[None, None]
        for conv in (self.conv2d1, self.conv2d2, self.conv2d3):
            x = F.gelu(conv(x))
        x = self.conv_out(x[0].permute(2, 0, 1).flatten(1))
        steps, width = x.shape
        scale = -math.log(10000) / (width // 2 - 1)
        phase = torch.outer(torch.arange(steps, device=x.device).float(),
                            (torch.arange(width // 2, device=x.device).float() * scale).exp())
        x = x + torch.cat((phase.sin(), phase.cos()), 1).to(x)
        return self.proj2(F.gelu(self.proj1(x)))


class RMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        y = x.float()
        return self.weight * (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)).to(x)


def rotary_tables(positions, cfg, dtype):
    tables = []
    for axis, pos in enumerate(positions.T):
        width = cfg.head_dim if axis == 0 else cfg.head_dim // 2
        base = cfg.rope_theta if axis == 0 else cfg.rope_theta_hw
        tables.append(tuple(t.repeat(1, 2).to(dtype) for t in angles(pos, width, base)))
    return tables


def rotate(x, table):
    cos, sin = table
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


def attention_mask(groups):
    """Causal attention, with bidirectional attention inside each image."""
    def allowed(batch, head, q, k):
        return (q >= k) | ((groups[q] > 0) & (groups[q] == groups[k]))

    size = len(groups)
    if groups.is_cuda:
        groups = F.pad(groups, (0, -size % 128))
        return create_block_mask(allowed, None, None, len(groups), len(groups), device=groups.device)
    i = torch.arange(size)
    return allowed(None, None, i[:, None], i[None, :])


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.dim = cfg.head_dim
        for name, heads in (("q", cfg.num_attention_heads), ("k", cfg.num_key_value_heads)):
            for suffix in ("_proj", "_proj_hw"):
                setattr(self, name + suffix, nn.Linear(cfg.hidden_size, heads * self.dim, bias=False))
            for suffix, width in (("_norm", self.dim), ("_norm_h", self.dim // 2), ("_norm_w", self.dim // 2)):
                setattr(self, name + suffix, RMSNorm(width, cfg.rms_norm_eps))
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.num_key_value_heads * self.dim, bias=False)
        self.o_proj = nn.Linear(cfg.num_attention_heads * self.dim, cfg.hidden_size, bias=False)

    def forward(self, x, tables, mask, past):
        def heads(z):
            return z.view(1, len(x), -1, self.dim).transpose(1, 2)

        def project(linear, spatial, norm, norm_h, norm_w):
            h, w = heads(spatial(x)).chunk(2, -1)
            parts = norm(heads(linear(x))), norm_h(h), norm_w(w)
            return torch.cat([rotate(p, t) for p, t in zip(parts, tables)], -1)

        q = project(self.q_proj, self.q_proj_hw, self.q_norm, self.q_norm_h, self.q_norm_w)
        k = project(self.k_proj, self.k_proj_hw, self.k_norm, self.k_norm_h, self.k_norm_w)
        v = heads(self.v_proj(x))
        if past is not None:
            k = torch.cat((past[0], k), 2)
            v = torch.cat((past[1], v), 2)
        # The spatial projections double Q/K width, but the scale uses the temporal width.
        scale = self.dim ** -0.5
        if x.is_cuda:
            pad = -len(x) % 128 if mask is not None else 0
            args = [F.pad(z, (0, 0, 0, pad)) if pad else z for z in (q, k, v)]
            out = flex(*args, block_mask=mask, enable_gqa=True, scale=scale)[:, :, :len(x)]
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True, scale=scale)
        return self.o_proj(out.transpose(1, 2).reshape(len(x), -1)), (k, v)


class Layer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.mlp.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.mlp.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x, tables, mask, past):
        attention, cache = self.self_attn(self.input_layernorm(x), tables, mask, past)
        x = x + attention
        y = self.post_attention_layernorm(x)
        return x + self.mlp.down_proj(F.silu(self.mlp.gate_proj(y)) * self.mlp.up_proj(y)), cache


class Decoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(Layer(cfg) for _ in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, x, positions, mask, cache):
        tables = rotary_tables(positions, self.cfg, x.dtype)
        for i, layer in enumerate(self.layers):
            x, cache[i] = layer(x, tables, mask, cache[i])
        return self.norm(x[-1:])
