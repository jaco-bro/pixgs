"""
pixgs_mini.py - a single-file PyTorch skeleton of PixGS: Pixel-Space Diffusion for Direct 3D Gaussian Splat Generation (arXiv:2607.01803)

Copyright © 2026 J Joe
"""

from __future__ import annotations
import argparse
import math
import os
import struct
import time
from dataclasses import dataclass, field
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    import lpips as _lpips_mod
except Exception:
    _lpips_mod = None
try:
    from gsplat import rasterization as _gsplat_rasterization
except Exception:
    _gsplat_rasterization = None

@dataclass
class Config:
    n_views: int = 4
    grid: int = 32
    patch: int = 8
    g_channels: int = 12
    plucker_ch: int = 6
    dim: int = 256
    n_heads: int = 8
    n_layers: int = 6
    head: str = 'field'
    field_hidden: int = 48
    pe_freqs: int = 4
    n_classes: int = 4
    cond_drop: float = 0.1
    use_image_cond: bool = False
    fov_deg: float = 50.0
    radius: float = 1.9
    elev_deg: float = 12.0
    near: float = 0.6
    far: float = 3.4
    scale_min: float = 0.003
    scale_max: float = 0.25
    act_gain: float = 2.0
    bg: float = 1.0
    w_fm: float = 1.0
    w_app: float = 1.0
    w_lpips: float = 0.5
    w_geo_d: float = 0.2
    w_geo_n: float = 0.2
    w_log: float = 1.0
    log_sigmas: tuple = (1.0, 2.0, 3.0)
    log_weights: tuple = (0.05, 0.1, 0.15)
    w_rot: float = 1.0
    render_scale: int = 2
    steps: int = 3000
    phase_fracs: tuple = (0.25, 0.25, 0.5)
    batch: int = 4
    lr: float = 0.0001
    sample_steps: int = 25
    cfg_scale: float = 3.0
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    renderer: str = 'naive'
    out_dir: str = 'out_pixgs_mini'

    @property
    def in_channels(self) -> int:
        return self.g_channels + self.plucker_ch

    @property
    def render_hw(self) -> int:
        return self.grid * self.render_scale
SL_RGB = slice(0, 3)
SL_SCALE = slice(3, 6)
SL_ROT = slice(6, 10)
SL_OPA = slice(10, 11)
SL_DEPTH = slice(11, 12)

def look_at(pos: torch.Tensor, target: torch.Tensor, up=None) -> torch.Tensor:
    if up is None:
        up = torch.tensor([0.0, 1.0, 0.0], dtype=pos.dtype)
    z = F.normalize(target - pos, dim=0)
    x = F.normalize(torch.linalg.cross(up, z), dim=0)
    y = torch.linalg.cross(z, x)
    c2w = torch.eye(4, dtype=pos.dtype)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = (x, y, z, pos)
    return c2w

def orbit_cameras(cfg: Config, n: int | None=None, device='cpu'):
    n = n or cfg.n_views
    elev = math.radians(cfg.elev_deg)
    c2ws = []
    for i in range(n):
        az = 2 * math.pi * i / n
        pos = torch.tensor([cfg.radius * math.cos(elev) * math.sin(az), cfg.radius * math.sin(elev), cfg.radius * math.cos(elev) * math.cos(az)])
        c2ws.append(look_at(pos, torch.zeros(3)))
    c2w = torch.stack(c2ws).to(device)
    f = 0.5 * cfg.grid / math.tan(0.5 * math.radians(cfg.fov_deg))
    K = torch.tensor([[f, 0, cfg.grid / 2], [0, f, cfg.grid / 2], [0, 0, 1.0]], device=device).expand(n, 3, 3).clone()
    return (c2w, K)

def pixel_grid(h, w, device):
    v, u = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing='ij')
    return (u.float() + 0.5, v.float() + 0.5)

def plucker_rays(c2w, K, h, w):
    V = c2w.shape[0]
    u, v = pixel_grid(h, w, c2w.device)
    uv1 = torch.stack([u, v, torch.ones_like(u)], 0).reshape(3, -1)
    Kinv = torch.linalg.inv(K)
    d_cam = Kinv @ uv1
    d_world = F.normalize(c2w[:, :3, :3] @ d_cam, dim=1)
    o = c2w[:, :3, 3:4].expand_as(d_world)
    moment = torch.linalg.cross(o, d_world, dim=1)
    return torch.cat([moment, d_world], 1).reshape(V, 6, h, w)

def unproject_depth(depth, c2w, K):
    V, _, h, w = depth.shape
    u, v = pixel_grid(h, w, depth.device)
    uv1 = torch.stack([u, v, torch.ones_like(u)], 0).reshape(1, 3, -1)
    pts_cam = torch.linalg.inv(K) @ uv1 * depth.reshape(V, 1, -1)
    pts_w = c2w[:, :3, :3] @ pts_cam + c2w[:, :3, 3:4]
    return pts_w.transpose(1, 2)

def _sig(x, gain):
    return torch.sigmoid(gain * x)

def _inv_sig(p, gain, eps=0.05):
    p = p.clamp(eps, 1 - eps)
    return torch.log(p / (1 - p)) / gain

def activate_splats(raw, cfg: Config, c2w, K):
    V, g, h, w = raw.shape
    rgb = _sig(raw[:, SL_RGB], cfg.act_gain)
    scale = torch.exp(math.log(cfg.scale_min) + _sig(raw[:, SL_SCALE], cfg.act_gain) * (math.log(cfg.scale_max) - math.log(cfg.scale_min)))
    quat_raw = raw[:, SL_ROT]
    opa = _sig(raw[:, SL_OPA], cfg.act_gain)
    depth = cfg.near + _sig(raw[:, SL_DEPTH], cfg.act_gain) * (cfg.far - cfg.near)
    means = unproject_depth(depth, c2w, K).reshape(-1, 3)

    def flat(t):
        return t.permute(0, 2, 3, 1).reshape(-1, t.shape[1])
    quats = F.normalize(flat(quat_raw), dim=-1)
    return dict(means=means, quats=quats, scales=flat(scale), opacities=flat(opa).squeeze(-1), colors=flat(rgb), quat_raw=flat(quat_raw))

def rgbd_to_raw_labels(rgb, depth, mask, cfg: Config):
    V, _, h, w = rgb.shape
    gain = cfg.act_gain
    f = 0.5 * cfg.grid / math.tan(0.5 * math.radians(cfg.fov_deg))
    foot = depth / f * 0.9
    s01 = ((torch.log(foot.clamp_min(1e-06)) - math.log(cfg.scale_min)) / (math.log(cfg.scale_max) - math.log(cfg.scale_min))).clamp(0.02, 0.98)
    d01 = ((depth - cfg.near) / (cfg.far - cfg.near)).clamp(0.02, 0.98)
    raw = torch.zeros(V, cfg.g_channels, h, w, device=rgb.device)
    raw[:, SL_RGB] = _inv_sig(rgb, gain)
    raw[:, SL_SCALE] = _inv_sig(s01, gain).expand(-1, 3, -1, -1)
    raw[:, SL_ROT][:, 0:1] = 1.0
    raw[:, SL_OPA] = _inv_sig(torch.where(mask > 0.5, 0.95, 0.05) * torch.ones_like(mask), gain)
    raw[:, SL_DEPTH] = _inv_sig(torch.where(mask > 0.5, d01, 0.95 * torch.ones_like(d01)), gain)
    return raw

def quat_to_rotmat(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)

class NaiveRenderer:

    def __init__(self, blur=0.3, chunk=16384):
        self.blur, self.chunk = (blur, chunk)

    def __call__(self, splats, c2w, K, h, w, bg=1.0):
        dev = splats['means'].device
        w2c = torch.linalg.inv(c2w)
        R, t = (w2c[:3, :3], w2c[:3, 3])
        Xc = splats['means'] @ R.T + t
        z = Xc[:, 2].clamp_min(0.0001)
        Rg = quat_to_rotmat(splats['quats'])
        M = Rg * splats['scales'][:, None, :]
        cov_w = M @ M.transpose(1, 2)
        cov_c = R @ cov_w @ R.T
        fx, fy, cx, cy = (K[0, 0], K[1, 1], K[0, 2], K[1, 2])
        J = torch.zeros(Xc.shape[0], 2, 3, device=dev)
        J[:, 0, 0] = fx / z
        J[:, 0, 2] = -fx * Xc[:, 0] / z ** 2
        J[:, 1, 1] = fy / z
        J[:, 1, 2] = -fy * Xc[:, 1] / z ** 2
        cov2d = J @ cov_c @ J.transpose(1, 2)
        cov2d[:, 0, 0] += self.blur
        cov2d[:, 1, 1] += self.blur
        a, b, c = (cov2d[:, 0, 0], cov2d[:, 0, 1], cov2d[:, 1, 1])
        det = (a * c - b * b).clamp_min(1e-08)
        conA, conB, conC = (c / det, -b / det, a / det)
        mean2d = torch.stack([fx * Xc[:, 0] / z + cx, fy * Xc[:, 1] / z + cy], -1)
        vis = (z > 0.001).float()
        opa = splats['opacities'] * vis
        order = torch.argsort(z)
        mean2d, z_s = (mean2d[order], z[order])
        conA, conB, conC = (conA[order], conB[order], conC[order])
        opa_s, col_s = (opa[order], splats['colors'][order])
        u, v = pixel_grid(h, w, dev)
        px = torch.stack([u, v], -1).reshape(-1, 2)
        rgb = torch.zeros(px.shape[0], 3, device=dev)
        alpha = torch.zeros(px.shape[0], device=dev)
        depth = torch.zeros(px.shape[0], device=dev)
        for s in range(0, px.shape[0], self.chunk):
            p = px[s:s + self.chunk]
            d = p[:, None, :] - mean2d[None, :, :]
            power = -0.5 * (conA * d[..., 0] ** 2 + conC * d[..., 1] ** 2) - conB * d[..., 0] * d[..., 1]
            g = torch.exp(power.clamp(max=0.0))
            al = (opa_s[None] * g).clamp(0.0, 0.99)
            T = torch.cumprod(1 - al + 1e-10, dim=1)
            T = torch.cat([torch.ones_like(T[:, :1]), T[:, :-1]], 1)
            wgt = al * T
            rgb[s:s + self.chunk] = wgt @ col_s
            alpha[s:s + self.chunk] = wgt.sum(1)
            depth[s:s + self.chunk] = (wgt * z_s[None]).sum(1)
        alpha = alpha.clamp(0, 1)
        depth = depth / alpha.clamp_min(1e-06)
        rgb = rgb + (1 - alpha[:, None]) * bg
        return (rgb.T.reshape(3, h, w), alpha.reshape(1, h, w), depth.reshape(1, h, w))

class GsplatRenderer:

    def __call__(self, splats, c2w, K, h, w, bg=1.0):
        assert _gsplat_rasterization is not None, 'pip install gsplat (CUDA)'
        colors, alphas, _ = _gsplat_rasterization(means=splats['means'], quats=splats['quats'], scales=splats['scales'], opacities=splats['opacities'], colors=splats['colors'], viewmats=torch.linalg.inv(c2w)[None], Ks=K[None], width=w, height=h, render_mode='RGB+ED', backgrounds=torch.full((1, 3), float(bg), device=K.device))
        rgb = colors[0, ..., :3].permute(2, 0, 1)
        depth = colors[0, ..., 3:4].permute(2, 0, 1)
        alpha = alphas[0].permute(2, 0, 1)
        return (rgb, alpha, depth / alpha.clamp_min(1e-06))

def make_renderer(cfg: Config):
    return GsplatRenderer() if cfg.renderer == 'gsplat' else NaiveRenderer()

def depth_to_normals(depth, K):
    _, h, w = depth.shape
    u, v = pixel_grid(h, w, depth.device)
    uv1 = torch.stack([u, v, torch.ones_like(u)], 0)
    P = (torch.linalg.inv(K) @ uv1.reshape(3, -1)).reshape(3, h, w) * depth
    dx = P[:, :, 2:] - P[:, :, :-2]
    dy = P[:, 2:, :] - P[:, :-2, :]
    dx = F.pad(dx, (1, 1, 0, 0), mode='replicate')
    dy = F.pad(dy, (0, 0, 1, 1), mode='replicate')
    n = torch.linalg.cross(dy, dx, dim=0)
    return F.normalize(n, dim=0, eps=1e-06)

def _gauss_kernel1d(sigma, device):
    r = max(1, int(math.ceil(3 * sigma)))
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()
_LAP = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])

def log_response(img, sigma):
    c = img.shape[1]
    k1 = _gauss_kernel1d(sigma, img.device)
    kx = k1.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    ky = k1.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    pad = k1.numel() // 2
    x = F.conv2d(F.pad(img, (pad, pad, 0, 0), mode='reflect'), kx, groups=c)
    x = F.conv2d(F.pad(x, (0, 0, pad, pad), mode='reflect'), ky, groups=c)
    lap = _LAP.to(img.device).view(1, 1, 3, 3).expand(c, 1, 3, 3)
    return F.conv2d(F.pad(x, (1, 1, 1, 1), mode='reflect'), lap, groups=c)

def log_loss(img, gt, cfg: Config):
    return sum((wq * (log_response(img, s) - log_response(gt, s)).abs().mean() for s, wq in zip(cfg.log_sigmas, cfg.log_weights)))
_lpips_net = None

def lpips_term(img, gt):
    global _lpips_net
    if _lpips_mod is None:
        return img.sum() * 0.0
    if _lpips_net is None:
        _lpips_net = _lpips_mod.LPIPS(net='vgg').to(img.device).eval()
        for p in _lpips_net.parameters():
            p.requires_grad_(False)
    return _lpips_net(img * 2 - 1, gt * 2 - 1).mean()

def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None] * 1000.0
    return torch.cat([torch.cos(args), torch.sin(args)], -1)

class MultiViewRoPE2d(nn.Module):

    def __init__(self, head_dim, theta=100.0):
        super().__init__()
        assert head_dim % 4 == 0
        self.head_dim, self.theta = (head_dim, theta)
        self._cache = {}

    def _table(self, V, Hp, Wp, device):
        key = (V, Hp, Wp)
        if key not in self._cache:
            gx = math.ceil(math.sqrt(V))
            coords = []
            for v in range(V):
                oy, ox = (v // gx * Hp, v % gx * Wp)
                for i in range(Hp):
                    for j in range(Wp):
                        coords.append((oy + i, ox + j))
            yx = torch.tensor(coords, dtype=torch.float32, device=device)
            nf = self.head_dim // 4
            inv = 1.0 / self.theta ** (torch.arange(nf, device=device) / nf)
            ang = torch.cat([yx[:, :1] * inv, yx[:, 1:] * inv], -1)
            self._cache[key] = (torch.cat([ang.cos(), ang.cos()], -1), torch.cat([ang.sin(), ang.sin()], -1))
        return self._cache[key]

    def __call__(self, q, k, V, Hp, Wp):
        cos, sin = self._table(V, Hp, Wp, q.device)
        cos, sin = (cos[None, None], sin[None, None])

        def rot(x):
            h = x.shape[-1] // 2
            return torch.cat([-x[..., h:], x[..., :h]], -1)
        return (q * cos + rot(q) * sin, k * cos + rot(k) * sin)

class Block(nn.Module):

    def __init__(self, dim, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.ada = nn.Linear(dim, 6 * dim)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x, c, rope, vhw):
        B, T, D = x.shape
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(F.silu(c)).chunk(6, -1)
        h = self.norm1(x) * (1 + sc1[:, None]) + sh1[:, None]
        qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, -1)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        q, k = rope(q, k, *vhw)
        a = F.scaled_dot_product_attention(q, k, v)
        a = self.o(a.transpose(1, 2).reshape(B, T, D))
        x = x + g1[:, None] * a
        h = self.norm2(x) * (1 + sc2[:, None]) + sh2[:, None]
        return x + g2[:, None] * self.mlp(h)

class NeuralFieldHead(nn.Module):

    def __init__(self, cfg: Config):
        super().__init__()
        P, Cin, g = (cfg.patch, cfg.in_channels, cfg.g_channels)
        self.P, self.Cin, self.g, self.hid = (P, Cin, g, cfg.field_hidden)
        u, v = pixel_grid(P, P, 'cpu')
        uv = torch.stack([u / P, v / P], -1).reshape(-1, 2)
        freqs = 2.0 ** torch.arange(cfg.pe_freqs) * math.pi
        ang = uv[:, :, None] * freqs[None, None]
        pe = torch.cat([ang.sin(), ang.cos()], -1).reshape(P * P, -1)
        self.register_buffer('pe', pe, persistent=False)
        self.in_dim = pe.shape[-1] + Cin
        n_par = self.in_dim * self.hid + self.hid + (self.hid * g + g)
        self.hyper = nn.Linear(cfg.dim, n_par)
        nn.init.normal_(self.hyper.weight, std=0.02)
        nn.init.zeros_(self.hyper.bias)

    def forward(self, tokens, x_patches):
        B, T, _ = tokens.shape
        i, h, g = (self.in_dim, self.hid, self.g)
        w = self.hyper(F.silu(tokens))
        W1, b1, W2, b2 = torch.split(w, [i * h, h, h * g, g], -1)
        W1 = W1.reshape(B, T, i, h)
        W2 = W2.reshape(B, T, h, g)
        feat = torch.cat([self.pe[None, None].expand(B, T, -1, -1), x_patches], -1)
        hdn = F.silu(feat @ W1 + b1[:, :, None])
        return hdn @ W2 + b2[:, :, None]

class MultiViewDiT(nn.Module):

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        P, Cin = (cfg.patch, cfg.in_channels)
        self.in_proj = nn.Linear(P * P * Cin, cfg.dim)
        self.t_mlp = nn.Sequential(nn.Linear(256, cfg.dim), nn.SiLU(), nn.Linear(cfg.dim, cfg.dim))
        self.blocks = nn.ModuleList((Block(cfg.dim, cfg.n_heads) for _ in range(cfg.n_layers)))
        self.rope = MultiViewRoPE2d(cfg.dim // cfg.n_heads)
        self.norm_out = nn.LayerNorm(cfg.dim, elementwise_affine=False)
        self.ada_out = nn.Linear(cfg.dim, 2 * cfg.dim)
        nn.init.zeros_(self.ada_out.weight)
        nn.init.zeros_(self.ada_out.bias)
        if cfg.head == 'field':
            self.head = NeuralFieldHead(cfg)
        else:
            self.head = nn.Linear(cfg.dim, P * P * cfg.g_channels)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def patchify(self, x):
        B, V, C, H, W = x.shape
        P = self.cfg.patch
        Hp, Wp = (H // P, W // P)
        x = x.reshape(B, V, C, Hp, P, Wp, P).permute(0, 1, 3, 5, 4, 6, 2)
        return (x.reshape(B, V * Hp * Wp, P * P, C), (V, Hp, Wp))

    def unpatchify(self, y, vhw):
        B = y.shape[0]
        V, Hp, Wp = vhw
        P, g = (self.cfg.patch, self.cfg.g_channels)
        y = y.reshape(B, V, Hp, Wp, P, P, g).permute(0, 1, 6, 2, 4, 3, 5)
        return y.reshape(B, V, g, Hp * P, Wp * P)

    def forward(self, x, t, cond):
        patches, vhw = self.patchify(x)
        B, T = patches.shape[:2]
        tok = self.in_proj(patches.reshape(B, T, -1))
        c = self.t_mlp(timestep_embedding(t, 256)) + cond
        for blk in self.blocks:
            tok = blk(tok, c, self.rope, vhw)
        sh, sc = self.ada_out(F.silu(c)).chunk(2, -1)
        tok = self.norm_out(tok) * (1 + sc[:, None]) + sh[:, None]
        if isinstance(self.head, NeuralFieldHead):
            y = self.head(tok, patches)
        else:
            y = self.head(tok)
        return self.unpatchify(y, vhw)
PHASE_WEIGHTS = {1: dict(fm=1.0, rot=0.0, app=0.0, geo=0.0, log=0.0), 2: dict(fm=1.0, rot=1.0, app=1.0, geo=1.0, log=1.0), 3: dict(fm=0.0, rot=1.0, app=1.0, geo=1.0, log=1.0)}

class PixGSFlow(nn.Module):

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.net = MultiViewDiT(cfg)
        self.cond_emb = nn.Embedding(cfg.n_classes + 1, cfg.dim)
        self.img_proj = nn.Conv2d(3, cfg.g_channels, 1)
        self.renderer = make_renderer(cfg)
        c2w, K = orbit_cameras(cfg)
        Kr = K.clone()
        Kr[:, :2] *= cfg.render_scale
        pl = plucker_rays(c2w, K, cfg.grid, cfg.grid)
        self.register_buffer('c2w', c2w, persistent=False)
        self.register_buffer('K', K, persistent=False)
        self.register_buffer('Kr', Kr, persistent=False)
        self.register_buffer('plucker', pl, persistent=False)

    def _with_rays(self, x_raw, image=None):
        B = x_raw.shape[0]
        pl = self.plucker[None].expand(B, -1, -1, -1, -1)
        x = torch.cat([x_raw, pl], 2)
        if image is not None:
            cond = torch.cat([self.img_proj(image), self.plucker[0:1].expand(B, -1, -1, -1).reshape(B, 1, 6, *image.shape[-2:]).squeeze(1)], 1)[:, None]
            x = torch.cat([cond, x], 1)
        return x

    def training_step(self, x1, gt, labels, phase, image=None):
        cfg, wts = (self.cfg, PHASE_WEIGHTS[phase])
        B = x1.shape[0]
        drop = torch.rand(B, device=x1.device) < cfg.cond_drop
        cond = self.cond_emb(torch.where(drop, torch.full_like(labels, cfg.n_classes), labels))
        t = torch.rand(B, 1, 1, 1, 1, device=x1.device)
        x0 = torch.randn_like(x1)
        x_t = t * x1 + (1 - t) * x0
        v_target = x1 - x0
        v_pred = self.net(self._with_rays(x_t, image), t.flatten(), cond)
        if image is not None:
            v_pred = v_pred[:, 1:]
        loss_fm = F.mse_loss(v_pred, v_target)
        x1_hat = x_t + (1 - t) * v_pred
        q = x1_hat[:, :, SL_ROT]
        loss_rot = ((q.norm(dim=2) - 1) ** 2).mean()
        loss_app = loss_geo = loss_log = x1.sum() * 0.0
        if wts['app'] > 0:
            hw = cfg.render_hw
            for b in range(B):
                splats = activate_splats(x1_hat[b], cfg, self.c2w, self.K)
                for vi in range(cfg.n_views):
                    rgb, alpha, depth = self.renderer(splats, self.c2w[vi], self.Kr[vi], hw, hw, bg=cfg.bg)
                    grgb, gm = (gt['rgb'][b, vi], gt['mask'][b, vi])
                    gd = gt['depth'][b, vi]
                    loss_app = loss_app + F.mse_loss(rgb, grgb) + cfg.w_lpips * lpips_term(rgb[None], grgb[None]) + F.mse_loss(alpha, gm)
                    m = gm.clamp(0, 1)
                    msum = m.sum().clamp_min(1.0)
                    loss_geo = loss_geo + cfg.w_geo_d * ((depth - gd) ** 2 * m).sum() / msum
                    n, gn = (depth_to_normals(depth, self.Kr[vi]), depth_to_normals(gd, self.Kr[vi]))
                    loss_geo = loss_geo + cfg.w_geo_n * ((1 - (n * gn).sum(0, keepdim=True)) * m).sum() / msum
                    loss_log = loss_log + cfg.w_log * log_loss(rgb[None], grgb[None], cfg)
            k = B * cfg.n_views
            loss_app, loss_geo, loss_log = (loss_app / k, loss_geo / k, loss_log / k)
        total = cfg.w_fm * wts['fm'] * loss_fm + cfg.w_rot * wts['rot'] * loss_rot + cfg.w_app * wts['app'] * loss_app + wts['geo'] * loss_geo + wts['log'] * loss_log
        return (total, {k: float(v.detach()) for k, v in dict(fm=loss_fm, rot=loss_rot, app=loss_app, geo=loss_geo, log=loss_log, total=total).items()})

    @torch.no_grad()
    def sample(self, n, labels, steps=None, cfg_scale=None, image=None):
        cfg = self.cfg
        steps = steps or cfg.sample_steps
        s = cfg.cfg_scale if cfg_scale is None else cfg_scale
        x = torch.randn(n, cfg.n_views, cfg.g_channels, cfg.grid, cfg.grid, device=self.c2w.device)
        null = torch.full((n,), cfg.n_classes, device=x.device, dtype=torch.long)
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((n,), i / steps, device=x.device)
            v = self.net(self._with_rays(x, image), t, self.cond_emb(labels))
            if s != 1.0:
                vu = self.net(self._with_rays(x, image), t, self.cond_emb(null))
                v = vu + s * (v - vu)
            if image is not None:
                v = v[:, 1:]
            x = x + v * dt
        return x

    @torch.no_grad()
    def reverse_sample(self, x1, labels, steps=None):
        cfg = self.cfg
        steps = steps or cfg.sample_steps
        x, dt = (x1, 1.0 / steps)
        for i in range(steps, 0, -1):
            t = torch.full((x1.shape[0],), i / steps, device=x1.device)
            v = self.net(self._with_rays(x), t, self.cond_emb(labels))
            x = x - v * dt
        return x

def save_ply(splats, path):
    import numpy as np
    C0 = 0.28209479177387814
    n = splats['means'].shape[0]
    props = ['x', 'y', 'z', 'nx', 'ny', 'nz'] + [f'f_dc_{i}' for i in range(3)] + ['opacity'] + [f'scale_{i}' for i in range(3)] + [f'rot_{i}' for i in range(4)]
    header = f'ply\nformat binary_little_endian 1.0\nelement vertex {n}\n' + ''.join((f'property float {p}\n' for p in props)) + 'end_header\n'
    opa = splats['opacities'].clamp(0.0001, 1 - 0.0001)
    data = torch.cat([splats['means'], torch.zeros_like(splats['means']), (splats['colors'] - 0.5) / C0, torch.log(opa / (1 - opa))[:, None], torch.log(splats['scales'].clamp_min(1e-08)), splats['quats']], -1).detach().cpu().numpy().astype('<f4')
    with open(path, 'wb') as f:
        f.write(header.encode('ascii'))
        f.write(data.tobytes())

class ToyBlobs:
    PALETTES = [[(0.9, 0.2, 0.2), (0.95, 0.6, 0.2), (0.8, 0.1, 0.4)], [(0.2, 0.4, 0.9), (0.2, 0.8, 0.9), (0.5, 0.3, 0.9)], [(0.2, 0.8, 0.3), (0.7, 0.9, 0.2), (0.1, 0.6, 0.5)], [(0.6, 0.6, 0.65), (0.9, 0.85, 0.8), (0.3, 0.3, 0.35)]]

    def __init__(self, cfg: Config, n_items=256, seed=0):
        self.cfg, self.n, self.seed = (cfg, n_items, seed)
        self.c2w, self.K = orbit_cameras(cfg, device=cfg.device)
        self.Kr = self.K.clone()
        self.Kr[:, :2] *= cfg.render_scale
        self.renderer = NaiveRenderer()
        self._cache = {}

    def __len__(self):
        return self.n

    def _gt_splats(self, idx, gen):
        cfg = self.cfg
        label = idx % cfg.n_classes
        k = int(torch.randint(4, 9, (1,), generator=gen))
        means = (torch.randn(k, 3, generator=gen) * 0.35).clamp(-0.6, 0.6)
        scales = 0.05 + torch.rand(k, 3, generator=gen) * 0.12
        quats = F.normalize(torch.randn(k, 4, generator=gen), dim=-1)
        pal = torch.tensor(self.PALETTES[label])
        colors = (pal[torch.randint(0, 3, (k,), generator=gen)] + torch.randn(k, 3, generator=gen) * 0.05).clamp(0.05, 0.95)
        opac = torch.full((k,), 0.92)
        dev = cfg.device
        return (label, dict(means=means.to(dev), scales=scales.to(dev), quats=quats.to(dev), colors=colors.to(dev), opacities=opac.to(dev)))

    @torch.no_grad()
    def __getitem__(self, idx):
        if idx in self._cache:
            return self._cache[idx]
        cfg = self.cfg
        gen = torch.Generator().manual_seed(self.seed + idx)
        label, gtg = self._gt_splats(idx, gen)
        hw, g = (cfg.render_hw, cfg.grid)
        rgb2, m2, d2 = ([], [], [])
        rgb1, m1, d1 = ([], [], [])
        for vi in range(cfg.n_views):
            r, a, d = self.renderer(gtg, self.c2w[vi], self.Kr[vi], hw, hw, bg=cfg.bg)
            msk = (a > 0.5).float()
            (rgb2.append(r), m2.append(msk))
            d2.append(torch.where(msk > 0, d, torch.full_like(d, cfg.far)))
            r, a, d = self.renderer(gtg, self.c2w[vi], self.K[vi], g, g, bg=cfg.bg)
            msk = (a > 0.5).float()
            (rgb1.append(r), m1.append(msk))
            d1.append(torch.where(msk > 0, d, torch.full_like(d, cfg.far)))
        gt = dict(rgb=torch.stack(rgb2), mask=torch.stack(m2), depth=torch.stack(d2))
        x1 = rgbd_to_raw_labels(torch.stack(rgb1), torch.stack(d1), torch.stack(m1), cfg)
        item = dict(x1=x1, gt=gt, label=label)
        self._cache[idx] = item
        return item

    def batch(self, idxs):
        items = [self[i] for i in idxs]
        return (torch.stack([it['x1'] for it in items]), {k: torch.stack([it['gt'][k] for it in items]) for k in ('rgb', 'mask', 'depth')}, torch.tensor([it['label'] for it in items], device=self.cfg.device))

class Trainer:

    def __init__(self, cfg: Config):
        self.cfg = cfg
        os.makedirs(cfg.out_dir, exist_ok=True)
        self.flow = PixGSFlow(cfg).to(cfg.device)
        self.opt = torch.optim.AdamW(self.flow.parameters(), lr=cfg.lr, betas=(0.9, 0.999), weight_decay=0.01)
        warm = max(10, cfg.steps // 20)
        self.sched = torch.optim.lr_scheduler.SequentialLR(self.opt, [torch.optim.lr_scheduler.LinearLR(self.opt, 0.01, 1.0, warm), torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, cfg.steps - warm, eta_min=cfg.lr * 0.05)], [warm])
        self.ds = ToyBlobs(cfg)

    def phase_of(self, step):
        f = step / self.cfg.steps
        c1, c2 = (self.cfg.phase_fracs[0], sum(self.cfg.phase_fracs[:2]))
        return 1 if f < c1 else 2 if f < c2 else 3

    def run(self):
        cfg = self.cfg
        for step in range(cfg.steps):
            phase = self.phase_of(step)
            idxs = torch.randint(0, len(self.ds), (cfg.batch,)).tolist()
            x1, gt, labels = self.ds.batch(idxs)
            total, logs = self.flow.training_step(x1, gt, labels, phase)
            self.opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(self.flow.parameters(), 1.0)
            self.opt.step()
            self.sched.step()
            if step % 50 == 0:
                print(f'[{step:6d}] phase {phase} ' + ' '.join((f'{k}={v:.4f}' for k, v in logs.items())))
            if step and step % 500 == 0 or step == cfg.steps - 1:
                self.snapshot(step)
        torch.save(self.flow.state_dict(), os.path.join(cfg.out_dir, 'pixgs_mini.pt'))

    @torch.no_grad()
    def snapshot(self, step):
        cfg = self.cfg
        self.flow.eval()
        labels = torch.arange(min(4, cfg.n_classes), device=cfg.device)
        raw = self.flow.sample(labels.numel(), labels)
        tiles = []
        for b in range(raw.shape[0]):
            splats = activate_splats(raw[b], cfg, self.flow.c2w, self.flow.K)
            row = [self.flow.renderer(splats, self.flow.c2w[v], self.flow.K[v], cfg.grid, cfg.grid, bg=cfg.bg)[0] for v in range(cfg.n_views)]
            tiles.append(torch.cat(row, -1))
            if b == 0:
                save_ply(splats, os.path.join(cfg.out_dir, f's{step}.ply'))
        img = torch.cat(tiles, -2).clamp(0, 1)
        try:
            from PIL import Image
            arr = (img.permute(1, 2, 0).cpu().numpy() * 255).astype('uint8')
            Image.fromarray(arr).save(os.path.join(cfg.out_dir, f's{step}.png'))
        except Exception:
            torch.save(img.cpu(), os.path.join(cfg.out_dir, f's{step}.pt'))
        self.flow.train()

def smoke():
    cfg = Config(grid=16, patch=8, dim=128, n_heads=4, n_layers=2, batch=2, steps=10, device='cpu', out_dir='out_pixgs_smoke')
    os.makedirs(cfg.out_dir, exist_ok=True)
    ds = ToyBlobs(cfg, n_items=4)
    flow = PixGSFlow(cfg)
    x1, gt, labels = ds.batch([0, 1])
    tic = time.time()
    for phase in (1, 2, 3):
        total, logs = flow.training_step(x1, gt, labels, phase)
        total.backward()
        flow.zero_grad(set_to_none=True)
        print(f'phase {phase}:', {k: round(v, 4) for k, v in logs.items()})
    print(f'train steps ok ({time.time() - tic:.1f}s)')
    raw = flow.sample(2, labels[:2], steps=4)
    assert raw.shape == (2, cfg.n_views, cfg.g_channels, cfg.grid, cfg.grid)
    x0 = flow.reverse_sample(x1[:1], labels[:1], steps=4)
    assert x0.shape == x1[:1].shape
    img = gt['rgb'][:, 0]
    img = F.interpolate(img, size=(cfg.grid, cfg.grid), mode='bilinear')
    total, _ = flow.training_step(x1, gt, labels, phase=1, image=img)
    total.backward()
    raw_ic = flow.sample(2, labels[:2], steps=2, image=img)
    assert raw_ic.shape == raw.shape
    splats = activate_splats(raw[0], cfg, flow.c2w, flow.K)
    save_ply(splats, os.path.join(cfg.out_dir, 'smoke.ply'))
    rgb, alpha, depth = flow.renderer(splats, flow.c2w[0], flow.K[0], cfg.grid, cfg.grid)
    assert rgb.shape == (3, cfg.grid, cfg.grid)
    print('smoke OK — sample', tuple(raw.shape), '| render', tuple(rgb.shape), '| ply:', os.path.join(cfg.out_dir, 'smoke.ply'))

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--grid', type=int, default=32)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--dim', type=int, default=256)
    ap.add_argument('--layers', type=int, default=6)
    ap.add_argument('--renderer', choices=['naive', 'gsplat'], default='naive')
    ap.add_argument('--device', default=None)
    args = ap.parse_args()
    if args.smoke:
        return smoke()
    cfg = Config(steps=args.steps, grid=args.grid, batch=args.batch, dim=args.dim, n_layers=args.layers, renderer=args.renderer)
    if args.device:
        cfg.device = args.device
    Trainer(cfg).run()
if __name__ == '__main__':
    main()
