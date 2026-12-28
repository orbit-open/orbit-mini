import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()).type_as(x)


def precompute_rope_cache(seq_len: int, head_dim: int, theta: float = 10000.0, device=None):
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    ang = torch.outer(torch.arange(seq_len, device=device).float(), freqs)
    return torch.cos(ang), torch.sin(ang)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
    t = x.size(2)
    c = cos[start_pos:start_pos + t].unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin[start_pos:start_pos + t].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class GQAAttention(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.n_embd = cfg["n_embd"]
        self.n_head = cfg["n_head"]
        self.n_kv_head = cfg["n_kv_head"]
        self.head_dim = self.n_embd // self.n_head
        self.n_rep = self.n_head // self.n_kv_head
        self.wq = nn.Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.wk = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.wv = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.wo = nn.Linear(self.n_head * self.head_dim, self.n_embd, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, start_pos: int = 0, past_kv=None):
        b, t, c = x.shape
        q = self.wq(x).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin, start_pos)
        k = apply_rope(k, cos, sin, start_pos)
        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)
        new_kv = (k, v)
        ke = k.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k
        ve = v.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v
        causal = start_pos == 0 and t > 1
        y = F.scaled_dot_product_attention(q, ke, ve, is_causal=causal)
        return self.wo(y.transpose(1, 2).contiguous().view(b, t, c)), new_kv


class SwiGLU(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        d, df = cfg["n_embd"], cfg["d_ff"]
        self.w_gate = nn.Linear(d, df, bias=False)
        self.w_up = nn.Linear(d, df, bias=False)
        self.w_down = nn.Linear(df, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        eps = cfg.get("norm_eps", 1e-5)
        self.ln1 = RMSNorm(cfg["n_embd"], eps)
        self.attn = GQAAttention(cfg)
        self.ln2 = RMSNorm(cfg["n_embd"], eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, start_pos: int = 0, past_kv=None):
        h, nkv = self.attn(self.ln1(x), cos, sin, start_pos, past_kv)
        x = x + h
        x = x + self.mlp(self.ln2(x))
        return x, nkv


class OrbitMini(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["n_embd"])
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg["n_layer"])])
        self.ln_f = RMSNorm(cfg["n_embd"], cfg.get("norm_eps", 1e-5))
        self.lm_head = nn.Linear(cfg["n_embd"], cfg["vocab_size"], bias=False)
        if cfg.get("tie_embeddings", True):
            self.lm_head.weight = self.tok_emb.weight
        cos, sin = precompute_rope_cache(
            cfg["block_size"],
            cfg["n_embd"] // cfg["n_head"],
            cfg.get("rope_theta", 10000.0),
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    @torch.no_grad()
    def forward_with_cache(self, idx: torch.Tensor, past_kvs=None):
        start_pos = past_kvs[0][0].size(2) if past_kvs is not None else 0
        x = self.tok_emb(idx)
        cos = self.rope_cos.to(x.device)
        sin = self.rope_sin.to(x.device)
        new_kvs = []
        for i, blk in enumerate(self.blocks):
            pkv = past_kvs[i] if past_kvs is not None else None
            x, nkv = blk(x, cos, sin, start_pos, pkv)
            new_kvs.append(nkv)
        return self.lm_head(self.ln_f(x)), new_kvs


def format_chat(turns, system: str | None = None) -> str:
    parts = []
    if system:
        parts.append(f"<|system|>\n{system.strip()}\n<|end|>\n")
    for role, text in turns:
        parts.append(f"<|{role}|>\n{text.strip()}\n<|end|>\n")
    parts.append("<|assistant|>\n")
    return "".join(parts)
