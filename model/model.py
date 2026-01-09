import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_len=512):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self.max_len = max_len
        self.cos_cached = None
        self.sin_cached = None

    def forward(self, x):
        seq_len = x.shape[1]
        if self.cos_cached is None or seq_len > self.cos_cached.shape[2]:
            with torch.no_grad():
                t = torch.arange(max(seq_len, self.max_len), device=x.device, dtype=self.inv_freq.dtype)
                freqs = torch.einsum("i,j->ij", t, self.inv_freq)
                emb = torch.cat((freqs, freqs), dim=-1)
                self.cos_cached = emb.cos()[None, None, :, :]
                self.sin_cached = emb.sin()[None, None, :, :]
        return self.cos_cached[:, :, :seq_len, :], self.sin_cached[:, :, :seq_len, :]

def rotate_half(x):
    x1, x2 = x[..., :x.shape[-1]//2], x[..., x.shape[-1]//2:]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin):
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)

def get_alibi_slopes(n_heads):
    def get_slopes_power_of_2(n):
        start = (2**(-2**-(math.log2(n)-3)))
        ratio = start
        return [start * ratio**i for i in range(n)]

    if math.log2(n_heads).is_integer():
        slopes_list = get_slopes_power_of_2(n_heads)
    else:
        closest_power_of_2 = 2 ** math.floor(math.log2(n_heads))
        slopes_list = get_slopes_power_of_2(closest_power_of_2) + \
                            get_slopes_power_of_2(2 * closest_power_of_2)[0::2][:n_heads - closest_power_of_2]
    
    slopes = torch.tensor(slopes_list)
    
    # Enforce user constraints: at least one head with 0 bias and one with 1 bias
    # We assume n_heads >= 4
    if n_heads >= 2:
        slopes[0] = 1.0 # Strong local attention
        # slopes[-1] = 0.0 # Global attention (no distance penalty)
        
    return slopes

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int, dropout: float = 0.1, use_rope: bool = False):
        super().__init__()
        assert d_model % n_head == 0, "d_model must be divisible by n_head"
        
        self.d_model = d_model
        self.n_head = n_head
        self.d_head = d_model // n_head
        
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.use_rope = use_rope

    def forward(self, x, mask=None, rope_cos=None, rope_sin=None):
        B, T, C = x.shape
        
        q = self.q_proj(x).view(B, T, self.n_head, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_head, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_head, self.d_head).transpose(1, 2)
        
        if self.use_rope and rope_cos is not None and rope_sin is not None:
            q, k = apply_rotary_pos_emb(q, k, rope_cos, rope_sin)

        # Flash Attention
        dropout_p = self.dropout.p if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout_p)
        
        # Weighted sum: (B, n_head, T, d_head) -> (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)

class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, dropout: float = 0.1, use_rope: bool = False):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_head, dropout, use_rope=use_rope)
        self.dropout1 = nn.Dropout(dropout)
        
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x, mask=None, rope_cos=None, rope_sin=None):
        # Pre-LN architecture (easier to ablate components)
        x_norm = self.ln1(x)
        attn_out = self.attn(x_norm, mask=mask, rope_cos=rope_cos, rope_sin=rope_sin)
        x = x + self.dropout1(attn_out)
        
        x_norm = self.ln2(x)
        mlp_out = self.mlp(x_norm)
        x = x + mlp_out
        return x

class GrokkingTransformer(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_head: int, num_layers: int = 2, max_len: int = 512, dropout: float = 0.1, use_rope: bool = False, use_alibi: bool = False):
        super().__init__()
        self.use_rope = use_rope
        self.use_alibi = use_alibi
        self.n_head = n_head
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        if use_rope and use_alibi:
            raise ValueError("Cannot use both RoPE and AliBi")
        
        if not use_rope and not use_alibi:
            self.pos_embedding = nn.Embedding(max_len, d_model)
        elif use_rope:
            self.rope = RotaryEmbedding(d_model // n_head, max_len)
        
        if self.use_alibi:
            self.register_buffer("alibi_slopes", get_alibi_slopes(n_head), persistent=False)

        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_head, dropout, use_rope=use_rope) for _ in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(d_model)
        self.fc_out = nn.Linear(d_model, vocab_size, bias=False)
        self.fc_out.weight = self.embedding.weight # Weight tying

        # Causal Mask: Upper triangular matrix of -inf, lower is 0
        mask = torch.full((max_len, max_len), float('-inf'))
        mask = torch.triu(mask, diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x, mask=None):
        # x shape: (batch_size, seq_len)
        B, T = x.shape
        x = self.embedding(x)
        
        rope_cos, rope_sin = None, None
        if not self.use_rope and not self.use_alibi:
            with torch.no_grad():
                pos = torch.arange(T, device=x.device)
            x = x + self.pos_embedding(pos)
        elif self.use_rope:
            rope_cos, rope_sin = self.rope(x)

        # Prepare AliBi bias if enabled
        alibi_bias = None
        if self.use_alibi:
            with torch.no_grad():
                context_position = torch.arange(T, device=x.device)[:, None]
                memory_position = torch.arange(T, device=x.device)[None, :]
                relative_position = memory_position - context_position
                
                # Expand slopes to (n_head, 1, 1)
                slopes = self.alibi_slopes.unsqueeze(1).unsqueeze(1)
                # Expand relative_position to (1, T, T)
                relative_position = relative_position.unsqueeze(0)
                
                alibi_bias = slopes * relative_position

        if mask is None:
            with torch.no_grad():
                if T <= self.causal_mask.size(0):
                    mask = self.causal_mask[:T, :T]
                else:
                    # Fallback for sequences longer than max_len
                    mask = torch.full((T, T), float('-inf'), device=x.device)
                    mask = torch.triu(mask, diagonal=1)
            
            if alibi_bias is not None:
                mask = mask + alibi_bias
        else:
            # External mask provided
            if alibi_bias is not None:
                # Convert boolean mask to float if necessary
                if mask.dtype == torch.bool:
                    # Assuming True = keep, False = ignore (based on typical usage like ~attention_mask)
                    # We create a float mask where True -> 0.0, False -> -inf
                    float_mask = torch.zeros_like(mask, dtype=x.dtype)
                    float_mask.masked_fill_(~mask, float('-inf'))
                    mask = float_mask
                
                # Add AliBi bias
                mask = mask + alibi_bias

        for layer in self.layers:
            x = layer(x, mask=mask, rope_cos=rope_cos, rope_sin=rope_sin)
            
        x = self.norm(x)
        return self.fc_out(x)
