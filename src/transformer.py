import math
import torch
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    # Multi-head attention: each position (query) reads from the positions (keys/values)
    # as a weighted average. Self-attention: kv = q. Cross-attention: kv = encoder output.

    def __init__(self,d_model,n_heads, dropout=0.1):  
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads 

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)


    def split_heads(self,x):
        B, L, D = x.shape   # batch size, sequence length, vectors dimension
        x = x.view(B, L, self.n_heads, self.d_head)  # [B, L, D] -> [B, L, H, d_head]
        return x.transpose(1,2) # -> [B, H, L, d_head]

    def forward(self, q, kv, mask = None):
        B, Lq, D = q.shape

        Q = self.split_heads(self.W_q(q))
        K = self.split_heads(self.W_k(kv))
        V = self.split_heads(self.W_v(kv))

        scores = Q @ K.transpose(-2,-1) / math.sqrt(self.d_head)  # [B, H, Lq, Lk]
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf")) 

        attn_weithts= torch.softmax(scores, dim = -1)
        attn_weithts = self.dropout(attn_weithts)
        z = attn_weithts @ V
        z = z.transpose(1,2).contiguous().view(B, Lq, D)

        return self.W_o(z)










