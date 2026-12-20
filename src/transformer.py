import math
import torch
import torch.nn as nn


# Multi-head attention: each position (query) reads from the positions (keys/values)
# # as a weighted average. Self-attention: kv = q. Cross-attention: kv = encoder output.
class MultiHeadAttention(nn.Module):
    def __init__(self,d_model,n_heads, dropout=0.1):  
        super().__init__()
        # d_model = embedding dimension, n_heads = number of attention heads, so 256 would be split evenly into 8 of 32, or 4 of 64, etc.
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads 

        # query, key, value projections for all heads. 
        # Learned linear transformations that project the input embeddings into query, key, and value spaces.
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)

        # Output projection, which mixes the heads back together.
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)


    # Why several heads?
    # Each head can learn to focus on different parts of the input sequence, capturing different types of relationships and dependencies. 
    # This allows the model to capture richer information from the input data.

    def split_heads(self,x):
        B, L, D = x.shape   # batch size, sequence length, vectors dimension
        x = x.view(B, L, self.n_heads, self.d_head)  # [B, L, D] -> [B, L, H, d_head]
        return x.transpose(1,2) # -> [B, H, L, d_head]

    def forward(self, q, kv, mask = None):
        B, Lq, D = q.shape

        Q = self.split_heads(self.W_q(q))
        K = self.split_heads(self.W_k(kv))
        V = self.split_heads(self.W_v(kv))

        # Compute attention scores and apply softmax to get attention weights. 
        # Then compute the weighted sum of values.
        scores = Q @ K.transpose(-2,-1) / math.sqrt(self.d_head)  # [B, H, Lq, Lk]

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf")) 

        #soft max over the last dimension (Lk) to get attention weights
        attn_w= torch.softmax(scores, dim = -1)
        attn_w = self.dropout(attn_w)

        # Compute the weighted sum of values using the attention weights.
        z = attn_w @ V

        # Rearrange the output back to [B, Lq, D] shape by concatenating the heads.
        z = z.transpose(1,2).contiguous().view(B, Lq, D)

        return self.W_o(z)



# processes each position on its own (no mixing between positions).
# Expands d_model -> d_ff, applies a non-linearity, projects back to d_model.
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model))

    def forward(self,x):
        return self.net(x)
    

# causal_mask: lower triangular matrix, position i can look only at positions <= i.      
def causal_mask(L, device):
    return torch.tril(torch.ones(L, L, device = device)).unsqueeze(0).unsqueeze(0) # [1, 1, L, L]
        



class EncoderBlock(nn.Module):
    # LayerNorm is applied before each sub-layer, then the result is added to the input (residual)
    def __init__(self,d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn_w = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward (self,x):
        # sub layer 1 --> self-attention
        h = self.norm1(x)
        attn_out = self.attn_w(h,h) # self-attention (q = kv = h)
        attn_out = self.dropout(attn_out)
        x = x + attn_out

        # sub layer 2 --> feed-forward
        h = self.norm2(x)
        ff_out = self.ff(h)
        ff_out = self.dropout(ff_out)
        x = x + ff_out
        return x



# Three sub-layers: masked self-attention (words look at previous words),
# cross-attention (words look at the image patches), feed-forward.
class DecoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn_w = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_out, self_mask=None):
        h = self.norm1(x)
        x = x + self.dropout(self.self_attn_w(h, h, self_mask))          # words -> previous words

        h = self.norm2(x)
        x = x + self.dropout(self.cross_attn(h, enc_out))              # words -> image patches

        h = self.norm3(x)
        x = x + self.dropout(self.ff(h))
        return x




