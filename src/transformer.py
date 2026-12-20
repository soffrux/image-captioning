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
        # Split the embedding into multiple heads.
        x = x.view(B, L, self.n_heads, self.d_head)  # [B=Batch, L=Sequence length, D=Embedding dimension] -> [B, L, H, d_head]
        #H is the number of attention heads,
        # d_head is the dimension of each head (d_model / n_heads).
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

        # Rearrange the output back to [Batch, Lq=sequence length, D = embedding dimension] shape by concatenating the heads.
        z = z.transpose(1,2).contiguous().view(B, Lq, D)

        return self.W_o(z)



# processes each position on its own (no mixing between positions).
# Expands d_model -> d_ff, applies a non-linearity, projects back to d_model.
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            #GELU is a smooth, non-linear activation function that helps the model learn complex patterns in the data. 
            #It allows for both positive and negative outputs, which can improve the model's expressiveness and convergence during training.
            # We use GELU instead of ReLU because it has been shown to perform better in transformer architectures, providing smoother gradients and better convergence properties.
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model))

    def forward(self,x):
        return self.net(x)
    

# causal_mask: lower triangular matrix, position i can look only at positions <= i.      
def causal_mask(L, device):
    return torch.tril(torch.ones(L, L, device = device)).unsqueeze(0).unsqueeze(0) # [1, 1, L, L]
    #example of what this can look like:
    # [       | <sos> | The | cat | sat | on | the | mat | </s> ]
    # [ <sos> |  1    |  0   |  0  |  0  | 0  | 0   | 0   | 0   ]
    # [ The   |  1    |  1   |  0  |  0  | 0  | 0   | 0   | 0   ]
    # [ cat   |  1    |  1   |  1  |  0  | 0  | 0   | 0   | 0   ]
    # [ sat   |  1    |  1   |  1  |  1  | 0  | 0   | 0   | 0   ]
    # [ on    |  1    |  1   |  1  |  1  | 1  | 0   | 0   | 0   ]
    # [ the   |  1    |  1   |  1  |  1  | 1  | 1   | 0   | 0   ]
    # [ mat   |  1    |  1   |  1  |  1  | 1  | 1   | 1   | 0   ]
    # [ </s>  |  1    |  1   |  1  |  1  | 1  | 1   | 1   | 1   ]
        


# THE ENCODER: takes an image and produces a sequence of vectors, one per patch.
class EncoderBlock(nn.Module):
    def __init__(self,d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        #Normalization layers are used to stabilize and accelerate the training of deep neural networks.
        self.norm1 = nn.LayerNorm(d_model)
        #Multi-head attention
        self.attn_w = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        # Feed-forward network that processes each position independently
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward (self,x):
        # Self-attention sub-layer
        # each patch looks at all other patches to gather information.
        h = self.norm1(x)
        attn_out = self.attn_w(h,h)
        attn_out = self.dropout(attn_out)

        # Add & Norm: residual connection followed by layer normalization. 
        # This helps with gradient flow and stabilizes training.
        x = x + attn_out

        # Feed-forward sub-layer
        # each patch is processed independently through a small neural network.
        h = self.norm2(x)
        ff_out = self.ff(h)
        ff_out = self.dropout(ff_out)
        x = x + ff_out
        return x



# DECODER
# takes the previous words and the image features, and produces the next word.
class DecoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        #Normalization layers are used to stabilize and accelerate the training of deep neural networks.
        self.norm1 = nn.LayerNorm(d_model)
        #Multi-head attention: each position (query) reads from the positions (keys/values)
        self.self_attn_w = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        # Cross-attention: each position (query) reads from the encoder output (keys/values)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm3 = nn.LayerNorm(d_model)
        # Feed-forward network that processes each position independently
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_out, self_mask=None):
        h = self.norm1(x)

        # Self-attention sub-layer
        # each word looks at all previous words to gather information.
        # The self_mask ensures that each position can only attend to previous positions (causal attention
        x = x + self.dropout(self.self_attn_w(h, h, self_mask))

        h = self.norm2(x)

        #Cross-attention sub-layer
        # each word looks at the encoder output (image features) to gather information.
        x = x + self.dropout(self.cross_attn(h, enc_out))           

        h = self.norm3(x)
        x = x + self.dropout(self.ff(h))
        return x




