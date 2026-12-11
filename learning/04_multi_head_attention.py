import math

import torch
from torch import nn
from torch.nn import functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim, num_heads):
        super().__init__()
        if num_heads <= 0 or embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.qkv = nn.Linear(embedding_dim, 3 * embedding_dim, bias=False)
        self.projection = nn.Linear(embedding_dim, embedding_dim, bias=False)

    def split_heads(self, x):
        batch, length, _ = x.shape
        return x.reshape(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x):
        batch, length, channels = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = (self.split_heads(t) for t in (q, k, v))

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        mask = torch.ones(length, length, device=x.device, dtype=torch.bool).triu(1)
        weights = torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)

        output = weights @ v
        output = output.transpose(1, 2).contiguous().reshape(batch, length, channels)
        return self.projection(output), weights


def main():
    torch.manual_seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    x = torch.randn(2, 4, 8, device=device)
    attention = MultiHeadAttention(8, 2).to(device).eval()

    with torch.inference_mode():
        output, weights = attention(x)
        print("Input shape:", x.shape)
        print("Attention shape:", weights.shape)
        print("Head 1:", weights[0, 0])
        print("Head 2:", weights[0, 1])
        print("Output shape:", output.shape)

        assert output.shape == x.shape
        assert weights.shape == (2, 2, 4, 4)
        torch.testing.assert_close(weights.sum(dim=-1), torch.ones_like(weights[..., 0]))
        assert torch.count_nonzero(weights.triu(1)).item() == 0

        q, k, v = attention.qkv(x).chunk(3, dim=-1)
        q, k, v = (attention.split_heads(t) for t in (q, k, v))
        reference = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        reference = attention.projection(reference.transpose(1, 2).contiguous().reshape_as(x))
        torch.testing.assert_close(output, reference, atol=1e-5, rtol=1e-4)

        changed = x.clone()
        changed[:, -1] += 10
        changed_output, _ = attention(changed)
        torch.testing.assert_close(output[:, :-1], changed_output[:, :-1])

    print("Multi-head attention checks passed")


if __name__ == "__main__":
    main()
