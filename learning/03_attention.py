import math

import torch
from torch import nn
from torch.nn import functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.query = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.key = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.value = nn.Linear(embedding_dim, embedding_dim, bias=False)

    def forward(self, x):
        q, k, v = self.query(x), self.key(x), self.value(x)
        scores = q @ k.transpose(-2, -1) / math.sqrt(k.size(-1))
        length = x.size(1)
        mask = torch.ones(length, length, device=x.device, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        return weights @ v, weights


def main():
    torch.manual_seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    x = torch.randn(1, 4, 8, device=device)
    attention = CausalSelfAttention(8).to(device).eval()

    with torch.inference_mode():
        output, weights = attention(x)
        print("Input shape:", x.shape)
        print("Attention weights:", weights)
        print("Output shape:", output.shape)

        torch.testing.assert_close(weights.sum(dim=-1), torch.ones_like(weights[..., 0]))
        assert torch.count_nonzero(weights.triu(1)).item() == 0

        reference = F.scaled_dot_product_attention(
            attention.query(x).unsqueeze(1),
            attention.key(x).unsqueeze(1),
            attention.value(x).unsqueeze(1),
            is_causal=True,
        ).squeeze(1)
        torch.testing.assert_close(output, reference, atol=1e-5, rtol=1e-4)

        changed = x.clone()
        changed[:, -1, :] += 10
        changed_output, _ = attention(changed)
        torch.testing.assert_close(output[:, :-1], changed_output[:, :-1])

    print("Attention checks passed")


if __name__ == "__main__":
    main()
