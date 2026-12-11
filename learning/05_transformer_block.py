import torch
from torch import nn

from importlib import import_module

MultiHeadAttention = import_module("04_multi_head_attention").MultiHeadAttention


class TransformerBlock(nn.Module):
    def __init__(self, embedding_dim, num_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.attention = MultiHeadAttention(embedding_dim, num_heads)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(embedding_dim, 4 * embedding_dim),
            nn.GELU(),
            nn.Linear(4 * embedding_dim, embedding_dim),
        )

    def forward(self, x):
        attended, _ = self.attention(self.norm1(x))
        x = x + attended
        x = x + self.feed_forward(self.norm2(x))
        return x


def main():
    torch.manual_seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    x = torch.randn(2, 4, 8, device=device)
    block = TransformerBlock(8, 2).to(device).eval()
    stack = nn.Sequential(block, TransformerBlock(8, 2).to(device)).eval()

    with torch.inference_mode():
        output = block(x)
        stacked = stack(x)
        print("Input shape:", x.shape)
        print("Block output shape:", output.shape)
        print("Stack output shape:", stacked.shape)
        print("Parameters per block:", sum(p.numel() for p in block.parameters()))
        assert output.shape == stacked.shape == x.shape
        assert torch.isfinite(stacked).all().item()

        changed = x.clone()
        changed[:, -1] += 10
        torch.testing.assert_close(stacked[:, :-1], stack(changed)[:, :-1])

        for parameter in block.parameters():
            parameter.zero_()
        torch.testing.assert_close(block(x), x)

    print("Transformer block checks passed")


if __name__ == "__main__":
    main()
