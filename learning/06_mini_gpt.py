from importlib import import_module

import torch
from torch import nn

TransformerBlock = import_module("05_transformer_block").TransformerBlock


class MiniGPT(nn.Module):
    def __init__(self, vocab_size, context_length=32, embedding_dim=32, num_heads=4, num_layers=2):
        super().__init__()
        self.context_length = context_length
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(context_length, embedding_dim)
        self.blocks = nn.Sequential(
            *(TransformerBlock(embedding_dim, num_heads) for _ in range(num_layers))
        )
        self.norm = nn.LayerNorm(embedding_dim)
        self.lm_head = nn.Linear(embedding_dim, vocab_size, bias=False)

    def forward(self, tokens):
        length = tokens.size(1)
        if not 0 < length <= self.context_length:
            raise ValueError("Invalid sequence length")
        positions = torch.arange(length, device=tokens.device)
        x = self.token_embedding(tokens) + self.position_embedding(positions)
        return self.lm_head(self.norm(self.blocks(x)))

    @torch.inference_mode()
    def generate(self, tokens, max_new_tokens):
        for _ in range(max_new_tokens):
            context = tokens[:, -self.context_length:]
            logits = self(context)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            tokens = torch.cat((tokens, next_token), dim=1)
        return tokens


def main():
    torch.manual_seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    text = "the cat sat on the mat. the dog sat on the rug. " * 100
    vocab = sorted(set(text))
    encode = {char: i for i, char in enumerate(vocab)}
    data = torch.tensor([encode[char] for char in text], device=device)
    model = MiniGPT(len(vocab)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for step in range(300):
        starts = torch.randint(len(data) - model.context_length, (16,), device=device)
        offsets = torch.arange(model.context_length, device=device)
        indices = starts[:, None] + offsets
        x, y = data[indices], data[indices + 1]
        logits = model(x)
        loss = criterion(logits.reshape(-1, len(vocab)), y.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (step + 1) % 100 == 0:
            print(f"Step {step + 1}: loss={loss.item():.4f}")

    model.eval()
    prompt = "the cat"
    tokens = torch.tensor([[encode[c] for c in prompt]], device=device)
    with torch.inference_mode():
        logits = model(tokens)
        assert logits.shape == (1, len(prompt), len(vocab))
        changed = tokens.clone()
        changed[:, -1] = (changed[:, -1] + 1) % len(vocab)
        torch.testing.assert_close(logits[:, :-1], model(changed)[:, :-1], atol=1e-5, rtol=1e-4)
        generated = model.generate(tokens, 80)
        assert generated.shape == (1, len(prompt) + 80)
        assert torch.equal(generated[:, :len(prompt)], tokens)

    print("Vocabulary size:", len(vocab))
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    print("Logits shape:", logits.shape)
    print("Generated:", "".join(vocab[i] for i in generated[0].tolist()))
    print("Language model checks passed")


if __name__ == "__main__":
    main()
