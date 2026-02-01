import torch
import torch.nn as nn
from .transformer_block import TransformerBlock

class TextEncoder(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim=64,
        max_len=20,
        depth=4,
        num_heads=4,
    ):
        super().__init__()

        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Parameter(
            torch.randn(1, max_len + 1, embed_dim) * 0.02
        )

        self.cls_token = nn.Parameter(
            torch.randn(1, 1, embed_dim) * 0.02
        )

        self.blocks = nn.Sequential(
            *[TransformerBlock(embed_dim, num_heads) for _ in range(depth)]
        )

        self.norm = nn.LayerNorm(embed_dim)

        # projection head（CLIP 必须）
        self.text_proj = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, tokens):
        """
        tokens: [B, L]
        """
        B, L = tokens.shape

        x = self.token_embed(tokens)           # [B, L, D]

        cls = self.cls_token.expand(B, -1, -1) # [B, 1, D]
        x = torch.cat([cls, x], dim=1)         # [B, L+1, D]

        x = x + self.pos_embed[:, : L + 1]

        x = self.blocks(x)
        x = self.norm(x)

        text_feat = x[:, 0]                    # CLS token
        text_emb = self.text_proj(text_feat)
        text_emb = nn.functional.normalize(text_emb, dim=-1)

        return text_emb

if __name__ == "__main__":
    input = torch.randint(0, 25, (10, 20))
    model = TextEncoder(vocab_size=26)
    print(model(input).shape)