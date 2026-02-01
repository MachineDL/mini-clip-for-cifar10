import torch
import torch.nn as nn
from .attention import MultiHeadSelfAttention

class TransformerBlock(nn.Module):
    def __init__(self, dim=64, num_heads=8, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)

        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim*mlp_ratio), dim)
        )
    
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

if __name__ == "__main__":
    images = torch.randn(10, 64, 64)
    model = TransformerBlock(64, 8)
    output = model(images)
    print(output.shape)