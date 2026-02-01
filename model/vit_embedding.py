import torch
import torch.nn as nn

class ViTEmbedding(nn.Module):
    def __init__(self, num_patches, embed_dim):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + 1, embed_dim)
        )
    
    def forward(self, x):
        B, N, D = x.shape
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.pos_embed
        return x

if __name__ == "__main__":
    images = torch.randn(10, 64, 64)
    model = ViTEmbedding(64, 64)
    print(model(images).shape)