import torch
import torch.nn as nn
import math
import torch.nn.functional as F
from model.vit import VisionTransformer
from model.text_encoder import TextEncoder

class MiniCLIP(nn.Module):
    def __init__(self, image_encoder, text_encoder, emb_dim):
        super().__init__()
        self.image_encoder = image_encoder
        self.text_encoder = text_encoder
        self.logit_scale = nn.Parameter(torch.ones([]) * math.log(1 / 0.07))
        self.emb_dim = emb_dim

    def forward(self, images, texts):
        img_emb = self.image_encoder(images)   # [B, D]
        txt_emb = self.text_encoder(texts)   # [B, D]

        img_emb = F.normalize(img_emb, dim=-1)
        txt_emb = F.normalize(txt_emb, dim=-1)

        logits = img_emb @ txt_emb.t()
        logits = logits * self.logit_scale.exp()
        return logits

if __name__ == "__main__":
    text_encoder = TextEncoder(vocab_size=25)
    image_encoder = VisionTransformer()
    model = MiniCLIP(image_encoder, text_encoder, 32)
    images = torch.randn(10, 3, 32, 32)
    texts = torch.randint(0, 20, (10, 10))
    output = model(images, texts)
    print(output.shape)

def clip_loss(logits):
    B = logits.size(0)
    labels = torch.arange(B, device=logits.device)
    loss_i = F.cross_entropy(logits, labels)
    loss_t = F.cross_entropy(logits.t(), labels)
    return (loss_i + loss_t) / 2