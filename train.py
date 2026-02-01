import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import CIFAR10
import torchvision.transforms as transforms
from dataset import CIFAR10CLIP
from model.vit import VisionTransformer
from model.text_encoder import TextEncoder
from mini_clip import MiniCLIP



device = 'cuda' if torch.cuda.is_available() else 'cpu'
EMB_DIM = 64
template = "a photo of a {}"
class_names = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

class SimpleTokenizer:
    def __init__(self, vocab=None, max_len=5):
        self.vocab = vocab if vocab is not None else self._build_vocab()
        self.max_len = max_len
        self.idx2token = {v: k for k, v in self.vocab.items()}

    def _build_vocab(self):
        base_tokens = ["<PAD>", "<UNK>", "a", "photo", "of"] + class_names
        return {token: idx for idx, token in enumerate(base_tokens)}

    def __call__(self, text):
        tokens = text.lower().split()
        token_ids = [self.vocab.get(token, 1) for token in tokens]
        if len(token_ids) < self.max_len:
            token_ids += [0] * (self.max_len - len(token_ids))
        elif len(token_ids) > self.max_len:
            token_ids = token_ids[:self.max_len]
        return torch.tensor(token_ids, dtype=torch.long)

train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.4914, 0.4822, 0.4465],
        std=[0.2470, 0.2435, 0.2616]
    )
])

cifar10_train = CIFAR10(
        root="data",
        train=True,
        download=True,
        transform=train_transform
    )

tokenizer = SimpleTokenizer(max_len=5)
VOCAB_SIZE = len(tokenizer.vocab)

cifar10_clip = CIFAR10CLIP(
        dataset=cifar10_train,
        class_names=class_names,
        tokenizer=tokenizer,
        template=template
    )

dataloader = DataLoader(
        cifar10_clip,
        batch_size=8,
        shuffle=True,
        num_workers=0
    )
    

image_encoder = VisionTransformer().to(device)
text_encoder = TextEncoder(VOCAB_SIZE).to(device)
model = MiniCLIP(image_encoder, text_encoder, EMB_DIM).to(device)

optimizer = optim.AdamW(model.parameters(), lr=1e-3)

def clip_loss(logits):
    B = logits.size(0)
    labels = torch.arange(B, device=logits.device)
    loss_i = F.cross_entropy(logits, labels)
    loss_t = F.cross_entropy(logits.t(), labels)
    return (loss_i + loss_t) / 2

model.train()

for epoch in range(5):
    for step, (images, texts) in enumerate(dataloader):
        images = images.to(device)
        texts = texts.to(device)
        
        logits = model(images, texts)
        loss = clip_loss(logits)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if step % 100 == 0:
            with torch.no_grad():
                B = logits.size(0)
                diag_mean = logits.diag().mean().item()
                off_diag_mean = ((logits.sum() - logits.diag().sum()) / (B * B - B)).item()
                
                logit_scale = model.logit_scale.exp().item()
                
                img_emb = F.normalize(model.image_encoder(images), dim=-1)
                txt_emb = F.normalize(model.text_encoder(texts), dim=-1)
                img_norm = img_emb.norm(dim=1).mean().item()
                txt_norm = txt_emb.norm(dim=1).mean().item()
            print(
                f"[Epoch {epoch} Step {step}] "
                f"loss={loss.item():.4f} | "
                f"diag={diag_mean:.2f} off={off_diag_mean:.2f} | "
                f"logit_scale={logit_scale:.2f} | "
                f"img_norm={img_norm:.2f} txt_norm={txt_norm:.2f}"
            )

def zeroshot_eval(model, dataloader, class_names, tokenizer, template):
    model.eval()
    
    texts = [template.format(c) for c in class_names]
    tokens = torch.stack([tokenizer(t) for t in texts]).cuda()
    text_emb = model.text_encoder(tokens)
    text_emb = F.normalize(text_emb, dim=-1)
    
    correct, total = 0, 0
    
    for images, labels in dataloader:
        images = images.cuda()
        labels = labels.cuda()
        if labels.dim() > 1:
            labels = labels.argmax(dim=1)

        img_emb = model.image_encoder(images)
        img_emb = F.normalize(img_emb, dim=-1)
        
        logits = img_emb @ text_emb.t()
        preds = logits.argmax(dim=1)
        
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        
    acc = correct / total
    print(f"Zero-shot accuracy: {acc * 100:.2f}%")

zeroshot_eval(model, dataloader, class_names, tokenizer, template)