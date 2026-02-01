import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import CIFAR10
import torchvision.transforms as transforms

class CIFAR10CLIP(Dataset):
    def __init__(self, dataset, class_names, tokenizer, template):
        self.dataset = dataset
        self.class_names = class_names
        self.tokenizer = tokenizer
        self.template = template

    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        text = self.template.format(self.class_names[label])
        tokens = self.tokenizer(text)
        return image, tokens

    def __len__(self):
        return len(self.dataset)
    
if __name__ == "__main__":
    # 1. 定义文本模板（CLIP风格，让文本更贴近自然语言）
    template = "a photo of a {}"  # 比如 label=0 → "a photo of a airplane"

    # 2. CIFAR10的类别名（顺序和标签一一对应，0-9）
    class_names = [
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck"
    ]

    # 3. 简单的文本tokenizer（新手友好版，实际可替换为HuggingFace Tokenizer）
    class SimpleTokenizer:
        def __init__(self, vocab=None, max_len=10):
            # 构建词汇表：token → 整数ID
            self.vocab = vocab if vocab is not None else self._build_vocab()
            self.max_len = max_len  # 文本序列最大长度
            # 反向词汇表（可选，用于调试）
            self.idx2token = {v: k for k, v in self.vocab.items()}

        def _build_vocab(self):
            # 基于CIFAR10类别和模板构建基础词汇表
            base_tokens = ["<PAD>", "<UNK>", "a", "photo", "of"] + class_names
            return {token: idx for idx, token in enumerate(base_tokens)}

        def __call__(self, text):
            """将文本转为固定长度的整数token张量"""
            # 拆分文本为token（简单按空格拆分）
            tokens = text.lower().split()
            # 转换为整数ID（未知token用<UNK>的ID=1）
            token_ids = [self.vocab.get(token, 1) for token in tokens]
            # 补PAD（ID=0）到max_len长度
            if len(token_ids) < self.max_len:
                token_ids += [0] * (self.max_len - len(token_ids))
            # 截断过长的序列（防止超出max_len）
            elif len(token_ids) > self.max_len:
                token_ids = token_ids[:self.max_len]
            # 转为torch张量（long类型，适配nn.Embedding）
            return torch.tensor(token_ids, dtype=torch.long)

    # 4. 图像预处理（适配CLIP的图像编码器输入）
    img_transform = transforms.Compose([
        transforms.Resize((224, 224)),  # CIFAR10原图32x32，缩放到224x224
        transforms.ToTensor(),          # 转为张量 [3, 224, 224]
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet均值
            std=[0.229, 0.224, 0.225]    # ImageNet标准差
        )
    ])
    
    # 1. 加载原生CIFAR10数据集（训练集）
    # root="data"：数据集会下载到当前目录的data文件夹下
    cifar10_train = CIFAR10(
        root="data",
        train=True,
        download=True,  # 自动下载数据集（首次运行需要）
        transform=img_transform  # 图像预处理
    )

    # 2. 实例化tokenizer
    tokenizer = SimpleTokenizer(max_len=10)

    # 3. 实例化CIFAR10CLIP数据集
    cifar10_clip = CIFAR10CLIP(
        dataset=cifar10_train,
        class_names=class_names,
        tokenizer=tokenizer,
        template=template
    )

    # 4. 实例化DataLoader（批量加载数据）
    dataloader = DataLoader(
        cifar10_clip,
        batch_size=8,     # 批次大小：每次返回8个样本
        shuffle=True,     # 训练时打乱数据（关键！避免过拟合）
        num_workers=0     # Windows系统建议设为0（多线程可能报错）
    )
    
    # 遍历DataLoader，验证数据格式是否符合MiniCLIP要求
    for batch_idx, (images, text_tokens) in enumerate(dataloader):
        print(f"=== 批次 {batch_idx+1} ===")
        # 打印数据形状（适配MiniCLIP的forward输入）
        print(f"图像形状: {images.shape}")  # [8, 3, 224, 224] → MiniCLIP的images输入
        print(f"文本token形状: {text_tokens.shape}")  # [8, 10] → MiniCLIP的texts输入
        
        # 打印示例：看文本token对应的原始文本
        # 取第一个样本的token，转回文本（调试用）
        sample_tokens = text_tokens[0].numpy()
        sample_text = " ".join([tokenizer.idx2token.get(idx, "<PAD>") for idx in sample_tokens])
        print(f"第一个样本的文本token对应内容: {sample_text}")
        
        # 只打印前2个批次（避免输出过长）
        if batch_idx >= 1:
            break