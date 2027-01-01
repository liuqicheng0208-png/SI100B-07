import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder

from bench.transforms import RGB_MEAN, RGB_STD
from model import build_model


def get_class_weights(dataset, device):
    if isinstance(dataset, ConcatDataset):
        targets = np.concatenate([np.array(ds.targets) for ds in dataset.datasets])
    else:
        targets = np.array(dataset.targets)
    counts = np.bincount(targets)
    print("合并后训练集各类别样本数:", dict(enumerate(counts)))
    weights = 1.0 / np.sqrt(counts)
    weights = weights / weights.sum() * len(counts)
    print("计算得到的类别权重:", np.round(weights, 3))
    return torch.tensor(weights, dtype=torch.float32, device=device)


def load_devset(dev_dir, transform):
    dev_path = Path(dev_dir)
    if not dev_path.exists():
        return []
    class_names = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
    samples = []
    for idx, name in enumerate(class_names):
        folder = dev_path / name
        if not folder.exists():
            continue
        for p in folder.iterdir():
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                img = Image.open(p).convert("RGB")
                samples.append((transform(img), idx))
    return samples


@torch.no_grad()
@torch.no_grad()
def evaluate_devset(model, dev_samples, device):
    model.eval()
    if not dev_samples:
        return 0.0, 0.0, []
    xs = torch.stack([x for x, _ in dev_samples]).to(device)
    ys = np.array([y for _, y in dev_samples])
    preds = model(xs).argmax(dim=1).cpu().numpy()

    per_class = []
    for c in range(7):
        tp = np.sum((preds == c) & (ys == c))
        fp = np.sum((preds == c) & (ys != c))
        fn = np.sum((preds != c) & (ys == c))
        denom = 2 * tp + fp + fn
        per_class.append((2 * tp / denom) if denom > 0 else 0.0)

    macro_f1 = float(np.mean(per_class)) * 100
    acc = float((preds == ys).mean()) * 100
    return macro_f1, acc, per_class


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    fer_train_path = "datasets/fer2013/extracted/train"
    raf_train_path = r"D:/2026.9-2027.1/SI100B project/DATASET/train"
    init_weights = "checkpoints/best_dev_f1.pth"
    save_weights = "checkpoints/best_dev_f1_rafdb.pth"
    dev_dir = "bench/devset"

    batch_size = 64
    epochs = 10
    lr = 1e-4

    train_tf = transforms.Compose([
        transforms.Resize((112, 112)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=RGB_MEAN, std=RGB_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((112, 112)),
        transforms.ToTensor(),
        transforms.Normalize(mean=RGB_MEAN, std=RGB_STD),
    ])

    fer_train = ImageFolder(fer_train_path, transform=train_tf)
    raf_train = ImageFolder(raf_train_path, transform=train_tf)
    assert fer_train.class_to_idx == raf_train.class_to_idx, "FER2013 与 RAF-DB 类别映射不一致！"
    print("类别映射已对齐:", fer_train.class_to_idx)

    trainset = ConcatDataset([fer_train, raf_train])
    # Windows 下 num_workers=0 最稳定，不会触发 error code 1455
    train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)

    dev_samples = load_devset(dev_dir, eval_tf)
    print(f"已加载本地 devset: {len(dev_samples)} 张")

    model = build_model().to(device)
    model.load_state_dict(torch.load(init_weights, map_location=device))
    print(f"已加载初始最高分权重: {init_weights}")

    base_f1, base_acc, base_cls = evaluate_devset(model, dev_samples, device)
    cls_str = " | ".join(f"{i}:{v:.2f}" for i, v in enumerate(base_cls))
    print(f"微调前基准 -> Dev F1: {base_f1:.1f} (Acc: {base_acc:.1f}) | {cls_str}")

    class_weights = get_class_weights(trainset, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_f1 = base_f1
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)

        scheduler.step()
        dev_f1, dev_acc, dev_cls = evaluate_devset(model, dev_samples, device)
        cls_str = " | ".join(f"{i}:{v:.2f}" for i, v in enumerate(dev_cls))
        print(
            f"Epoch [{epoch:02d}/{epochs}] ({time.time()-t0:.1f}s) | "
            f"Loss: {running_loss/total:.4f} | Train: {correct/total:.4f} | "
            f"Dev F1: {dev_f1:.1f} (Acc: {dev_acc:.1f}) | {cls_str}"
        )

        if dev_f1 >= best_f1:
            best_f1 = dev_f1
            torch.save(model.state_dict(), save_weights)
            print(f"  --> 刷新最高分！已保存至 {save_weights} (Best Dev F1: {best_f1:.1f})")

    print(f"微调完成！微调前: {base_f1:.1f} -> 微调后最高: {best_f1:.1f}")


if __name__ == "__main__":
    main()