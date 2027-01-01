"""
双数据集训练脚本（RAF-DB + FER2013，加速版 + 进度条）—— 适配 si100b-bench-kit Route C (EmotionSEResNet)

用法（在 si100b-bench-kit 目录下运行）：
    # 推荐（开启多进程预取 + cudnn.benchmark + channels_last + AMP + fused AdamW）
    python train_dual_seresnet.py

    # 极致加速（将图片预加载并 Resize 到内存，约占 1.9 GB 内存，彻底消除磁盘 I/O）
    python train_dual_seresnet.py --cache-ram

    # 如果显存足够，可尝试加大 batch_size 进一步提速
    python train_dual_seresnet.py --batch-size 32 --accum-steps 1 --cache-ram

导出 ONNX：
    python bench.py pack --input-size 112 --channels 3 --ckpt checkpoints/best_dual_seresnet.pth
"""

import argparse
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision import datasets, transforms

from model import build_model

try:
    from tqdm import tqdm as _tqdm
except ImportError:
    _tqdm = None

EXPECTED_CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class _SimpleBar:
    """当未安装 tqdm 时的轻量级终端进度条（零额外依赖）。"""

    def __init__(self, iterable=None, total: int | None = None, desc: str = "", leave: bool = True, width: int = 24):
        self.iterable = iterable
        self.total = total if total is not None else (len(iterable) if hasattr(iterable, "__len__") else 0)
        self.desc = desc
        self.leave = leave
        self.width = width
        self.n = 0
        self.postfix = ""
        self.t0 = time.time()
        self.last_draw = 0.0

    def __iter__(self):
        for item in self.iterable:
            yield item
            self.update(1)
        self.close()

    def set_postfix_str(self, s: str) -> None:
        self.postfix = f" | {s}" if s else ""

    def update(self, n: int = 1) -> None:
        self.n += n
        now = time.time()
        if self.n < self.total and now - self.last_draw < 0.15:
            return
        self.last_draw = now
        elapsed = max(now - self.t0, 1e-6)
        rate = self.n / elapsed
        if self.total > 0:
            frac = min(self.n / self.total, 1.0)
            filled = int(self.width * frac)
            bar = "█" * filled + "░" * (self.width - filled)
            eta = (self.total - self.n) / max(rate, 1e-6)
            line = f"\r{self.desc} [{bar}] {self.n}/{self.total} ({frac * 100:5.1f}%) | {rate:5.1f} it/s | ETA {eta:5.1f}s{self.postfix}"
        else:
            line = f"\r{self.desc} {self.n} it | {rate:5.1f} it/s{self.postfix}"
        sys.stdout.write(line)
        sys.stdout.flush()

    def close(self) -> None:
        if self.leave:
            sys.stdout.write("\n")
        else:
            sys.stdout.write("\r" + " " * 110 + "\r")
        sys.stdout.flush()


def progress(iterable, total: int | None = None, desc: str = "", leave: bool = True):
    if _tqdm is not None:
        return _tqdm(iterable, total=total, desc=desc, leave=leave, dynamic_ncols=True)
    return _SimpleBar(iterable, total=total, desc=desc, leave=leave)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def verify_classes(ds: datasets.ImageFolder, name: str) -> None:
    if ds.classes != EXPECTED_CLASSES:
        raise ValueError(
            f"[{name}] 类别顺序不匹配!\n"
            f"  期望: {EXPECTED_CLASSES}\n"
            f"  实际: {ds.classes}"
        )


class CachedDataset(Dataset):
    """一次性多线程将图片读入内存并 Resize，后续每个 epoch 零磁盘 I/O。"""

    def __init__(self, image_folder: datasets.ImageFolder, size: int, transform, name: str):
        self.samples = image_folder.samples
        self.classes = image_folder.classes
        self.transform = transform

        def _load(path: str) -> Image.Image:
            with Image.open(path) as img:
                return img.convert("RGB").resize((size, size), Image.BILINEAR)

        paths = [p for p, _ in self.samples]
        with ThreadPoolExecutor(max_workers=min(8, (os.cpu_count() or 4))) as ex:
            self.images = list(
                progress(ex.map(_load, paths), total=len(paths), desc=f"Cache {name:13s}", leave=True)
            )
        self.labels = [y for _, y in self.samples]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img = self.images[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]


def compute_class_weights(datasets_list: list, num_classes: int = 7) -> torch.Tensor:
    counts = np.zeros(num_classes, dtype=np.float64)
    for ds in datasets_list:
        for _, label in ds.samples:
            counts[label] += 1
    total = counts.sum()
    weights = np.sqrt(total / (num_classes * np.maximum(counts, 1.0)))
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def macro_f1_and_acc(preds: np.ndarray, targets: np.ndarray, num_classes: int = 7) -> tuple[float, float]:
    acc = float((preds == targets).mean())
    f1s = []
    for c in range(num_classes):
        tp = int(((preds == c) & (targets == c)).sum())
        fp = int(((preds == c) & (targets != c)).sum())
        fn = int(((preds != c) & (targets == c)).sum())
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom > 0 else 0.0)
    return float(np.mean(f1s)), acc


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    use_channels_last: bool,
    desc: str = "Eval",
) -> tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    all_preds = []
    all_targets = []
    for images, labels in progress(loader, total=len(loader), desc=desc, leave=False):
        if use_channels_last:
            images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        else:
            images = images.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_targets.append(labels.numpy())
    preds_arr = np.concatenate(all_preds)
    targets_arr = np.concatenate(all_targets)
    f1, acc = macro_f1_and_acc(preds_arr, targets_arr)
    return f1, acc, preds_arr, targets_arr


def make_loader(dataset, batch_size: int, shuffle: bool, num_workers: int, pin_memory: bool, drop_last: bool = False):
    kwargs = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast training of EmotionSEResNet on RAF-DB + FER2013")
    parser.add_argument("--raf-dir", type=str, default=r"D:\2026.9-2027.1\SI100B project\DATASET")
    parser.add_argument("--fer-dir", type=str, default=r"D:\2026.9-2027.1\SI100B project\fer2013")
    parser.add_argument("--input-size", type=int, default=112)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=16, help="8GB 显存安全值 16；AMP 下若不 OOM 可试 32")
    parser.add_argument("--accum-steps", type=int, default=2, help="梯度累积步数（等效 batch = batch_size * accum_steps）")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--num-workers", type=int, default=4, help="Windows 多进程加载；若报错可改成 0")
    parser.add_argument("--cache-ram", action="store_true", help="预加载并 Resize 图片到内存（约 1.9GB，显著减少磁盘 I/O）")
    parser.add_argument("--eval-every", type=int, default=1, help="每隔几个 epoch 评估一次（如设 2 可加快训练）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="checkpoints/best_dual_seresnet.pth")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    use_channels_last = device.type == "cuda"

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    print(
        f"Device: {device} | AMP: {use_amp} | channels_last: {use_channels_last} | "
        f"workers: {args.num_workers} | cache_ram: {args.cache_ram} | Input: 3x{args.input_size}x{args.input_size} | "
        f"bar: {'tqdm' if _tqdm is not None else 'builtin'}"
    )

    resize_op = [] if args.cache_ram else [transforms.Resize((args.input_size, args.input_size))]
    train_tf = transforms.Compose([
        *resize_op,
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),
    ])
    val_tf = transforms.Compose([
        *resize_op,
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    raf_train_raw = datasets.ImageFolder(os.path.join(args.raf_dir, "train"), transform=train_tf)
    raf_test_raw = datasets.ImageFolder(os.path.join(args.raf_dir, "test"), transform=val_tf)
    fer_train_raw = datasets.ImageFolder(os.path.join(args.fer_dir, "train"), transform=train_tf)
    fer_test_raw = datasets.ImageFolder(os.path.join(args.fer_dir, "test"), transform=val_tf)

    for ds, name in [
        (raf_train_raw, "RAF-DB train"),
        (raf_test_raw, "RAF-DB test"),
        (fer_train_raw, "FER2013 train"),
        (fer_test_raw, "FER2013 test"),
    ]:
        verify_classes(ds, name)

    if args.cache_ram:
        raf_train = CachedDataset(raf_train_raw, args.input_size, train_tf, "RAF-DB train")
        raf_test = CachedDataset(raf_test_raw, args.input_size, val_tf, "RAF-DB test")
        fer_train = CachedDataset(fer_train_raw, args.input_size, train_tf, "FER2013 train")
        fer_test = CachedDataset(fer_test_raw, args.input_size, val_tf, "FER2013 test")
        loader_workers = 0
    else:
        raf_train, raf_test, fer_train, fer_test = raf_train_raw, raf_test_raw, fer_train_raw, fer_test_raw
        loader_workers = args.num_workers

    print(
        f"Dataset sizes | RAF-DB: {len(raf_train)} train / {len(raf_test)} test | "
        f"FER2013: {len(fer_train)} train / {len(fer_test)} test"
    )

    train_set = ConcatDataset([raf_train, fer_train])
    train_loader = make_loader(train_set, args.batch_size, True, loader_workers, use_amp, drop_last=True)
    val_bs = max(args.batch_size * 4, 64)
    raf_val_loader = make_loader(raf_test, val_bs, False, loader_workers, use_amp)
    fer_val_loader = make_loader(fer_test, val_bs, False, loader_workers, use_amp)

    class_weights = compute_class_weights([raf_train_raw, fer_train_raw]).to(device)
    print("Class weights:", {c: round(float(w), 3) for c, w in zip(EXPECTED_CLASSES, class_weights.cpu())})

    model = build_model().to(device)
    if use_channels_last:
        model = model.to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {model.__class__.__name__} ({n_params:,} params)")

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    try:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay, fused=(device.type == "cuda")
        )
    except TypeError:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_score = -1.0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = torch.zeros((), device=device)
        optimizer.zero_grad(set_to_none=True)

        pbar = progress(
            train_loader,
            total=len(train_loader),
            desc=f"Epoch {epoch:02d}/{args.epochs}",
            leave=False,
        )
        for step, (images, labels) in enumerate(pbar, start=1):
            if use_channels_last:
                images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
            else:
                images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels) / args.accum_steps

            scaler.scale(loss).backward()
            running_loss += loss.detach() * args.accum_steps

            if step % args.accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            # 每 20 个 batch 刷新一次显示，避免频繁 CPU-GPU 同步拖慢速度
            if step % 20 == 0 or step == len(train_loader):
                pbar.set_postfix_str(f"loss={(running_loss.item() / step):.4f}")

        scheduler.step()
        avg_loss = running_loss.item() / max(len(train_loader), 1)
        lr_now = scheduler.get_last_lr()[0]

        do_eval = (epoch % args.eval_every == 0) or (epoch == args.epochs)
        if do_eval:
            raf_f1, raf_acc, raf_p, raf_t = evaluate(
                model, raf_val_loader, device, use_amp, use_channels_last, desc="Eval RAF-DB"
            )
            fer_f1, fer_acc, fer_p, fer_t = evaluate(
                model, fer_val_loader, device, use_amp, use_channels_last, desc="Eval FER2013"
            )
            comb_f1, comb_acc = macro_f1_and_acc(np.concatenate([raf_p, fer_p]), np.concatenate([raf_t, fer_t]))
            dt = time.time() - t0
            mark = ""
            if comb_f1 > best_score:
                best_score = comb_f1
                torch.save(model.state_dict(), out_path)
                mark = " *BEST*"
            print(
                f"Epoch {epoch:02d}/{args.epochs} ({dt:.1f}s) | lr={lr_now:.2e} | loss={avg_loss:.4f} | "
                f"RAF F1={raf_f1:.4f} Acc={raf_acc:.4f} | FER F1={fer_f1:.4f} Acc={fer_acc:.4f} | "
                f"ALL F1={comb_f1:.4f} Acc={comb_acc:.4f}{mark}",
                flush=True,
            )
        else:
            dt = time.time() - t0
            print(
                f"Epoch {epoch:02d}/{args.epochs} ({dt:.1f}s) | lr={lr_now:.2e} | loss={avg_loss:.4f}",
                flush=True,
            )

    print(f"\nDone! Best combined Macro-F1: {best_score:.4f} | Saved to: {out_path}")


if __name__ == "__main__":
    main()