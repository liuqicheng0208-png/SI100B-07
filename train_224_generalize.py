"""
224x224 域泛化强化版 ConvNeXt-Tiny 训练脚本（省内存 + 全 GPU 上采样，限时 <= 28 分钟）

核心改进：
  1. 内存缓存固定为 112x112 并直接原地写入预分配 uint8 Tensor（峰值 < 2 GB，彻底解决 OOM），
     每个 batch 送到 GPU 后再瞬间双线性上采样到 ConvNeXt-Tiny 原生 224x224（零 CPU 瓶颈）。
  2. 全程 RAF-DB + FER2013 联合训练 + GPU 域泛化增强（随机翻转、随机灰度、亮度/对比度、平移缩放、轻量遮挡）。
  3. 针对网站“恐惧召回率 24%、悲伤 36%”的问题，采用 power=0.80 平衡采样并轻微加权 fear(2) 与 sad(5)。

用法（在 si100b-bench-kit 目录下运行）：
    python train_224_generalize.py

导出 ONNX（注意平台输入尺寸改成 224x224、C=3）：
    python bench.py pack --input-size 224 --channels 3 --weights checkpoints/best_224_all.pth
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
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler
from torchvision import datasets
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from model import build_model

try:
    from tqdm import tqdm as _tqdm
except ImportError:
    _tqdm = None

EXPECTED_CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class _SimpleBar:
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
        sys.stdout.write("\n" if self.leave else "\r" + " " * 115 + "\r")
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
        raise ValueError(f"[{name}] 类别顺序不匹配! 期望 {EXPECTED_CLASSES}，实际 {ds.classes}")


class TensorCacheDataset(Dataset):
    """原地写入单个预分配 uint8 Tensor（cache_size 默认 112），杜绝 np.stack 多倍内存峰值。"""

    def __init__(self, samples: list[tuple[str, int]], cache_size: int, name: str):
        n = len(samples)
        self.labels = [y for _, y in samples]
        self.labels_tensor = torch.tensor(self.labels, dtype=torch.long)
        self.images = torch.empty((n, 3, cache_size, cache_size), dtype=torch.uint8)
        paths = [p for p, _ in samples]

        def _load(path: str) -> np.ndarray:
            with Image.open(path) as img:
                return np.asarray(img.convert("RGB").resize((cache_size, cache_size), Image.BILINEAR), dtype=np.uint8)

        with ThreadPoolExecutor(max_workers=min(8, (os.cpu_count() or 4))) as ex:
            for i, arr in enumerate(progress(ex.map(_load, paths), total=n, desc=f"Cache {name:10s}", leave=True)):
                self.images[i] = torch.from_numpy(arr).permute(2, 0, 1)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.images[idx], self.labels_tensor[idx]


class GPUDomainAug:
    """GPU 上完成 112->224 上采样 + 域泛化增强 + 归一化（极快且零 CPU 开销）。"""

    def __init__(self, device: torch.device, target_size: int, mean=IMAGENET_MEAN, std=IMAGENET_STD):
        self.target_size = target_size
        self.mean = torch.tensor(mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, x_uint8: torch.Tensor, train: bool = True) -> torch.Tensor:
        x = x_uint8.to(dtype=torch.float32) * (1.0 / 255.0)
        if x.shape[-2] != self.target_size or x.shape[-1] != self.target_size:
            x = F.interpolate(x, size=(self.target_size, self.target_size), mode="bilinear", align_corners=False)

        if train:
            b, c, h, w = x.shape
            # 1. 随机水平翻转 (p=0.5)
            flip_mask = torch.rand(b, 1, 1, 1, device=x.device) < 0.5
            x = torch.where(flip_mask, torch.flip(x, dims=[3]), x)

            # 2. 随机灰度化 (p=0.15)
            gray_mask = torch.rand(b, 1, 1, 1, device=x.device) < 0.15
            gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]).expand_as(x)
            x = torch.where(gray_mask, gray, x)

            # 3. 亮度 / 对比度扰动
            bright = 1.0 + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.40
            contrast = 1.0 + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.40
            mean_val = x.mean(dim=(2, 3), keepdim=True)
            x = (x - mean_val) * contrast + mean_val * bright
            x = x.clamp_(0.0, 1.0)

            # 4. 轻量随机缩放平移
            pad = max(4, h // 16)
            x_pad = F.pad(x, (pad, pad, pad, pad), mode="replicate")
            dy = int(torch.randint(0, 2 * pad + 1, (1,)).item())
            dx = int(torch.randint(0, 2 * pad + 1, (1,)).item())
            x = x_pad[:, :, dy:dy + h, dx:dx + w]

            # 5. 轻量随机遮挡 (p=0.15)
            if torch.rand(1).item() < 0.15:
                eh = max(8, h // 6)
                ew = max(8, w // 6)
                ey = int(torch.randint(0, h - eh + 1, (1,)).item())
                ex = int(torch.randint(0, w - ew + 1, (1,)).item())
                x[:, :, ey:ey + eh, ex:ex + ew] = 0.5

        return (x - self.mean) / self.std


def macro_f1_and_acc(preds: np.ndarray, targets: np.ndarray, num_classes: int = 7) -> tuple[float, float, list[float]]:
    acc = float((preds == targets).mean())
    f1s = []
    for c in range(num_classes):
        tp = int(((preds == c) & (targets == c)).sum())
        fp = int(((preds == c) & (targets != c)).sum())
        fn = int(((preds != c) & (targets == c)).sum())
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom > 0 else 0.0)
    return float(np.mean(f1s)), acc, f1s


def format_per_class(f1s: list[float]) -> str:
    return " | ".join(f"{i}:{v:.2f}" for i, v in enumerate(f1s))


def make_weighted_sampler(labels_list: list[int], num_classes: int = 7, power: float = 0.8) -> WeightedRandomSampler:
    counts = np.bincount(np.array(labels_list, dtype=np.int64), minlength=num_classes).astype(np.float64)
    class_w = (1.0 / np.maximum(counts, 1.0)) ** power
    class_w[2] *= 1.15  # fear
    class_w[5] *= 1.10  # sad
    sample_w = [float(class_w[y]) for y in labels_list]
    return WeightedRandomSampler(weights=sample_w, num_samples=len(labels_list), replacement=True)


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    aug: GPUDomainAug,
    device: torch.device,
    use_amp: bool,
    use_channels_last: bool,
    desc: str = "Eval",
) -> tuple[float, float, list[float], np.ndarray, np.ndarray]:
    model.eval()
    all_preds, all_targets = [], []
    for images, labels in progress(loader, total=len(loader), desc=desc, leave=False):
        images = images.to(device, non_blocking=True)
        images = aug(images, train=False)
        if use_channels_last:
            images = images.to(memory_format=torch.channels_last)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_targets.append(labels.numpy())
    preds_arr = np.concatenate(all_preds)
    targets_arr = np.concatenate(all_targets)
    f1, acc, f1s = macro_f1_and_acc(preds_arr, targets_arr)
    return f1, acc, f1s, preds_arr, targets_arr


def build_pretrained_student() -> nn.Module:
    model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(in_features, len(EXPECTED_CLASSES))
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="224x224 Domain-Generalization ConvNeXt-Tiny (RAM-safe, < 30 min)")
    parser.add_argument("--raf-dir", type=str, default=r"D:\2026.9-2027.1\SI100B project\DATASET")
    parser.add_argument("--fer-dir", type=str, default=r"D:\2026.9-2027.1\SI100B project\fer2013")
    parser.add_argument("--input-size", type=int, default=224, help="GPU 上采样训练尺寸")
    parser.add_argument("--cache-size", type=int, default=112, help="内存缓存尺寸（112 仅占 ~1.9GB RAM）")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--accum-steps", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--label-smoothing", type=float, default=0.10)
    parser.add_argument("--max-minutes", type=float, default=28.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="checkpoints/best_224_all.pth")
    args = parser.parse_args()

    t_start = time.time()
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
        f"Device: {device} | Cache: {args.cache_size}x{args.cache_size} -> Train GPU: 3x{args.input_size}x{args.input_size} | "
        f"bs={args.batch_size}x{args.accum_steps} | lr={args.lr:.1e} | max_min={args.max_minutes}",
        flush=True,
    )

    raf_train_raw = datasets.ImageFolder(os.path.join(args.raf_dir, "train"))
    raf_test_raw = datasets.ImageFolder(os.path.join(args.raf_dir, "test"))
    fer_train_raw = datasets.ImageFolder(os.path.join(args.fer_dir, "train"))
    fer_test_raw = datasets.ImageFolder(os.path.join(args.fer_dir, "test"))

    for ds, name in [
        (raf_train_raw, "RAF-DB train"),
        (raf_test_raw, "RAF-DB test"),
        (fer_train_raw, "FER2013 train"),
        (fer_test_raw, "FER2013 test"),
    ]:
        verify_classes(ds, name)

    raf_train_ds = TensorCacheDataset(raf_train_raw.samples, args.cache_size, "RAF train")
    fer_train_ds = TensorCacheDataset(fer_train_raw.samples, args.cache_size, "FER train")
    raf_test_ds = TensorCacheDataset(raf_test_raw.samples, args.cache_size, "RAF test")
    fer_test_ds = TensorCacheDataset(fer_test_raw.samples, args.cache_size, "FER test")

    dual_set = ConcatDataset([raf_train_ds, fer_train_ds])
    dual_labels = raf_train_ds.labels + fer_train_ds.labels
    sampler = make_weighted_sampler(dual_labels, power=0.80)

    train_loader = DataLoader(dual_set, batch_size=args.batch_size, sampler=sampler, num_workers=0, pin_memory=use_amp, drop_last=True)
    raf_val_loader = DataLoader(raf_test_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=use_amp)
    fer_val_loader = DataLoader(fer_test_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=use_amp)
    aug = GPUDomainAug(device, target_size=args.input_size)

    try:
        print("Loading ImageNet pretrained ConvNeXt-Tiny (local cache)...", flush=True)
        model = build_pretrained_student().to(device)
    except Exception as e:
        print(f"[警告] 加载 ImageNet 预训练失败 ({e})，回退到随机初始化！", flush=True)
        model = build_model().to(device)

    if use_channels_last:
        model = model.to(memory_format=torch.channels_last)

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    try:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay, fused=(device.type == "cuda")
        )
    except TypeError:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.02)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_all = -1.0

    for epoch in range(1, args.epochs + 1):
        if (time.time() - t_start) > args.max_minutes * 60:
            print(f"[停止] 已达到时间上限 {args.max_minutes} 分钟，保留当前最佳权重。", flush=True)
            break

        t0 = time.time()
        model.train()
        running_loss = torch.zeros((), device=device)
        optimizer.zero_grad(set_to_none=True)

        pbar = progress(train_loader, total=len(train_loader), desc=f"224x224 E{epoch:02d}/{args.epochs}", leave=False)
        for step, (images, labels) in enumerate(pbar, start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            images = aug(images, train=True)
            if use_channels_last:
                images = images.to(memory_format=torch.channels_last)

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

            if step % 30 == 0 or step == len(train_loader):
                pbar.set_postfix_str(f"loss={(running_loss.item() / step):.4f}")

        scheduler.step()
        avg_loss = running_loss.item() / max(len(train_loader), 1)
        lr_now = scheduler.get_last_lr()[0]

        raf_f1, raf_acc, raf_f1s, raf_p, raf_t = evaluate(
            model, raf_val_loader, aug, device, use_amp, use_channels_last, desc="Eval RAF"
        )
        fer_f1, fer_acc, _, fer_p, fer_t = evaluate(
            model, fer_val_loader, aug, device, use_amp, use_channels_last, desc="Eval FER"
        )
        comb_f1, _, _ = macro_f1_and_acc(np.concatenate([raf_p, fer_p]), np.concatenate([raf_t, fer_t]))
        dt = time.time() - t0
        elapsed_min = (time.time() - t_start) / 60.0

        mark = ""
        if comb_f1 > best_all:
            best_all = comb_f1
            torch.save(model.state_dict(), out_path)
            mark = " *BEST*"

        print(
            f"[224] E{epoch:02d}/{args.epochs} ({dt:.1f}s, 总{elapsed_min:.1f}m) | lr={lr_now:.2e} | loss={avg_loss:.4f} | "
            f"RAF F1={raf_f1:.4f} Acc={raf_acc:.4f} | FER F1={fer_f1:.4f} Acc={fer_acc:.4f} | "
            f"ALL F1={comb_f1:.4f}{mark}\n"
            f"    RAF per-class F1: {format_per_class(raf_f1s)}",
            flush=True,
        )

    total_min = (time.time() - t_start) / 60.0
    print(f"\n完成! 总耗时 {total_min:.1f} 分钟 | Best ALL Macro-F1={best_all:.4f} | Saved to: {out_path}", flush=True)


if __name__ == "__main__":
    main()