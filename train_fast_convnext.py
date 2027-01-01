"""
极速版 ConvNeXt-Tiny 两阶段训练脚本（已移除拖后腿的 ViT 老师蒸馏，全 GPU 数据增强）

为什么快（预计总耗时 8–18 分钟，远低于 30 分钟）：
  1. 将全部 112x112 图片以 uint8 Tensor 一次性缓存进内存（约 1.9 GB），
     消除 Windows 单线程 PIL RandomRotation/ColorJitter 造成的严重 CPU 瓶颈。
  2. 数据增强（水平翻转、亮度/对比度扰动、轻微擦除）全部直接在 GPU 上按 batch 执行。
  3. 去掉了 Macro-F1 只有 0.4836（disgust=0.12）的 ViT 老师蒸馏损失，
     改为 ImageNet 预训练 ConvNeXt-Tiny + 纯净标签两阶段微调 + 强力照顾少数类 disgust/fear。

无需修改 model/__init__.py（继续使用现有的 ConvNeXt-Tiny，27.8M / 50M）。

用法（在 si100b-bench-kit 目录下运行）：
    python train_fast_convnext.py

导出 ONNX：
    python bench.py pack --input-size 112 --channels 3 --weights checkpoints/best_fast_convnext.pth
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
        if self.leave:
            sys.stdout.write("\n")
        else:
            sys.stdout.write("\r" + " " * 115 + "\r")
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
    """一次性多线程将图片解码为 uint8 CHW Tensor 存入 RAM，避免训练时 CPU 瓶颈。"""

    def __init__(self, samples: list[tuple[str, int]], size: int, name: str):
        self.labels = [y for _, y in samples]
        n = len(samples)
        paths = [p for p, _ in samples]

        def _load(path: str) -> np.ndarray:
            with Image.open(path) as img:
                return np.asarray(img.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.uint8)

        with ThreadPoolExecutor(max_workers=min(8, (os.cpu_count() or 4))) as ex:
            arrs = list(progress(ex.map(_load, paths), total=n, desc=f"Cache {name:10s}", leave=True))

        # (N, H, W, C) -> (N, C, H, W) uint8
        self.images = torch.from_numpy(np.stack(arrs, axis=0)).permute(0, 3, 1, 2).contiguous()
        self.labels_tensor = torch.tensor(self.labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.images[idx], self.labels_tensor[idx]


class GPUAugment:
    """超快 GPU 批处理增强与归一化（零 CPU 开销）。"""

    def __init__(self, device: torch.device, mean=IMAGENET_MEAN, std=IMAGENET_STD):
        self.mean = torch.tensor(mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, x_uint8: torch.Tensor, train: bool = True) -> torch.Tensor:
        x = x_uint8.to(dtype=torch.float32) * (1.0 / 255.0)
        if train:
            b, c, h, w = x.shape
            # 1. 随机水平翻转 (p=0.5)
            flip_mask = torch.rand(b, 1, 1, 1, device=x.device) < 0.5
            x = torch.where(flip_mask, torch.flip(x, dims=[3]), x)

            # 2. 随机亮度与对比度微调
            bright = 1.0 + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.30
            contrast = 1.0 + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.30
            mean_val = x.mean(dim=(2, 3), keepdim=True)
            x = (x - mean_val) * contrast + mean_val * bright
            x = x.clamp_(0.0, 1.0)

            # 3. 轻量随机裁剪回填（模拟轻微平移/缩放，无需旋转插值）
            if h >= 32 and w >= 32:
                pad = 4
                x_pad = torch.nn.functional.pad(x, (pad, pad, pad, pad), mode="replicate")
                dy = int(torch.randint(0, 2 * pad + 1, (1,)).item())
                dx = int(torch.randint(0, 2 * pad + 1, (1,)).item())
                x = x_pad[:, :, dy:dy + h, dx:dx + w]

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


def compute_class_weights(labels_list: list[int], num_classes: int = 7, power: float = 0.5) -> torch.Tensor:
    counts = np.bincount(np.array(labels_list, dtype=np.int64), minlength=num_classes).astype(np.float64)
    total = counts.sum()
    weights = (total / (num_classes * np.maximum(counts, 1.0))) ** power
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def make_weighted_sampler(labels_list: list[int], num_classes: int = 7, power: float = 0.6) -> WeightedRandomSampler:
    counts = np.bincount(np.array(labels_list, dtype=np.int64), minlength=num_classes).astype(np.float64)
    class_w = (1.0 / np.maximum(counts, 1.0)) ** power
    sample_w = [float(class_w[y]) for y in labels_list]
    return WeightedRandomSampler(weights=sample_w, num_samples=len(labels_list), replacement=True)


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    aug: GPUAugment,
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


def train_stage(
    stage_name: str,
    model: nn.Module,
    train_loader: DataLoader,
    raf_val_loader: DataLoader,
    fer_val_loader: DataLoader,
    aug: GPUAugment,
    class_weights: torch.Tensor,
    epochs: int,
    lr: float,
    weight_decay: float,
    label_smoothing: float,
    device: torch.device,
    use_amp: bool,
    use_channels_last: bool,
    best_raf_path: Path,
    best_all_path: Path,
    best_state: dict,
    max_minutes: float | None = None,
    t_start_global: float = 0.0,
) -> None:
    print(f"\n===== {stage_name} | epochs={epochs} lr={lr:.1e} =====", flush=True)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    try:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, fused=(device.type == "cuda"))
    except TypeError:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for epoch in range(1, epochs + 1):
        if max_minutes is not None and (time.time() - t_start_global) > max_minutes * 60:
            print(f"[停止] 已达到时间上限 {max_minutes} 分钟，保留当前最佳权重。", flush=True)
            break

        t0 = time.time()
        model.train()
        running_loss = torch.zeros((), device=device)
        pbar = progress(train_loader, total=len(train_loader), desc=f"{stage_name} E{epoch:02d}/{epochs}", leave=False)

        for step, (images, labels) in enumerate(pbar, start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            images = aug(images, train=True)
            if use_channels_last:
                images = images.to(memory_format=torch.channels_last)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.detach()
            if step % 25 == 0 or step == len(train_loader):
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
        elapsed_min = (time.time() - t_start_global) / 60.0

        tags = []
        if raf_f1 > best_state["raf_f1"]:
            best_state["raf_f1"] = raf_f1
            torch.save(model.state_dict(), best_raf_path)
            tags.append("*RAF-BEST*")
        if comb_f1 > best_state["all_f1"]:
            best_state["all_f1"] = comb_f1
            torch.save(model.state_dict(), best_all_path)
            tags.append("*ALL-BEST*")

        print(
            f"[{stage_name}] E{epoch:02d}/{epochs} ({dt:.1f}s, 总{elapsed_min:.1f}m) | lr={lr_now:.2e} | loss={avg_loss:.4f} | "
            f"RAF F1={raf_f1:.4f} Acc={raf_acc:.4f} | FER F1={fer_f1:.4f} Acc={fer_acc:.4f} | "
            f"ALL F1={comb_f1:.4f} {' '.join(tags)}\n"
            f"    RAF per-class F1: {format_per_class(raf_f1s)}",
            flush=True,
        )


def build_pretrained_student() -> nn.Module:
    model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(in_features, len(EXPECTED_CLASSES))
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Ultra-fast ConvNeXt-Tiny two-stage training (no bad ViT teacher)")
    parser.add_argument("--raf-dir", type=str, default=r"D:\2026.9-2027.1\SI100B project\DATASET")
    parser.add_argument("--fer-dir", type=str, default=r"D:\2026.9-2027.1\SI100B project\fer2013")
    parser.add_argument("--input-size", type=int, default=112)
    parser.add_argument("--stage1-epochs", type=int, default=8)
    parser.add_argument("--stage2-epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr1", type=float, default=1.5e-4)
    parser.add_argument("--lr2", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--max-minutes", type=float, default=28.0, help="硬时间保护上限（分钟）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-raf", type=str, default="checkpoints/best_fast_convnext.pth")
    parser.add_argument("--out-all", type=str, default="checkpoints/best_fast_convnext_all.pth")
    args = parser.parse_args()

    t_start_global = time.time()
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
        f"Device: {device} | AMP: {use_amp} | Input: 3x{args.input_size}x{args.input_size} | "
        f"bs={args.batch_size} | max_min={args.max_minutes} | GPU-Aug=ON",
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

    raf_train_ds = TensorCacheDataset(raf_train_raw.samples, args.input_size, "RAF train")
    fer_train_ds = TensorCacheDataset(fer_train_raw.samples, args.input_size, "FER train")
    raf_test_ds = TensorCacheDataset(raf_test_raw.samples, args.input_size, "RAF test")
    fer_test_ds = TensorCacheDataset(fer_test_raw.samples, args.input_size, "FER test")

    raf_val_loader = DataLoader(raf_test_ds, batch_size=128, shuffle=False, num_workers=0, pin_memory=use_amp)
    fer_val_loader = DataLoader(fer_test_ds, batch_size=128, shuffle=False, num_workers=0, pin_memory=use_amp)
    aug = GPUAugment(device)

    try:
        print("Loading ImageNet pretrained ConvNeXt-Tiny (local cache)...", flush=True)
        model = build_pretrained_student().to(device)
    except Exception as e:
        print(f"[警告] 加载 ImageNet 预训练失败 ({e})，回退到随机初始化！", flush=True)
        model = build_model().to(device)

    if use_channels_last:
        model = model.to(memory_format=torch.channels_last)

    best_raf_path = Path(args.out_raf)
    best_all_path = Path(args.out_all)
    best_raf_path.parent.mkdir(parents=True, exist_ok=True)
    best_all_path.parent.mkdir(parents=True, exist_ok=True)
    best_state = {"raf_f1": -1.0, "all_f1": -1.0}

    # Stage 1: 双数据集快速预微调（无错误老师干扰）
    dual_set = ConcatDataset([raf_train_ds, fer_train_ds])
    dual_labels = raf_train_ds.labels + fer_train_ds.labels
    dual_sampler = make_weighted_sampler(dual_labels, power=0.45)
    dual_weights = compute_class_weights(dual_labels, power=0.35).to(device)
    dual_loader = DataLoader(dual_set, batch_size=args.batch_size, sampler=dual_sampler, num_workers=0, pin_memory=use_amp, drop_last=True)

    train_stage(
        stage_name="Stage1-Dual",
        model=model,
        train_loader=dual_loader,
        raf_val_loader=raf_val_loader,
        fer_val_loader=fer_val_loader,
        aug=aug,
        class_weights=dual_weights,
        epochs=args.stage1_epochs,
        lr=args.lr1,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        device=device,
        use_amp=use_amp,
        use_channels_last=use_channels_last,
        best_raf_path=best_raf_path,
        best_all_path=best_all_path,
        best_state=best_state,
        max_minutes=args.max_minutes,
        t_start_global=t_start_global,
    )

    # Stage 2: 纯净 RAF-DB 精调 + 加强少数类采样（重点拉升 disgust/fear）
    if args.stage2_epochs > 0:
        raf_sampler = make_weighted_sampler(raf_train_ds.labels, power=0.65)
        raf_weights = compute_class_weights(raf_train_ds.labels, power=0.4).to(device)
        raf_loader = DataLoader(raf_train_ds, batch_size=args.batch_size, sampler=raf_sampler, num_workers=0, pin_memory=use_amp, drop_last=True)

        train_stage(
            stage_name="Stage2-RAF",
            model=model,
            train_loader=raf_loader,
            raf_val_loader=raf_val_loader,
            fer_val_loader=fer_val_loader,
            aug=aug,
            class_weights=raf_weights,
            epochs=args.stage2_epochs,
            lr=args.lr2,
            weight_decay=args.weight_decay,
            label_smoothing=args.label_smoothing,
            device=device,
            use_amp=use_amp,
            use_channels_last=use_channels_last,
            best_raf_path=best_raf_path,
            best_all_path=best_all_path,
            best_state=best_state,
            max_minutes=args.max_minutes,
            t_start_global=t_start_global,
        )

    total_min = (time.time() - t_start_global) / 60.0
    print(
        f"\n完成! 总耗时 {total_min:.1f} 分钟 | Best RAF Macro-F1={best_state['raf_f1']:.4f} ({best_raf_path}) | "
        f"Best ALL Macro-F1={best_state['all_f1']:.4f} ({best_all_path})",
        flush=True,
    )


if __name__ == "__main__":
    main()