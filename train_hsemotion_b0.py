"""
AffectNet + VGGFace2 预训练小骨干（HSEmotion enet_b0_8_best_vgaf, ~4.0M 参数）
一键零样本测评 + 温和微调脚本（预计总耗时 < 10 分钟！）

先安装依赖（只需一次）：
    pip install timm

运行：
    # 1. 先跑零样本（会立刻把 AffectNet 预训练 7 类权重存为 checkpoints/hsemotion_b0_zeroshot.pth 并测分）
    python train_hsemotion_b0.py --epochs 0

    # 2. 温和微调（约 6–10 分钟，低学习率保护 AffectNet + VGGFace2 特征）
    python train_hsemotion_b0.py --epochs 8

导出 ONNX（平台输入尺寸选 224x224、C=3，模型仅 ~16 MB）：
    python bench.py check --input-size 224 --channels 3
    python bench.py pack --input-size 224 --channels 3 --weights checkpoints/hsemotion_b0_zeroshot.pth
    # 或微调后的权重：
    python bench.py pack --input-size 224 --channels 3 --weights checkpoints/best_hsemotion_b0.pth
"""

import argparse
import csv
import os
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler
from torchvision import datasets

from model import build_model

try:
    from tqdm import tqdm as _tqdm
except ImportError:
    _tqdm = None

EXPECTED_CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# HSEmotion 8 类顺序: 0:Anger, 1:Contempt, 2:Disgust, 3:Fear, 4:Happiness, 5:Neutral, 6:Sadness, 7:Surprise
HSEMOTION_KEEP_IDX = [0, 2, 3, 4, 5, 6, 7]
HSEMOTION_URL = (
    "https://github.com/av-savchenko/face-emotion-recognition/raw/main/"
    "models/affectnet_emotions/enet_b0_8_best_vgaf.pt"
)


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


def load_hsemotion_into_student(ckpt_path: Path, device: torch.device) -> nn.Module:
    if not ckpt_path.exists():
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading AffectNet+VGGFace2 pretrained weights to {ckpt_path} ...", flush=True)
        urllib.request.urlretrieve(HSEMOTION_URL, str(ckpt_path))
        print("Download complete.", flush=True)

    raw_model = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    src_sd = raw_model.state_dict() if hasattr(raw_model, "state_dict") else raw_model

    student = build_model()
    dst_sd = student.state_dict()
    copied = 0
    for k, v in src_sd.items():
        if k in dst_sd and dst_sd[k].shape == v.shape:
            dst_sd[k] = v
            copied += 1

    # 自动定位 8 类分类头（兼容 classifier.weight / classifier.0.weight / classifier.1.weight 等）
    head_w_key = next(
        (k for k, v in src_sd.items() if k.endswith(".weight") and getattr(v, "ndim", 0) == 2 and v.shape[0] == 8),
        None,
    )
    if head_w_key is None:
        raise RuntimeError(f"Cannot find 8-class head in {ckpt_path}; tail keys={list(src_sd.keys())[-8:]}")
    head_b_key = head_w_key[: -len("weight")] + "bias"
    idx = torch.tensor(HSEMOTION_KEEP_IDX, dtype=torch.long)
    dst_sd["classifier.weight"] = src_sd[head_w_key][idx].clone()
    dst_sd["classifier.bias"] = src_sd[head_b_key][idx].clone()
    print(f"Mapped 8-class HSEmotion head ({head_w_key}) -> 7 classes (dropped Contempt).", flush=True)

    student.load_state_dict(dst_sd, strict=True)
    print(f"Loaded {copied}/{len(dst_sd) - 2} backbone tensors into tf_efficientnet_b0_ns.", flush=True)
    return student.to(device)


class TensorCacheDataset(Dataset):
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
                self.images[i] = torch.from_numpy(arr.copy()).permute(2, 0, 1)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.images[idx], self.labels_tensor[idx]


class GPUDomainAug:
    def __init__(self, device: torch.device, target_size: int = 224):
        self.target_size = target_size
        self.mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, x_uint8: torch.Tensor, train: bool = True) -> torch.Tensor:
        x = x_uint8.to(dtype=torch.float32) * (1.0 / 255.0)
        if x.shape[-2] != self.target_size or x.shape[-1] != self.target_size:
            x = F.interpolate(x, size=(self.target_size, self.target_size), mode="bilinear", align_corners=False)
        if train:
            b, c, h, w = x.shape
            flip_mask = torch.rand(b, 1, 1, 1, device=x.device) < 0.5
            x = torch.where(flip_mask, torch.flip(x, dims=[3]), x)
            bright = 1.0 + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.30
            contrast = 1.0 + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.30
            m = x.mean(dim=(2, 3), keepdim=True)
            x = ((x - m) * contrast + m * bright).clamp_(0.0, 1.0)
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


def load_devset_samples() -> list[tuple[str, int]]:
    labels_csv = Path("bench/devset/labels.csv")
    images_dir = Path("bench/devset/images")
    if not labels_csv.exists():
        return []
    samples = []
    with open(labels_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cols = list(row.keys())
            img_path = images_dir / row[cols[0]]
            if img_path.exists():
                samples.append((str(img_path), int(row[cols[1]])))
    return samples


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, aug: GPUDomainAug, device: torch.device, use_amp: bool, desc: str = "Eval"):
    model.eval()
    all_preds, all_targets = [], []
    for images, labels in progress(loader, total=len(loader), desc=desc, leave=False):
        images = aug(images.to(device, non_blocking=True), train=False)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_targets.append(labels.numpy())
    preds_arr = np.concatenate(all_preds)
    targets_arr = np.concatenate(all_targets)
    f1, acc, f1s = macro_f1_and_acc(preds_arr, targets_arr)
    return f1, acc, f1s, preds_arr, targets_arr


def make_weighted_sampler(labels_list: list[int], num_classes: int = 7, power: float = 0.75) -> WeightedRandomSampler:
    counts = np.bincount(np.array(labels_list, dtype=np.int64), minlength=num_classes).astype(np.float64)
    class_w = (1.0 / np.maximum(counts, 1.0)) ** power
    class_w[2] *= 1.15  # fear
    class_w[5] *= 1.10  # sad
    sample_w = [float(class_w[y]) for y in labels_list]
    return WeightedRandomSampler(weights=sample_w, num_samples=len(labels_list), replacement=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="HSEmotion EfficientNet-B0 (AffectNet+VGGFace2) zero-shot & fine-tune")
    parser.add_argument("--raf-dir", type=str, default=r"D:\2026.9-2027.1\SI100B project\DATASET")
    parser.add_argument("--fer-dir", type=str, default=r"D:\2026.9-2027.1\SI100B project\fer2013")
    parser.add_argument("--pretrained-ckpt", type=str, default="checkpoints/enet_b0_8_best_vgaf.pt")
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--cache-size", type=int, default=112)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr-backbone", type=float, default=2e-5)
    parser.add_argument("--lr-head", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-zero", type=str, default="checkpoints/hsemotion_b0_zeroshot.pth")
    parser.add_argument("--out-best", type=str, default="checkpoints/best_hsemotion_b0.pth")
    args = parser.parse_args()

    t_start = time.time()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    model = load_hsemotion_into_student(Path(args.pretrained_ckpt), device)
    out_zero = Path(args.out_zero)
    out_zero.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_zero)
    print(f"Saved zero-shot checkpoint: {out_zero}", flush=True)

    aug = GPUDomainAug(device, target_size=args.input_size)

    # 先快速评估零样本在 70 张 devset 上的表现（仅作参考，绝不参与训练！）
    dev_samples = load_devset_samples()
    if dev_samples:
        dev_ds = TensorCacheDataset(dev_samples, args.input_size, "devset")
        dev_loader = DataLoader(dev_ds, batch_size=70, shuffle=False, num_workers=0)
        df1, dacc, df1s, _, _ = evaluate(model, dev_loader, aug, device, use_amp, desc="Eval devset")
        print(f"[Zero-Shot] devset (70): Macro-F1={df1*100:.1f} Acc={dacc*100:.1f} | {format_per_class(df1s)}", flush=True)
    else:
        dev_loader = None

    if args.epochs <= 0:
        return

    raf_train_raw = datasets.ImageFolder(os.path.join(args.raf_dir, "train"))
    raf_test_raw = datasets.ImageFolder(os.path.join(args.raf_dir, "test"))
    fer_train_raw = datasets.ImageFolder(os.path.join(args.fer_dir, "train"))
    fer_test_raw = datasets.ImageFolder(os.path.join(args.fer_dir, "test"))
    for ds, name in [(raf_train_raw, "RAF train"), (raf_test_raw, "RAF test"), (fer_train_raw, "FER train"), (fer_test_raw, "FER test")]:
        verify_classes(ds, name)

    raf_train_ds = TensorCacheDataset(raf_train_raw.samples, args.cache_size, "RAF train")
    fer_train_ds = TensorCacheDataset(fer_train_raw.samples, args.cache_size, "FER train")
    raf_test_ds = TensorCacheDataset(raf_test_raw.samples, args.cache_size, "RAF test")
    fer_test_ds = TensorCacheDataset(fer_test_raw.samples, args.cache_size, "FER test")

    dual_set = ConcatDataset([raf_train_ds, fer_train_ds])
    dual_labels = raf_train_ds.labels + fer_train_ds.labels
    sampler = make_weighted_sampler(dual_labels, power=0.75)

    train_loader = DataLoader(dual_set, batch_size=args.batch_size, sampler=sampler, num_workers=0, pin_memory=use_amp, drop_last=True)
    raf_val_loader = DataLoader(raf_test_ds, batch_size=128, shuffle=False, num_workers=0, pin_memory=use_amp)
    fer_val_loader = DataLoader(fer_test_ds, batch_size=128, shuffle=False, num_workers=0, pin_memory=use_amp)

    # 差分学习率：保护 AffectNet+VGGFace2 骨干特征
    head_params = list(model.classifier.parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr_backbone},
            {"params": head_params, "lr": args.lr_head},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_best = Path(args.out_best)
    best_all = -1.0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = torch.zeros((), device=device)
        pbar = progress(train_loader, total=len(train_loader), desc=f"HSE-B0 E{epoch:02d}/{args.epochs}", leave=False)

        for step, (images, labels) in enumerate(pbar, start=1):
            images = aug(images.to(device, non_blocking=True), train=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.detach()
            if step % 30 == 0 or step == len(train_loader):
                pbar.set_postfix_str(f"loss={(running_loss.item() / step):.4f}")

        scheduler.step()
        avg_loss = running_loss.item() / max(len(train_loader), 1)
        rf1, racc, rf1s, rp, rt = evaluate(model, raf_val_loader, aug, device, use_amp, desc="Eval RAF")
        ff1, facc, _, fp, ft = evaluate(model, fer_val_loader, aug, device, use_amp, desc="Eval FER")
        af1, _, _ = macro_f1_and_acc(np.concatenate([rp, fp]), np.concatenate([rt, ft]))
        dev_str = ""
        if dev_loader is not None:
            df1, dacc, _, _, _ = evaluate(model, dev_loader, aug, device, use_amp, desc="Eval dev")
            dev_str = f" | dev={df1*100:.1f}"

        mark = ""
        if af1 > best_all:
            best_all = af1
            torch.save(model.state_dict(), out_best)
            mark = " *BEST*"

        dt = time.time() - t0
        em = (time.time() - t_start) / 60.0
        print(
            f"[HSE-B0] E{epoch:02d}/{args.epochs} ({dt:.1f}s, 总{em:.1f}m) | loss={avg_loss:.4f} | "
            f"RAF F1={rf1:.4f} Acc={racc:.4f} | FER F1={ff1:.4f} Acc={facc:.4f} | ALL={af1:.4f}{dev_str}{mark}\n"
            f"    RAF per-class F1: {format_per_class(rf1s)}",
            flush=True,
        )

    print(f"\n完成! Best ALL Macro-F1={best_all:.4f} | Saved: {out_best}", flush=True)


if __name__ == "__main__":
    main()