"""
方案 B（极速离线知识蒸馏版）：
用本地已下载的 trpakov/vit-face-expression (~85.8M，仅作老师) 预计算软标签，
再两阶段微调 ConvNeXt-Tiny (~27.8M，合规学生) 冲刺 80+ Macro-F1！

速度说明（8GB CUDA GPU）：
  - Stage 0（预计算老师 logits，仅跑 1 次并缓存到磁盘）：约 2–4 分钟
  - Stage 1（RAF-DB + FER2013 双数据集蒸馏微调，10 轮）：约 6–12 分钟
  - Stage 2（纯净 RAF-DB 精调 + 温和类别平衡，15 轮）：约 4–8 分钟
  总耗时约 15–30 分钟（远低于 2 小时）。

用法（在 si100b-bench-kit 目录下运行）：
    python train_kd_convnext.py --cache-ram

导出 ONNX（推荐先打包 RAF-DB Macro-F1 最佳权重）：
    python bench.py check --input-size 112 --channels 3
    python bench.py pack --input-size 112 --channels 3 --weights checkpoints/best_kd_convnext.pth
"""

import argparse
import gc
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
from torchvision import datasets, transforms
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from model import build_model

try:
    from tqdm import tqdm as _tqdm
except ImportError:
    _tqdm = None

EXPECTED_CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# 将常见情绪命名统一映射到 EXPECTED_CLASSES
LABEL_ALIASES = {
    "angry": "angry", "anger": "angry",
    "disgust": "disgust", "disgusted": "disgust",
    "fear": "fear", "fearful": "fear",
    "happy": "happy", "happiness": "happy",
    "neutral": "neutral",
    "sad": "sad", "sadness": "sad",
    "surprise": "surprise", "surprised": "surprise",
}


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


def resolve_teacher_perm(id2label: dict) -> list[int]:
    """将老师模型的 id2label 顺序重排映射到 EXPECTED_CLASSES，防止静默标签错位。"""
    norm_to_idx = {}
    for k, v in id2label.items():
        key = LABEL_ALIASES.get(str(v).strip().lower())
        if key is None:
            raise ValueError(f"无法识别老师模型标签: {k} -> {v}")
        norm_to_idx[key] = int(k)
    missing = [c for c in EXPECTED_CLASSES if c not in norm_to_idx]
    if missing:
        raise ValueError(f"老师模型缺少类别: {missing} (id2label={id2label})")
    perm = [norm_to_idx[c] for c in EXPECTED_CLASSES]
    print(f"Teacher id2label: {id2label} -> perm to EXPECTED_CLASSES: {perm}", flush=True)
    return perm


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


class TeacherRawDataset(Dataset):
    def __init__(self, samples: list[tuple[str, int]], img_size: int, mean, std):
        self.samples = samples
        self.tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            return self.tf(img.convert("RGB")), label


@torch.inference_mode()
def precompute_teacher_logits(
    teacher_dir: str,
    datasets_to_cache: list[tuple[str, list[tuple[str, int]], Path]],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    use_tta: bool = False,
    check_val_samples: list[tuple[str, int]] | None = None,
) -> dict[str, torch.Tensor]:
    results = {}
    need_run = [(name, samples, path) for name, samples, path in datasets_to_cache if not path.exists()]
    for name, _, path in datasets_to_cache:
        if path.exists():
            print(f"[Stage 0] 加载已缓存老师 logits: {path}", flush=True)
            results[name] = torch.load(path, map_location="cpu", weights_only=True)

    if not need_run:
        return results

    from transformers import AutoImageProcessor, AutoModelForImageClassification

    print(f"[Stage 0] 加载本地老师模型: {teacher_dir}", flush=True)
    processor = AutoImageProcessor.from_pretrained(teacher_dir, local_files_only=True)
    teacher = AutoModelForImageClassification.from_pretrained(teacher_dir, local_files_only=True).to(device).eval()

    perm = resolve_teacher_perm(teacher.config.id2label)
    size_cfg = getattr(processor, "size", {}) or {}
    img_size = int(size_cfg.get("height", size_cfg.get("shortest_edge", 224)))
    mean = tuple(getattr(processor, "image_mean", (0.5, 0.5, 0.5)))
    std = tuple(getattr(processor, "image_std", (0.5, 0.5, 0.5)))
    use_amp = device.type == "cuda"

    # 可选：先在 RAF-DB test 上做一次快速体检，确认老师标签顺序完全正确
    if check_val_samples is not None:
        val_ds = TeacherRawDataset(check_val_samples, img_size, mean, std)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=use_amp)
        preds, targets = [], []
        for imgs, labels in progress(val_loader, total=len(val_loader), desc="Check teacher (RAF test)", leave=False):
            imgs = imgs.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = teacher(pixel_values=imgs).logits[:, perm]
            preds.append(logits.argmax(dim=1).cpu().numpy())
            targets.append(labels.numpy())
        f1, acc, f1s = macro_f1_and_acc(np.concatenate(preds), np.concatenate(targets))
        print(f"[Stage 0] 老师模型 RAF-DB test 体检: Macro-F1={f1:.4f} Acc={acc:.4f} | {format_per_class(f1s)}", flush=True)

    for name, samples, out_path in need_run:
        ds = TeacherRawDataset(samples, img_size, mean, std)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=use_amp)
        chunks = []
        for imgs, _ in progress(loader, total=len(loader), desc=f"Teacher {name:8s}", leave=True):
            imgs = imgs.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = teacher(pixel_values=imgs).logits[:, perm]
                if use_tta:
                    logits_flip = teacher(pixel_values=torch.flip(imgs, dims=[3])).logits[:, perm]
                    logits = 0.5 * (logits + logits_flip)
            chunks.append(logits.float().cpu())
        tensor = torch.cat(chunks, dim=0)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(tensor, out_path)
        results[name] = tensor
        print(f"[Stage 0] 已保存 {name} 老师 logits: {out_path} {tuple(tensor.shape)}", flush=True)

    # 立刻释放老师显存，把全部 8GB 留给学生
    del teacher, processor
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results


class KDStudentDataset(Dataset):
    """返回 (image, hard_label, teacher_logits)，支持一键预加载到内存加速。"""

    def __init__(
        self,
        samples: list[tuple[str, int]],
        teacher_logits: torch.Tensor | None,
        size: int,
        transform,
        cache_ram: bool,
        name: str,
    ):
        self.samples = samples
        self.labels = [y for _, y in samples]
        self.teacher_logits = teacher_logits
        self.transform = transform
        self.images = None

        if cache_ram:
            def _load(path: str) -> Image.Image:
                with Image.open(path) as img:
                    return img.convert("RGB").resize((size, size), Image.BILINEAR)

            paths = [p for p, _ in samples]
            with ThreadPoolExecutor(max_workers=min(8, (os.cpu_count() or 4))) as ex:
                self.images = list(
                    progress(ex.map(_load, paths), total=len(paths), desc=f"Cache {name:12s}", leave=True)
                )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        if self.images is not None:
            img = self.images[idx]
        else:
            with Image.open(self.samples[idx][0]) as raw:
                img = raw.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        label = self.labels[idx]
        if self.teacher_logits is not None:
            return img, label, self.teacher_logits[idx]
        return img, label


def compute_class_weights(labels_list: list[int], num_classes: int = 7, power: float = 0.5) -> torch.Tensor:
    counts = np.bincount(np.array(labels_list, dtype=np.int64), minlength=num_classes).astype(np.float64)
    total = counts.sum()
    weights = (total / (num_classes * np.maximum(counts, 1.0))) ** power
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def make_weighted_sampler(labels_list: list[int], num_classes: int = 7, power: float = 0.5) -> WeightedRandomSampler:
    counts = np.bincount(np.array(labels_list, dtype=np.int64), minlength=num_classes).astype(np.float64)
    class_w = (1.0 / np.maximum(counts, 1.0)) ** power
    sample_w = [float(class_w[y]) for y in labels_list]
    return WeightedRandomSampler(weights=sample_w, num_samples=len(labels_list), replacement=True)


def make_loader(dataset, batch_size: int, shuffle: bool, num_workers: int, pin_memory: bool, drop_last: bool = False, sampler=None):
    kwargs = dict(
        batch_size=batch_size,
        shuffle=(shuffle if sampler is None else False),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    use_channels_last: bool,
    desc: str = "Eval",
) -> tuple[float, float, list[float], np.ndarray, np.ndarray]:
    model.eval()
    all_preds, all_targets = [], []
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
    f1, acc, f1s = macro_f1_and_acc(preds_arr, targets_arr)
    return f1, acc, f1s, preds_arr, targets_arr


def train_stage(
    stage_name: str,
    model: nn.Module,
    train_loader: DataLoader,
    raf_val_loader: DataLoader,
    fer_val_loader: DataLoader,
    class_weights: torch.Tensor,
    epochs: int,
    lr: float,
    weight_decay: float,
    kd_alpha: float,
    kd_temp: float,
    label_smoothing: float,
    accum_steps: int,
    device: torch.device,
    use_amp: bool,
    use_channels_last: bool,
    best_raf_path: Path,
    best_all_path: Path,
    best_state: dict,
) -> None:
    print(f"\n===== {stage_name} | epochs={epochs} lr={lr:.1e} kd_alpha={kd_alpha} T={kd_temp} =====", flush=True)
    ce_loss_fn = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    try:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, fused=(device.type == "cuda"))
    except TypeError:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = torch.zeros((), device=device)
        optimizer.zero_grad(set_to_none=True)

        pbar = progress(train_loader, total=len(train_loader), desc=f"{stage_name} E{epoch:02d}/{epochs}", leave=False)
        for step, (images, labels, t_logits) in enumerate(pbar, start=1):
            if use_channels_last:
                images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
            else:
                images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            t_logits = t_logits.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                s_logits = model(images)
                loss_ce = ce_loss_fn(s_logits, labels)
                # KD 损失用 FP32 计算以保证数值稳定
                log_p_s = F.log_softmax(s_logits.float() / kd_temp, dim=1)
                p_t = F.softmax(t_logits.float() / kd_temp, dim=1)
                loss_kd = F.kl_div(log_p_s, p_t, reduction="batchmean") * (kd_temp ** 2)
                loss = ((1.0 - kd_alpha) * loss_ce + kd_alpha * loss_kd) / accum_steps

            scaler.scale(loss).backward()
            running_loss += loss.detach() * accum_steps

            if step % accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            if step % 20 == 0 or step == len(train_loader):
                pbar.set_postfix_str(f"loss={(running_loss.item() / step):.4f}")

        scheduler.step()
        avg_loss = running_loss.item() / max(len(train_loader), 1)
        lr_now = scheduler.get_last_lr()[0]

        raf_f1, raf_acc, raf_f1s, raf_p, raf_t = evaluate(
            model, raf_val_loader, device, use_amp, use_channels_last, desc="Eval RAF"
        )
        fer_f1, fer_acc, _, fer_p, fer_t = evaluate(
            model, fer_val_loader, device, use_amp, use_channels_last, desc="Eval FER"
        )
        comb_f1, comb_acc, _ = macro_f1_and_acc(np.concatenate([raf_p, fer_p]), np.concatenate([raf_t, fer_t]))
        dt = time.time() - t0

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
            f"[{stage_name}] E{epoch:02d}/{epochs} ({dt:.1f}s) | lr={lr_now:.2e} | loss={avg_loss:.4f} | "
            f"RAF F1={raf_f1:.4f} Acc={raf_acc:.4f} | FER F1={fer_f1:.4f} Acc={fer_acc:.4f} | "
            f"ALL F1={comb_f1:.4f} {' '.join(tags)}\n"
            f"    RAF per-class F1: {format_per_class(raf_f1s)}",
            flush=True,
        )


def build_pretrained_student() -> nn.Module:
    # 仅在训练时加载 ImageNet 预训练；model/__init__.py 仍保持 weights=None
    model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(in_features, len(EXPECTED_CLASSES))
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast Offline KD: ViT-Face-Expression -> ConvNeXt-Tiny")
    parser.add_argument("--raf-dir", type=str, default=r"D:\2026.9-2027.1\SI100B project\DATASET")
    parser.add_argument("--fer-dir", type=str, default=r"D:\2026.9-2027.1\SI100B project\fer2013")
    parser.add_argument("--teacher-dir", type=str, default=r"D:\2026.9-2027.1\SI100B project\models\vit-face-expression")
    parser.add_argument("--input-size", type=int, default=112, help="112 速度快且精度高；若想极限精度可试 224")
    parser.add_argument("--stage1-epochs", type=int, default=10, help="双数据集蒸馏轮数")
    parser.add_argument("--stage2-epochs", type=int, default=15, help="RAF-DB 精调轮数")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--accum-steps", type=int, default=1)
    parser.add_argument("--teacher-bs", type=int, default=64)
    parser.add_argument("--lr1", type=float, default=3e-4)
    parser.add_argument("--lr2", type=float, default=1e-4)
    parser.add_argument("--kd-alpha", type=float, default=0.6)
    parser.add_argument("--kd-temp", type=float, default=3.0)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--cache-ram", action="store_true", help="预加载图片到内存（112x112 约 1.9GB RAM）")
    parser.add_argument("--teacher-tta", action="store_true", help="老师计算 logits 时做原图+翻转平均（耗时翻倍但更稳）")
    parser.add_argument("--from-scratch", action="store_true", help="若无法下载 ImageNet 预训练可加此参数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-raf", type=str, default="checkpoints/best_kd_convnext.pth")
    parser.add_argument("--out-all", type=str, default="checkpoints/best_kd_convnext_all.pth")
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
        f"Device: {device} | AMP: {use_amp} | Input: 3x{args.input_size}x{args.input_size} | "
        f"bs={args.batch_size}x{args.accum_steps} | cache_ram={args.cache_ram} | bar={'tqdm' if _tqdm else 'builtin'}",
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

    # Stage 0: 预计算老师 logits（只跑一次，之后自动复用）
    ckpt_dir = Path("checkpoints")
    suffix = "_tta" if args.teacher_tta else ""
    teacher_logits = precompute_teacher_logits(
        teacher_dir=args.teacher_dir,
        datasets_to_cache=[
            ("raf", raf_train_raw.samples, ckpt_dir / f"teacher_logits_raf{suffix}.pt"),
            ("fer", fer_train_raw.samples, ckpt_dir / f"teacher_logits_fer{suffix}.pt"),
        ],
        device=device,
        batch_size=args.teacher_bs,
        num_workers=args.num_workers,
        use_tta=args.teacher_tta,
        check_val_samples=raf_test_raw.samples,
    )

    # 构建学生数据集
    resize_op = [] if args.cache_ram else [transforms.Resize((args.input_size, args.input_size))]
    train_tf = transforms.Compose([
        *resize_op,
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=8),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.08)),
    ])
    val_tf = transforms.Compose([
        *resize_op,
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    raf_train_ds = KDStudentDataset(
        raf_train_raw.samples, teacher_logits["raf"], args.input_size, train_tf, args.cache_ram, "RAF train"
    )
    fer_train_ds = KDStudentDataset(
        fer_train_raw.samples, teacher_logits["fer"], args.input_size, train_tf, args.cache_ram, "FER train"
    )
    raf_test_ds = KDStudentDataset(raf_test_raw.samples, None, args.input_size, val_tf, args.cache_ram, "RAF test")
    fer_test_ds = KDStudentDataset(fer_test_raw.samples, None, args.input_size, val_tf, args.cache_ram, "FER test")

    loader_workers = 0 if args.cache_ram else args.num_workers
    val_bs = max(args.batch_size * 2, 64)
    raf_val_loader = make_loader(raf_test_ds, val_bs, False, loader_workers, use_amp)
    fer_val_loader = make_loader(fer_test_ds, val_bs, False, loader_workers, use_amp)

    # 初始化学生模型（优先加载 ImageNet 预训练）
    if args.from_scratch:
        print("Training student ConvNeXt-Tiny from scratch (--from-scratch)", flush=True)
        model = build_model().to(device)
    else:
        try:
            print("Loading ImageNet pretrained weights for student ConvNeXt-Tiny...", flush=True)
            model = build_pretrained_student().to(device)
        except Exception as e:
            print(f"[警告] 下载 ImageNet 预训练失败 ({e})，回退到随机初始化！", flush=True)
            model = build_model().to(device)

    if use_channels_last:
        model = model.to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Student: ConvNeXt-Tiny ({n_params:,} / 50,000,000 params)", flush=True)

    best_raf_path = Path(args.out_raf)
    best_all_path = Path(args.out_all)
    best_raf_path.parent.mkdir(parents=True, exist_ok=True)
    best_all_path.parent.mkdir(parents=True, exist_ok=True)
    best_state = {"raf_f1": -1.0, "all_f1": -1.0}

    # Stage 1: 双数据集（RAF-DB + FER2013）知识蒸馏
    dual_set = ConcatDataset([raf_train_ds, fer_train_ds])
    dual_labels = raf_train_ds.labels + fer_train_ds.labels
    dual_weights = compute_class_weights(dual_labels, power=0.5).to(device)
    dual_loader = make_loader(dual_set, args.batch_size, True, loader_workers, use_amp, drop_last=True)

    train_stage(
        stage_name="Stage1-Dual",
        model=model,
        train_loader=dual_loader,
        raf_val_loader=raf_val_loader,
        fer_val_loader=fer_val_loader,
        class_weights=dual_weights,
        epochs=args.stage1_epochs,
        lr=args.lr1,
        weight_decay=args.weight_decay,
        kd_alpha=args.kd_alpha,
        kd_temp=args.kd_temp,
        label_smoothing=args.label_smoothing,
        accum_steps=args.accum_steps,
        device=device,
        use_amp=use_amp,
        use_channels_last=use_channels_last,
        best_raf_path=best_raf_path,
        best_all_path=best_all_path,
        best_state=best_state,
    )

    # Stage 2: 只用干净的 RAF-DB 精调 + 温和 WeightedRandomSampler 重点救 disgust/fear
    if args.stage2_epochs > 0:
        raf_sampler = make_weighted_sampler(raf_train_ds.labels, power=0.45)
        raf_loader = make_loader(
            raf_train_ds, args.batch_size, False, loader_workers, use_amp, drop_last=True, sampler=raf_sampler
        )
        raf_weights = compute_class_weights(raf_train_ds.labels, power=0.3).to(device)
        train_stage(
            stage_name="Stage2-RAF",
            model=model,
            train_loader=raf_loader,
            raf_val_loader=raf_val_loader,
            fer_val_loader=fer_val_loader,
            class_weights=raf_weights,
            epochs=args.stage2_epochs,
            lr=args.lr2,
            weight_decay=args.weight_decay,
            kd_alpha=0.5,
            kd_temp=args.kd_temp,
            label_smoothing=args.label_smoothing,
            accum_steps=args.accum_steps,
            device=device,
            use_amp=use_amp,
            use_channels_last=use_channels_last,
            best_raf_path=best_raf_path,
            best_all_path=best_all_path,
            best_state=best_state,
        )

    print(
        f"\n完成! Best RAF Macro-F1={best_state['raf_f1']:.4f} ({best_raf_path}) | "
        f"Best ALL Macro-F1={best_state['all_f1']:.4f} ({best_all_path})",
        flush=True,
    )


if __name__ == "__main__":
    main()