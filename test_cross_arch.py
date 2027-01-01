"""
零成本本地跨架构融合测试脚本（不修改 model/、不浪费网站提交次数，约 20 秒跑完）

对比：
  1. 现有 4 模型 HSEmotion 集成 (19.7M, 网站 66.2)
  2. 叠加本地已训练的 ConvNeXt-Tiny best_224_all.pth (27.8M，合计 47.5M / 50M)
     在不同融合权重 (0.00 / 0.05 / 0.10 / 0.15 / 0.20 / 0.25) 下的表现
  3. 同步对比旧偏置 vs 新微幅偏置在 70 张 devset 上的 Macro-F1 / Accuracy

用法（在 si100b-bench-kit 目录下运行）：
    python test_cross_arch.py
"""

import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.models import convnext_tiny

from model import HSEmotionEnsemble

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

BIAS_OLD = (-0.30, 0.15, 0.0, 0.0, 0.15, 0.40, -0.15)   # 当前 66.2 版本
BIAS_NEW = (-0.42, 0.20, 0.0, 0.0, 0.15, 0.55, -0.15)   # 温和二阶精调


def load_devset_tensor(size: int = 224):
    labels_csv = Path("bench/devset/labels.csv")
    images_dir = Path("bench/devset/images")
    xs, ys = [], []
    with open(labels_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cols = list(row.keys())
            p = images_dir / row[cols[0]]
            if p.exists():
                with Image.open(p) as img:
                    arr = np.asarray(img.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
                arr = (arr.transpose(2, 0, 1) - IMAGENET_MEAN) / IMAGENET_STD
                xs.append(arr)
                ys.append(int(row[cols[1]]))
    return torch.from_numpy(np.stack(xs, axis=0)), np.array(ys)


def macro_f1_and_acc(preds: np.ndarray, targets: np.ndarray, num_classes: int = 7):
    acc = float((preds == targets).mean())
    f1s = []
    for c in range(num_classes):
        tp = int(((preds == c) & (targets == c)).sum())
        fp = int(((preds == c) & (targets != c)).sum())
        fn = int(((preds != c) & (targets == c)).sum())
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom > 0 else 0.0)
    return float(np.mean(f1s)), acc, f1s


@torch.inference_mode()
def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_dev, y_dev = load_devset_tensor(224)
    x_dev = x_dev.to(device)
    x_flip = torch.flip(x_dev, dims=[3])

    # 1. 加载 HSEmotion 4 模型集成（获取未加 bias 的平均概率）
    hse = HSEmotionEnsemble().to(device).eval()
    hse.load_state_dict(torch.load("checkpoints/hse_ensemble.pth", map_location=device, weights_only=True), strict=True)

    def tta_probs(m: nn.Module):
        return 0.5 * (F.softmax(m(x_dev), dim=1) + F.softmax(m(x_flip), dim=1))

    p_hse = (
        hse.w[0] * tta_probs(hse.m_vgaf)
        + hse.w[1] * tta_probs(hse.m_mtl)
        + hse.w[2] * tta_probs(hse.m_afew)
        + hse.w[3] * tta_probs(hse.m_b2)
    )
    n_hse = sum(p.numel() for p in hse.parameters())

    # 2. 加载 ConvNeXt-Tiny (checkpoints/best_224_all.pth)
    cnx_path = Path("checkpoints/best_224_all.pth")
    if not cnx_path.exists():
        print(f"未找到 {cnx_path}，只对比新旧偏置。")
        p_cnx = None
        n_cnx = 0
    else:
        cnx = convnext_tiny(weights=None)
        cnx.classifier[2] = nn.Linear(cnx.classifier[2].in_features, 7)
        cnx.load_state_dict(torch.load(str(cnx_path), map_location=device, weights_only=True), strict=True)
        cnx = cnx.to(device).eval()
        p_cnx = tta_probs(cnx)
        n_cnx = sum(p.numel() for p in cnx.parameters())

    print(f"Params | HSE-4: {n_hse:,} | ConvNeXt-Tiny: {n_cnx:,} | Total: {n_hse + n_cnx:,} / 50,000,000\n")

    weights_to_test = [0.00] if p_cnx is None else [0.00, 0.05, 0.10, 0.15, 0.20, 0.25]
    for bias_name, bias_vals in [("BIAS_OLD (66.2)", BIAS_OLD), ("BIAS_NEW (精调)", BIAS_NEW)]:
        print(f"=== {bias_name}: {bias_vals} ===")
        bias_t = torch.tensor(bias_vals, dtype=torch.float32, device=device)
        for wc in weights_to_test:
            probs = p_hse if (p_cnx is None or wc == 0.0) else (1.0 - wc) * p_hse + wc * p_cnx
            logits = torch.log(probs.clamp_min(1e-7)) + bias_t
            preds = logits.argmax(dim=1).cpu().numpy()
            f1, acc, f1s = macro_f1_and_acc(preds, y_dev)
            detail = " | ".join(f"{i}:{v:.2f}" for i, v in enumerate(f1s))
            print(f"  w_cnx={wc:.2f} | Macro-F1={f1*100:5.1f}  Acc={acc*100:5.1f} | {detail}")
        print()


if __name__ == "__main__":
    main()