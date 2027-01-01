"""
一键下载并打包 4 模型 HSEmotion 集成权重（零训练、约 30 秒完成！）
包含：
  - enet_b0_8_best_vgaf.pt  (4.0M，单模型已测网站 62.7)
  - enet_b0_8_va_mtl.pt     (4.0M，Valence-Arousal 多任务)
  - enet_b0_8_best_afew.pt  (4.0M，AFEW 自然视频表情)
  - enet_b2_8.pt            (7.7M，更大容量 EfficientNet-B2)

会自动逐个测试每个单模型和集成模型在 70 张 devset 上的 Macro-F1 / Accuracy，
并生成 checkpoints/hse_ensemble.pth。

用法（在 si100b-bench-kit 目录下运行）：
    python build_hse_ensemble.py
    python bench.py check --input-size 224 --channels 3
    python bench.py pack --input-size 224 --channels 3 --weights checkpoints/hse_ensemble.pth
"""

import csv
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from model import HSEmotionEnsemble

BASE_URL = "https://github.com/av-savchenko/face-emotion-recognition/raw/main/models/affectnet_emotions/"
MODELS = [
    ("m_vgaf", "enet_b0_8_best_vgaf.pt"),
    ("m_mtl", "enet_b0_8_va_mtl.pt"),
    ("m_afew", "enet_b0_8_best_afew.pt"),
    ("m_b2", "enet_b2_8.pt"),
]

# HSEmotion 8 类顺序: 0:Anger, 1:Contempt, 2:Disgust, 3:Fear, 4:Happiness, 5:Neutral, 6:Sadness, 7:Surprise
KEEP_IDX = [0, 2, 3, 4, 5, 6, 7]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def load_into_submodel(submodel: nn.Module, ckpt_path: Path, filename: str) -> None:
    if not ckpt_path.exists():
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {filename} ...", flush=True)
        urllib.request.urlretrieve(BASE_URL + filename, str(ckpt_path))
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    src_sd = raw.state_dict() if hasattr(raw, "state_dict") else raw

    dst_sd = submodel.state_dict()
    copied = 0
    for k, v in src_sd.items():
        if k in dst_sd and dst_sd[k].shape == v.shape:
            dst_sd[k] = v
            copied += 1

    # 自动查找分类头（8 类，或 va_mtl 的 8+2=10 类）
    head_w_key = next(
        (k for k, v in src_sd.items() if k.endswith(".weight") and getattr(v, "ndim", 0) == 2 and v.shape[0] in (8, 10)),
        None,
    )
    if head_w_key is None:
        raise RuntimeError(f"Cannot find 8/10-class head in {filename}; tail keys={list(src_sd.keys())[-8:]}")
    head_b_key = head_w_key[: -len("weight")] + "bias"

    idx = torch.tensor(KEEP_IDX, dtype=torch.long)
    dst_sd["classifier.weight"] = src_sd[head_w_key][idx].clone()
    dst_sd["classifier.bias"] = src_sd[head_b_key][idx].clone()
    submodel.load_state_dict(dst_sd, strict=True)
    print(f"  Loaded {filename}: {copied} backbone tensors + head ({head_w_key} shape={tuple(src_sd[head_w_key].shape)})", flush=True)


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


def load_devset_tensor(size: int = 224):
    labels_csv = Path("bench/devset/labels.csv")
    images_dir = Path("bench/devset/images")
    if not labels_csv.exists():
        return None, None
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
    if not xs:
        return None, None
    return torch.from_numpy(np.stack(xs, axis=0)), np.array(ys)


@torch.inference_mode()
def eval_on_dev(model: nn.Module, x: torch.Tensor, y: np.ndarray, device: torch.device, name: str):
    logits = model(x.to(device))
    preds = logits.argmax(dim=1).cpu().numpy()
    f1, acc, f1s = macro_f1_and_acc(preds, y)
    detail = " | ".join(f"{i}:{v:.2f}" for i, v in enumerate(f1s))
    print(f"  [{name:14s}] devset Macro-F1={f1*100:5.1f}  Acc={acc*100:5.1f}  | {detail}", flush=True)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path("checkpoints")
    ensemble = HSEmotionEnsemble()

    print("Building 4-model HSEmotion ensemble...", flush=True)
    for attr, filename in MODELS:
        load_into_submodel(getattr(ensemble, attr), ckpt_dir / filename, filename)

    n_params = sum(p.numel() for p in ensemble.parameters())
    print(f"\nTotal ensemble params: {n_params:,} / 50,000,000", flush=True)

    ensemble = ensemble.to(device).eval()
    x_dev, y_dev = load_devset_tensor(224)
    if x_dev is not None:
        print("\nComparing individual models vs 4-model ensemble on devset (70):", flush=True)
        for attr, filename in MODELS:
            eval_on_dev(getattr(ensemble, attr), x_dev, y_dev, device, filename.replace(".pt", ""))
        eval_on_dev(ensemble, x_dev, y_dev, device, "ENSEMBLE-4")

    out_path = ckpt_dir / "hse_ensemble.pth"
    torch.save(ensemble.state_dict(), out_path)
    print(f"\nSaved ensemble checkpoint: {out_path}", flush=True)


if __name__ == "__main__":
    main()