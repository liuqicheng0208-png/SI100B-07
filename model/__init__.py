# """
# 你唯一允许修改的目录是 model/。

# 必须提供 build_model()，它返回一个未加载权重的 torch.nn.Module。
# 代码框架会把模型和权重导出为单个 model.onnx，评测平台只接收 .onnx 文件。

# 类顺序：
# 0=angry, 1=disgust, 2=fear, 3=happy, 4=neutral, 5=sad, 6=surprise
# """

import torch
import torch.nn as nn

NUM_CLASSES = 7


# # =========================
# # 路线 A：我只想跑通，直接写个简单模型
# # =========================
# class SimpleCNN(nn.Module):
#     def __init__(self, in_channels: int = 3, channels: int = 32, dropout: float = 0.1):
#         super().__init__()
#         # features 负责从图片里提取特征，最后用 AdaptiveAvgPool2d 压成一个向量。
#         self.features = nn.Sequential(
#             nn.Conv2d(in_channels, channels, 3, stride=2, padding=1),
#             nn.BatchNorm2d(channels),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(channels, channels * 2, 3, stride=2, padding=1),
#             nn.BatchNorm2d(channels * 2),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(channels * 2, channels * 4, 3, stride=2, padding=1),
#             nn.BatchNorm2d(channels * 4),
#             nn.ReLU(inplace=True),
#             nn.AdaptiveAvgPool2d(1),
#         )
#         self.classifier = nn.Sequential(
#             # classifier 负责把特征变成 7 个类别的 logits。
#             nn.Dropout(dropout),
#             nn.Linear(channels * 4, NUM_CLASSES),
#         )

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         x = self.features(x)
#         x = torch.flatten(x, 1)
#         return self.classifier(x)


# def build_model() -> nn.Module:
#     # 默认使用 RGB 输入，所以 in_channels=3。
#     # 如果你训练和提交都选择灰度 C=1，这里也要改成 in_channels=1。
#     return SimpleCNN(in_channels=3)


# =========================
# 路线 B：我想用现成强模型
# =========================
# 推荐先用 torchvision 自带的 ResNet18。提交用的模型必须 weights=None，
# 不要让评测服务器联网下载 ImageNet 权重。
#
# from torchvision.models import resnet18
#
# def build_model() -> nn.Module:
#     model = resnet18(weights=None)
#     model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
#     return model
#
# 如果训练时想用 ImageNet 预训练：
# 1. 运行 train_example.py --arch resnet18 --imagenet ...
# 2. 训练完成后仍然保持这里 weights=None。
# 3. 用 bench.py pack 加载你训练好的 checkpoints/best.pth。


# =========================
# 路线 C：我想用更复杂的模型代码！（推荐）
# =========================
# 1. 把模型等 .py 文件复制进 model/ 目录。
# 2. 在这里 import 它。
# 3. 最终只要保证在 build_model() 里创建模型，并确保分类头是 7 类。

"""
si100b-bench-kit Route C 模型定义：HSEmotion 4 模型集成 + 图内水平翻转 TTA + 类别偏置校准
总参数量约 19.7M / 50M 上限，完全兼容已有 checkpoints/hse_ensemble.pth（strict=True）。

校准依据（64.3 网站混淆矩阵，143 张/类）：
  - angry    (0): Precision 47.4% / Recall 70.6% -> 明显过度预测，略降
  - disgust  (1): Precision 68.3% / Recall 57.3% -> 略低估，小幅提升
  - fear     (2): Precision 56.3% / Recall 55.9% -> 已平衡
  - happy    (3): Precision 86.3% / Recall 84.5% -> 已平衡
  - neutral  (4): Precision 65.6% / Recall 58.7% -> 略低估，小幅提升
  - sad      (5): Precision 82.2% / Recall 51.7% -> 严重低估，重点提升
  - surprise (6): Precision 58.9% / Recall 69.2% -> 略高估，小幅降低

类顺序：
0=angry, 1=disgust, 2=fear, 3=happy, 4=neutral, 5=sad, 6=surprise
"""

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_CLASSES = 7
LOGIT_BIAS = (-0.30, 0.15, 0.0, 0.0, 0.15, 0.40, -0.15)


class HSEmotionEnsemble(nn.Module):
    def __init__(self, weights: tuple[float, float, float, float] = (0.30, 0.25, 0.15, 0.30)):
        super().__init__()
        self.m_vgaf = timm.create_model("tf_efficientnet_b0.ns_jft_in1k", pretrained=False, num_classes=NUM_CLASSES)
        self.m_mtl = timm.create_model("tf_efficientnet_b0.ns_jft_in1k", pretrained=False, num_classes=NUM_CLASSES)
        self.m_afew = timm.create_model("tf_efficientnet_b0.ns_jft_in1k", pretrained=False, num_classes=NUM_CLASSES)
        self.m_b2 = timm.create_model("tf_efficientnet_b2.ns_jft_in1k", pretrained=False, num_classes=NUM_CLASSES)
        # 保留原有 buffer 名 w，确保直接兼容已保存的 checkpoints/hse_ensemble.pth (strict=True)
        self.register_buffer("w", torch.tensor(weights, dtype=torch.float32))

    def _tta_probs(self, model: nn.Module, x: torch.Tensor, x_flip: torch.Tensor) -> torch.Tensor:
        return 0.5 * (F.softmax(model(x), dim=1) + F.softmax(model(x_flip), dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_flip = torch.flip(x, dims=[3])
        p0 = self._tta_probs(self.m_vgaf, x, x_flip)
        p1 = self._tta_probs(self.m_mtl, x, x_flip)
        p2 = self._tta_probs(self.m_afew, x, x_flip)
        p3 = self._tta_probs(self.m_b2, x, x_flip)
        probs = self.w[0] * p0 + self.w[1] * p1 + self.w[2] * p2 + self.w[3] * p3
        log_probs = torch.log(probs.clamp_min(1e-7))
        bias = torch.tensor(LOGIT_BIAS, dtype=log_probs.dtype, device=log_probs.device)
        return log_probs + bias


def build_model() -> nn.Module:
    return HSEmotionEnsemble()