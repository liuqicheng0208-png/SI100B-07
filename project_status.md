# SI100B 表情识别项目说明与进度同步

> 最后整理日期：2027-01-01  
> 本地项目根目录：`D:\2026.9-2027.1\SI100B project`  
> 运行环境：Windows PowerShell / Python 3.14.4 (`venv`) / PyTorch `2.11.0+cu128` / CUDA（7.96 GiB 显存）

---

## 一、目前每个文件与目录的作用

> 标注 `【不上传 GitHub】` 的文件夹或权重体积较大，通过网盘或群文件同步。

### 1. 评测与训练核心目录：`si100b-bench-kit/`（v0.2.2）
所有 `bench.py` 命令和训练脚本都必须在 `si100b-bench-kit\` 目录下运行。

| 文件 / 目录 | 作用 |
| --- | --- |
| `bench.py` | 官方评测、检查与打包工具。常用子命令：`check`（检查模型结构与参数量）、`pack --weights ... --input-size ... --channels ...`（导出可提交的 `model.onnx`）。 |
| `bench/transforms.py` | 数据预处理规范。允许输入尺寸 `(48, 64, 96, 112, 160, 224)`、通道数 `(1, 3)`，`BILINEAR` 缩放并 `/255.0`；`C=3` 使用 ImageNet 归一化 `(0.485, 0.456, 0.406)` / `(0.229, 0.224, 0.225)`，`C=1` 使用 `(0.5077,)` / `(0.2551,)`。 |
| `model/` | **唯一允许修改的目录**。`model/__init__.py` 必须导出 `build_model()`，禁止使用 `pretrained=True`、非 `None` 的 `weights=...` 以及 `os`/`sys`/`pathlib` 等禁用模块。 |
| `train_dual_seresnet.py` | 使用 FER2013 + RAF-DB 双数据集训练 `EmotionSEResNet` 的脚本（如 `--input-size 48`）。 |
| `train_224_generalize.py` | `ConvNeXt-Tiny` `224x224` 泛化训练脚本（12 epochs，耗时约 25.1 分钟，产出 `best_224_all.pth`）。 |
| `train2_lec7.py` / `train_pro.py` | 早期保留的训练脚本，供对照与复现历史实验。 |
| `checkpoints/` `【不上传 GitHub】` | 保存各阶段训练权重：<br>• `best.pth`（~45.1 MB）：`EmotionSEResNet`（11,262,535 参数）<br>• `best_pro.pth`、`best_pro_v2.pth`、`best_dev_f1.pth`（各 ~85.3 MB）：`ResNet34`（21,288,263 参数）<br>• `best_fast_convnext_all.pth`（sha256 `0450c9917f7e629c`）、`best_fast_convnext.pth`、`best_224_all.pth`（sha256 `0d23a13c69880931`）：`ConvNeXt-Tiny`（27,825,511 参数） |
| `model.onnx` `【不上传 GitHub】` | 最终提交至 SI100B Studio 的单文件模型（需与训练时的 `--input-size` 和 `--channels` 严格匹配，每位组员需单独上传）。 |

### 2. 数据集目录 `【不上传 GitHub】`
固定 7 类顺序：`0 angry, 1 disgust, 2 fear, 3 happy, 4 neutral, 5 sad, 6 surprise`。

| 目录 | 说明 |
| --- | --- |
| `datasets\fer2013\extracted\` | FER2013 数据集：`train/` 28,709 张，`test/` 7,178 张（项目根目录另有 `fer2013\`）。 |
| `DATASET\` | RAF-DB 数据集：`train/` 12,271 张，`test/` 3,068 张。**注意：已于 2026-12-30 修正 `6/7` 文件夹标签错误**，修正后正确数量为：<br>• `train`: `angry=705, disgust=717, fear=281, happy=4772, neutral=2524, sad=1982, surprise=1290`<br>• `test`: `angry=162, disgust=160, fear=74, happy=1185, neutral=680, sad=478, surprise=329` |

### 3. 本地预下载大模型：`models\vit-face-expression\` `【不上传 GitHub】`
| 文件 | 作用 |
| --- | --- |
| `config.json`、`preprocessor_config.json`、`model.safetensors`（~343 MB） | 从 Hugging Face `trpakov/vit-face-expression` 下载的预训练 ViT（约 85.8M 参数）。因超过 50M 参数上限无法直接提交，目前用作**教师模型知识蒸馏**或对比基线。 |

### 4. Lecture 5 实验脚本：`Lec5/`
以下脚本必须在 `Lec5\` 目录下运行：

| 文件 / 目录 | 作用 |
| --- | --- |
| `eval_model.py` / `eval_model_blank.py` | Lecture 5 模型评测脚本。 |
| `eval_vit.py` / `prepare_vlm_subset.py` | ViT 评测与 VLM 测试子集准备脚本（注意：内部使用 3 类列表 `happy, neutral, sad`）。 |
| `compare_results.py` / `run_vlm.py` | 结果对比与 VLM 运行脚本（使用 7 类列表）。 |
| `images/` `【不上传 GitHub】` | Lecture 5 测试图像目录，子目录名为 `validation/`（不是 `test/`）。 |
| `face_expression.pth` `【不上传 GitHub】` | Lecture 5 本地权重文件。 |
| `my_net\utility.py` | 数据加载辅助模块（`loadTest()` 拼接 `"validation"`，且归一化为 `(0.5, 0.5, 0.5)`，不要直接复制到 `si100b-bench-kit`）。 |

---

## 二、到目前为止进行了哪些操作与实验结果

1. **环境与基准搭建**：按官方 `README.md` 配置好 Python 虚拟环境、CUDA PyTorch、`si100b-bench-kit`（v0.2.2）及本地 `vit-face-expression` 权重（2026-12-23）。
2. **数据清洗与纠错**：引入 FER2013 + RAF-DB 双数据集，并于 2026-12-30 排查并修正了 RAF-DB 中 `6/7` 类别文件夹映射错误。
3. **模型迭代与评测记录**（参数上限为 50,000,000）：

| 模型 / 方案 | 参数量 | 输入尺寸 | RAF-DB test (F1 / Acc) | FER2013 test (F1 / Acc) | 本地 devset (F1 / Acc) | SI100B Studio |
| --- | --- | --- | --- | --- | --- | --- |
| 默认 `SimpleCNN`（20 epochs, FER2013） | — | `112x112`, C=3 | — | best val_acc `0.3936` | `36.0` / `41.4` | — |
| `EmotionSEResNet` 双数据集（`train_dual_seresnet.py`） | 11.26M | `48x48` | — | — | `51.1` / `55.7` | `49` |
| `ConvNeXt-Tiny` + ViT 蒸馏 | 27.83M | `112x112`, C=3 | `70.6` / `80.8` | `69.2` / `71.0` | `59.0` / `62.9` | **`56.7`（当前最高）** |
| `ConvNeXt-Tiny` 纯两阶段（`best_fast_convnext_all.pth`） | 27.83M | `112x112`, C=3 | `81.3` / `87.9` | `70.2` / `71.0` | `55.1` / `57.1` | `53.8` / `54.2` |
| `ConvNeXt-Tiny` 泛化训练（`best_224_all.pth`, 12 epochs） | 27.83M | `224x224`, C=3 | `79.6` / `87.1` | `72.2` / `72.5` | `51.1` / `55.7` | **待测试** |
| `vit-face-expression`（超上限，仅对比/蒸馏） | 85.8M | `224x224` | `48.4` / `63.9` | — | Acc `0.571` (40/70) | 不可提交 |

> 注：`best_224_all.pth` 在双数据集混合验证上 `ALL F1 = 0.7366`；本地 70 张 devset 逐类表现方面，`best_fast_convnext_all.pth` 为 `0:0.50 | 1:0.31 | 2:0.43 | 3:0.86 | 4:0.43 | 5:0.64 | 6:0.70`，`best_224_all.pth` 为 `0:0.38 | 1:0.00 | 2:0.43 | 3:0.83 | 4:0.70 | 5:0.57 | 6:0.67`。

4. **线上测试集诊断（2026-12-30）**：
   - SI100B Studio 测试集为严格类别平衡的 `224x224` RGB 多样化人像（每类 143 张，共 1,001 张）。
   - 主要误差集中在 **`fear → surprise` 混淆（41–43%）** 以及 **`sad` 召回率偏低（35.7–37.1%）**。
   - 仅依赖 RAF-DB + FER2013 训练时，在该跨域分布上的性能约在 **`57%` 左右进入平台期**。

---

## 三、遇到过哪些问题（及已确认的坑）

| 问题 | 原因与现象 | 解决 / 规避方式 |
| --- | --- | --- |
| **RAF-DB 标签错位** | 之前把 `1–7` 按字母序重命名，导致 `6/7` 文件夹标签对应错误。 | 已于 2026-12-30 修正；组员同步数据集后请先核对上面列出的各类图片数量。 |
| **导出尺寸不匹配导致静默掉分** | `SimpleCNN` 含 `AdaptiveAvgPool2d(1)`，把 `112x112` 训练的权重按 `--input-size 48` 打包能通过检查，但 devset Macro-F1 从 `36.0` 跌到 `19.8`。 | 每次修改 `model/__init__.py` 后先运行 `bench.py check` 核对参数量；打包命令必须与训练时尺寸和通道数一致。 |
| **`bench.py pack` 参数报错** | 官方打包命令要求使用 `--weights`，不是 `--ckpt`。 | 统一使用 `bench.py pack --weights ...`。 |
| **GPU 显存 OOM（`EmotionSEResNet`）** | `stride=1` 的 stem 没有初始下采样，`112x112` + `batch_size=64` 在 7.96 GiB 显存上直接 OOM 且训练极慢。 | 改用 `batch_size=16` + AMP，或降为 `--input-size 48`。 |
| **CPU 内存 OOM** | 用 `np.stack` 一次性缓存 28,886 张 `224x224` FER2013 图像（约 4.3 GB）会触发 `DefaultCPUAllocator: not enough memory`。 | 原地预分配 `112x112` `uint8` 数组（约 1.9 GB），每个 batch 送入 GPU 后再上采样到 `224x224`。 |
| **Hugging Face 下载失败** | 默认镜像与 xet 下载模式导致 `vit-face-expression` 下载异常。 | 取消 `HF_ENDPOINT` 并设置 `$env:HF_HUB_DISABLE_XET="1"` 后下载成功。 |
| **Lec5 目录与类别数不一致** | `loadTest()` 读的是 `validation/` 而非 `test/`；`prepare_vlm_subset.py` 与 `eval_vit.py` 用 3 类列表，而 `compare_results.py` / `run_vlm.py` / `emotionNet` 用 7 类。 | 运行 Lec5 脚本时留意所在目录与类别定义差异。 |
| **`emotionNet`（Route C）归一化差异** | `my_net\utility.py` 使用 `(0.5, 0.5, 0.5)` 归一化，与 `si100b-bench-kit` 不一致。 | 使用该路线需 `--input-size 48`、`printtoggle=False`，切勿直接复制 `utility.py`。 |
| **跨域泛化瓶颈** | RAF-DB + FER2013 与 Studio 测试集存在分布差异，`fear/surprise` 易混、`sad` 召回率低。 | 后续方案重点需针对泛化与难分样本优化，同时珍惜剩余提交次数。 |

---

## 四、现在正在进行的方案与下一步

- **当前最新产出的模型**：`ConvNeXt-Tiny` `224x224`（`train_224_generalize.py` 训练得到的 `best_224_all.pth`），在 FER2013 测试集达到目前最高（F1 `72.2` / Acc `72.5`），**但尚未上传 SI100B Studio 测试**（截至 2026-12-30 剩余 **7 次** Studio 提交机会）。
- **当前最高线上基线**：`ConvNeXt-Tiny`（`112x112`）+ ViT 知识蒸馏，SI100B Studio 得分 **`56.7`**。
- **下一步推进方向**：
  1. 先打包并验证 `best_224_all.pth`（确认 `--input-size 224 --channels 3` 和参数量）在本地/线上的表现，判断提升分辨率是否缓解跨域掉分。
  2. 对比 `ConvNeXt-Tiny` 纯两阶段训练 vs. ViT 知识蒸馏的差异，保留更稳定的蒸馏路线继续优化。
  3. 重点针对 **`fear ↔ surprise` 混淆** 和 **`sad` 召回率低** 设计改进方案，并通过 GitHub 同步代码与实验记录（权重与数据集走网盘同步），每位组员最终各自上传自己的 `model.onnx`。
