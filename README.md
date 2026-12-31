# Siamese Feature · 工业设备状态识别

用一张裁剪好的设备图片，识别仪表数字、指示灯亮暗、分合字符或刀闸状态，并查看最相似的 5 张参考图。桌面端使用 PySide6，在本机完成推理，支持批量检测、CSV 导出和误判复查。

**[软件界面](#软件界面) · [训练结果](#训练结果) · [快速开始](#快速开始) · [训练与评估](#训练与评估) · [代码导航](#代码导航)**

## 软件界面

![桌面端识别七段数码管上的数字 8，并显示相似度最高的五张参考图](docs/images/recognition.png)

选择右上角的识别模式，然后拖入图片。界面会显示判断依据和最相似的参考图。**余弦相似度不是预测正确的概率**，尤其在刀闸模式下，最近的一张图片和模型给出的类别可能不同。

| 模式 | 参考图库 | 如何判断 |
| --- | ---: | --- |
| 仪表与字符 | 18 类，每类 111 张 | 取余弦相似度最高的一张参考图的标签 |
| 刀闸状态 | 合闸 100 张，分闸 124 张 | 分别计算两组参考图的平均特征，选择平方欧氏距离较小的一组 |

| 批量检测 | 特征空间 |
| --- | --- |
| [![批量检测及 CSV 导出界面](docs/images/batch.png)](docs/images/batch.png) | [![参考图库的二维 PCA 投影](docs/images/features.png)](docs/images/features.png) |
| 选择多张图片或一个文件夹，双击记录复查，导出 CSV。文件夹只读取当前层。 | 将 128 维特征用 PCA 投影到二维，按类别高亮参考图。推理仍使用完整的 128 维特征。 |

**误判分析**按错误方向筛选刀闸样本，保留历史标注与原预测，可用当前模型重新判断。**模型管理**支持加载最佳权重、最后一轮权重，或选择本项目兼容的本地权重。

> 单图和批量界面使用程序绘制的数字及 50 张合成参考图演示。特征空间展示本地参考图库的投影。下方评估来自实际训练和测试日志，与合成演示分开计算。

## 训练结果

本次实验共使用 **167,776 张图片**。其中 124,384 张用于训练，31,116 张用于验证，另留出 12,276 张刀闸图片评估未参与训练的类别。训练使用 RTX 3060 Ti，50 轮耗时约 2 小时。

![50 轮验证集最近邻准确率及训练、验证三元组损失变化，第 38 轮验证准确率最高](docs/images/training.png)

### 仪表与字符 · 18 类验证

每轮使用固定的 1,998 张无随机增强的训练参考图，对同一验证集做 1-NN 检索。按验证准确率选择最佳模型。

| 轮次 | 训练损失 | 验证损失 | 验证准确率 |
| --- | ---: | ---: | ---: |
| 1 | 0.6369 | 0.1898 | 98.52% |
| **38 · 最佳** | **0.0044** | **0.0259** | **99.72%** |
| 50 | 0.0027 | 0.0276 | 99.69% |

第 38 轮模型正确识别了 31,029 张验证图，误判 87 张。其中数字 8 误判 22 张。第 50 轮训练损失更低，但验证准确率没有继续提高，因此桌面端默认加载第 38 轮权重。

### 刀闸 · 留出类别测试

训练期间不使用刀闸样本。固定第 38 轮模型后，用 **224 张带标注的刀闸参考图**建立两个类别中心，剩余 **12,052 张**用于测试。整个过程没有更新模型参数。

| 实际状态 | 预测合闸 | 预测分闸 | 召回率 |
| --- | ---: | ---: | ---: |
| 合闸 | 8,152 | 149 | 98.21% |
| 分闸 | 290 | 3,461 | 92.27% |

共判对 11,613 张，**准确率为 96.36%**。分闸误判为合闸的比例为 7.73%，高于反方向的 1.79%。复查时可优先查看这 290 张分闸误判图。

**适用范围**　普通目录按文件名对原图及可识别的增强副本分组。该规则不能排除所有近似场景，以上结果不代表跨设备、跨现场表现。软件需要已裁剪的目标图，不自动定位整幅现场图中的目标，也没有未知类别拒识能力。设备状态需要人工核验。

## 快速开始

**仓库不提供训练数据集、模型权重或特征缓存。** 仅运行单元测试不需要这些文件。运行桌面端需要本地数据和兼容权重，也可以按下一节自行训练。

### 1. 创建 Conda 环境

在项目根目录执行。环境文件对应 Windows、Python 3.13 和 CUDA 12.8 版 PyTorch。

```powershell
conda env create -f environment.yml
conda activate siamese_feature
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m unittest test_training
```

### 2. 准备本地文件

```text
siamese_feature/
├── desktop.py
├── 孪生网络训练样本.zip
└── saved_models/
    └── full50/
        ├── model.best.pth
        ├── model.pth                                # 可选，最后一轮
        ├── error_log_isolate_close_vs_isolate_open.txt  # 可选，误判复查
        └── report.html                              # 可选，本地训练报告
```

ZIP 内按类别分目录，例如 `孪生网络训练样本/8/example.jpg`。桌面端默认使用下列原始目录名，要求每类有足够的参考图和查询图。

| 图片内容 | 类别目录 |
| --- | --- |
| 数字与符号 | `0` 至 `9`、`-`、`k` |
| I / O 标识 | `10-close`、`10-open` |
| 合 / 分字符 | `char-fenhe-close`、`char-fenhe-open` |
| 亮灯 / 暗灯 | `IndicatorLight-Bright`、`IndicatorLight-Dark` |
| 合闸 / 分闸 | `isolate-close`、`isolate-open` |

### 3. 打开桌面端

```powershell
python desktop.py
```

首次加载时会提取参考特征并写入 `saved_models/desktop_cache/`。切换模型后自动匹配对应缓存。桌面端默认读取根目录指定名称的 ZIP，路径常量见 [feature_engine.py](feature_engine.py)。

## 训练与评估

ResNet18 将 224 × 224 的 RGB 输入编码为经过 L2 归一化的 128 维向量。训练时每批默认抽取 8 类，每类 8 张。对每个有效样本，选择批内最远的同类和最近的异类计算三元组损失。优化器为 AdamW，配合余弦退火和 CUDA 混合精度。

```powershell
# 统计类别并抽样解码
python main.py --dataset-path "孪生网络训练样本.zip" --check-data

# 从头训练，输出路径与桌面端一致
python main.py --dataset-path "孪生网络训练样本.zip" --epochs 50 --batch-size 64 --workers 4 --seed 42 --lr 0.0002 --margin 1.0 --save-model saved_models/full50/model.pth
```

首次训练默认下载 ImageNet 预训练权重。离线随机初始化可加 `--no-pretrained`，仅 CPU 运行可加 `--no-cuda --workers 0`。每轮结束保存最新检查点，验证准确率提高时另存 `model.best.pth`。已有训练结果时请先备份，或使用新的输出目录。

```powershell
# 从中断处继续，epochs 表示总轮数
python main.py --dataset-path "孪生网络训练样本.zip" --resume saved_models/full50/model.pth --epochs 50 --save-model saved_models/full50/model.pth

# 在报告目录运行，使误判清单直接写入桌面端读取的位置
Push-Location saved_models/full50
python ../../main.py --dataset-path "../../孪生网络训练样本.zip" --test-only --save-model model.best.pth
Pop-Location
```

默认按原图组划出约 20% 用于验证，随机种子为 42。若存在同名原图，末尾带下划线和 1 至 3 位数字的副本会与其归为一组。训练入口还支持解压目录和 `Island_编号` 目录，后者依据 `main.py` 中的 `VAL_ISLAND_CONFIG` 划分。独立的 `close/open` 文本类别对在本次数据中不存在，因此评估时跳过。

## 代码导航

| 文件 | 用途 |
| --- | --- |
| [desktop.py](desktop.py) · [feature_engine.py](feature_engine.py) | PySide6 界面、参考图库、相似检索与推理缓存 |
| [main.py](main.py) · [trainer.py](trainer.py) | 命令行入口、训练循环、验证与断点恢复 |
| [datasets.py](datasets.py) | ZIP 和目录索引、同源分组、平衡批次采样 |
| [networks.py](networks.py) · [losses.py](losses.py) | 特征提取网络与在线难例挖掘 |
| [evaluator.py](evaluator.py) | 成对类别评估与误判清单 |
| [test_training.py](test_training.py) · [test_desktop.py](test_desktop.py) | 单元测试与依赖本次完整训练产物的桌面集成测试 |

[去重](hash.py)、[聚类划分](auto_clustering.py)、[刀闸聚类](test_isolate_clustering.py)、[文本聚类](test_text_clustering.py)和[独立检索](find_similar_images.py)脚本使用各自的本地路径配置，运行前需检查目录和权重。去重操作请在数据副本上执行。
