# Ultralytics 核心功能分离与自定义扩展方案

> **基于项目**：[ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) (v8.x+)
> **项目许可**：AGPL-3.0（开源）或企业许可（商用）
> **官方文档**：[docs.ultralytics.com](https://docs.ultralytics.com)

## 📋 方案概述

本方案将 Ultralytics YOLO 框架中的**数据增强**、**模型组装**和**训练**三个核心功能进行解耦分离，通过模块化设计实现以下目标：
- 独立开发和测试每个模块
- 灵活组合不同组件
- 支持多通道、双图拼接等高级输入需求
- 便于扩展自定义模型结构和评估指标

## 🛠️ 开发环境管理

### 使用 uv 管理环境

[uv](https://github.com/astral-sh/uv) 是新一代 Python 包管理器，提供极速的依赖安装和虚拟环境管理。

项目的目录已经创建，也就是当前的工作目录，因此不需要再创建和进入。

**初始化项目**：
```bash
# 安装 uv（如未安装）
# macOS/Linux: curl -LsSf https://astral.sh/uv/install.sh | sh
# Windows: powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# 创建项目
uv init custom-yolo
cd custom-yolo

# 创建并激活虚拟环境（Python >= 3.8）
uv venv --python 3.10
source .venv/bin/activate  # Windows: .venv\Scripts\activate
```

**管理依赖**：
```bash
# 安装运行时依赖
uv pip install torch torchvision
uv pip install numpy opencv-python pyyaml
uv pip install albumentations tqdm

# 安装开发依赖
uv pip install pytest pytest-cov black ruff

# 锁定依赖版本
uv pip freeze > requirements.txt
```

**跨平台环境复现**：
```bash
# 其他开发者同步环境
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

## 📁 项目结构设计

```
custom-yolo/
├── configs/                    # 配置文件目录
│   ├── default.yaml            # 标准3通道配置
│   ├── multichannel.yaml       # 多通道配置（1/6/N通道）
│   └── dual_image.yaml         # 双图拼接配置
├── core/                       # 核心功能模块
│   ├── data/                   # 数据模块（数据增强）
│   │   ├── augmentations.py    # 增强基类与具体实现
│   │   ├── dataset.py          # 数据集类
│   │   └── dataloader.py       # 数据加载器工厂
│   ├── model/                  # 模型模块（模型组装）
│   │   ├── builder.py          # 模型组装器
│   │   ├── registry.py         # 组件注册中心
│   │   ├── backbones/          # 主干网络集合
│   │   ├── necks/              # 颈部网络集合
│   │   ├── heads/              # 检测头集合
│   │   └── modules/            # 基础组件（注意力、卷积等）
│   ├── engine/                 # 训练模块（训练循环）
│   │   ├── trainer.py          # 通用训练器
│   │   └── callbacks.py        # 回调系统（评估、保存、早停）
│   └── evaluation/             # 评估模块
│       └── evaluator.py        # 独立评估器
├── scripts/                    # 入口脚本
│   ├── train.py                # 训练入口
│   └── evaluate.py             # 独立评估入口
├── tests/                      # 单元测试
├── pyproject.toml              # 项目元数据与工具配置
└── requirements.txt            # 锁定依赖
```

## 🧩 核心模块设计与依赖

### 模块一：数据增强

**职责**：加载数据、应用增强操作，输出标准化的数据流。

**依赖关系**：
- `albumentations`：提供丰富的增强操作库
- `opencv-python`：图像读取与基础处理
- `numpy`：数组操作

**关键设计点**：
1.  定义 `BaseAugmentation` 抽象基类，所有自定义增强必须实现 `__call__` 方法
2.  实现 `AugmentationPipeline`，按顺序执行增强操作链
3.  支持从配置文件读取增强序列，动态构建流水线

**关键类规划**：
- `ImagePairConcat`：将数据字典中的两张图像（如 RGB + NIR）沿通道维度拼接，输出 (H, W, 6) 张量
- `ChannelReducer`：将多通道图像压缩为指定通道数（如灰度化）
- `MosaicAugmentation`：马赛克增强示例

### 模块二：模型组装

**职责**：根据配置文件动态构建模型，支持自定义组件替换。

**依赖关系**：
- `torch`：深度学习框架
- `pyyaml`：配置文件解析

**关键设计点**：
1.  实现 `ModelRegistry` 注册中心，管理主干网络、颈部、检测头的注册与获取
2.  实现 `ModelAssembler`，读取配置并调用注册中心构建模型组件
3.  模型的第一层卷积核根据配置的输入通道数自动适配
4.  提供注册装饰器，方便用户用一行代码注册自定义组件

**扩展点**：
- **主干网络**：替换 `backbone` 配置项，支持 `CSPDarknet`、`ResNet`、`MobileNet` 等
- **颈部网络**：替换 `neck` 配置项，支持 `PANet`、`FPN`、`BiFPN` 等
- **检测头**：替换 `head` 配置项，适配检测、分割、姿态估计等任务
- **基础模块**：注册新模块（如 `CoordAttention`）并插入到现有网络结构中

### 模块三：训练引擎

**职责**：执行训练循环，管理优化器、损失函数和回调。

**依赖关系**：
- `torch`：自动微分与优化器
- `tqdm`：进度条显示

**关键设计点**：
1.  `Trainer` 不关心模型内部结构和数据来源，仅通过标准接口交互
2.  支持 `train_loader` 和 `val_loader` 的独立传入
3.  回调系统在 `on_epoch_end` 等时机触发，支持扩展任意自定义操作
4.  回调可访问训练状态（当前 epoch、损失值、模型引用等）

**内置回调规划**：
- `ModelCheckpoint`：监控验证损失或自定义指标，保存最佳模型
- `EarlyStopping`：验证损失不再下降时提前终止训练
- `EvaluationCallback`：在每个 epoch 结束时调用评估器计算指标

### 模块四：性能评估

**职责**：独立计算多项性能指标，生成评估报告。

**依赖关系**：
- `pycocotools`：COCO 格式的 mAP 计算
- `thop`：模型 FLOPs 统计
- `matplotlib`：可视化混淆矩阵等

**关键设计点**：
1.  `Evaluator` 独立于训练引擎，可随时加载模型和数据进行评估
2.  支持多维度指标：精度（mAP、准确率）、速度（FPS、推理时间）、模型复杂度（参数量、计算量）
3.  支持分类别精度统计，便于分析模型在不同类别上的表现
4.  评估结果以字典形式返回，便于程序化处理；同时支持生成可读文本报告

## 🔄 数据流与模块协作

```mermaid
flowchart TD
    A[配置文件 YAML] --> B[数据模块]
    A --> C[模型模块]
    A --> D[训练模块]
    
    B --> E[增强后数据]
    C --> F[组装后模型]
    
    E --> D
    F --> D
    
    D --> G[回调: 模型保存]
    D --> H[回调: 评估器调用]
    
    H --> I[评估指标]
    I --> J[最佳模型选择]
    I --> K[早停判断]
    
    D --> L[训练完成]
    L --> M[独立评估脚本]
    M --> N[最终评估报告]
```

## 🔌 多通道与双图输入支持策略

### 支持原理
本方案通过**数据模块**和**模型模块**的协同配置，统一支持任意通道数输入，无需修改训练引擎。

### 常见场景配置

| 场景 | 数据增强配置 | 模型配置 | 说明 |
|------|-------------|---------|------|
| 单通道灰度 | `ChannelReducer(target=1)` | `input_channels: 1` | 将原始图转为灰度 |
| 标准三通道 | 默认增强 | `input_channels: 3` | 标准 RGB 输入 |
| 六通道拼接 | `ImagePairConcat` | `input_channels: 6` | 两张三通道图拼接 |
| 自定义 N 通道 | 自定义 `ChannelComposer` | `input_channels: N` | 从多个源合成多通道 |

### 双图拼接的实现路径
1.  **数据集**：`__getitem__` 方法返回包含 `image_rgb` 和 `image_nir` 两个键的字典
2.  **增强流水线**：首先应用 `ImagePairConcat`，将两张图沿通道维拼接为 (H, W, 6)
3.  **模型组装**：设置 `input_channels: 6`，模型第一层自动接受6通道输入
4.  **训练与评估**：完全透明，将6通道数据视为标准输入

## 🧪 自定义扩展开发指南

### 自定义数据增强
1.  在 `core/data/augmentations.py` 中创建继承 `BaseAugmentation` 的类
2.  实现 `__call__` 方法接收和返回数据字典
3.  在配置文件中注册到 `pipeline` 列表

### 自定义模型组件
1.  在对应目录（`backbones/`、`necks/`、`heads/`）创建新文件
2.  创建继承 `nn.Module` 的类，遵循输入输出接口约定
3.  使用注册器注册：`REGISTRY.register_backbone('MyBackbone', MyBackbone)`
4.  在配置文件中指定 `type: 'MyBackbone'`

### 自定义评估指标
1.  在 `Evaluator.evaluate` 方法中调用自定义指标计算函数
2.  将结果添加到返回的 `metrics` 字典
3.  可选：在 `generate_report` 方法中添加对应显示逻辑

## 📝 实施步骤与验证方法

### 步骤一：环境搭建
**操作**：使用 uv 初始化项目，安装所有依赖
**验证**：运行 `python -c "import torch; print(torch.cuda.is_available())"` 确认环境就绪

### 步骤二：数据模块实现
**操作**：实现 `BaseAugmentation`、`AugmentationPipeline` 和至少两个具体增强类
**验证**：运行单元测试，确认双图拼接后输出 (H, W, 6) 形状

### 步骤三：模型模块实现
**操作**：实现 `ModelRegistry` 和 `ModelAssembler`，注册一个自定义主干网络
**验证**：配置 `input_channels=6`，组装模型并传入随机张量，确认前向传播无错误

### 步骤四：训练引擎实现
**操作**：实现 `Trainer` 和基础回调（`ModelCheckpoint`、`EarlyStopping`）
**验证**：使用模拟数据训练2个 epoch，确认模型文件保存且损失下降

### 步骤五：评估模块实现
**操作**：实现 `Evaluator`，支持准确率、推理时间、模型大小等指标
**验证**：加载训练后的模型进行评估，确认报告生成正确

### 步骤六：端到端集成测试
**操作**：编写完整配置文件，串联所有模块完成训练+评估流程
**验证**：使用模拟多通道数据运行完整流程，输出评估报告

## 🔗 关键参考链接

- **Ultralytics YOLO 仓库**：[https://github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
- **Ultralytics 官方文档**：[https://docs.ultralytics.com](https://docs.ultralytics.com)
- **uv 包管理器**：[https://github.com/astral-sh/uv](https://github.com/astral-sh/uv)
- **albumentations 增强库**：[https://albumentations.ai](https://albumentations.ai)
- **PyTorch 文档**：[https://pytorch.org/docs/stable/](https://pytorch.org/docs/stable/)