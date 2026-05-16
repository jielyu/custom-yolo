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

## 开发计划

### 1. 完成基本功能

将官方库的基本功能迁移到本项目，要求具备 数据加载、数据增强、模型组装、模型训练、模型评估等功能。

### 2. 优化模型组装的功能

要求调整模型组装功能，复用官方仓库中的模型参数配置文件，避免在模型参数方面与官方存在不一致。

基本要求：

1. 必须使用 `uv` 提供的 `python` 来运行程序，比如 `uv run python xxx.py`

实施方法： 

1. 下载官方的模型参数配置文件
2. 在本项目中直接通过路径引用官方的模型参数文件
3. 将官方仓库中的基本模块的实现复制到本仓库中，以保证模型可以正常组装
4. 调整模型组装的代码，使用注册机制来组装
5. 调整其他代码以适应模型组装功能的调整

### 3. 优化mAP指标保持与官方实现一致

使用 `configs/official_v12n.yaml` 训练的模型mAP只有 0.1 左右，而官方 yolov12n在1个epoch时mAP能达到 0.4 以上，要求与官方保持一致。

基本要求：

1. 必须使用 `uv` 提供的 `python` 来运行程序，比如 `uv run python xxx.py`

实施方法：

1. 确保模型组装与官方实现一致，目前 head 部分明显不一致
2. 损失函数与官方保持一致
3. 数据增强与官方保持一致
4. 数据归一化保持一致
5. 训练时的评估和单独脚本评估的参数都通过配置文件的参数进行设置，避免不一致

### 4. 增加导出功能

增加导出脚本，将训练好的模型导出为onnx格式的文件，并且设置batch_size为动态的

## 🔗 关键参考链接

- **Ultralytics YOLO 仓库**：[https://github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
- **Ultralytics 官方文档**：[https://docs.ultralytics.com](https://docs.ultralytics.com)
- **uv 包管理器**：[https://github.com/astral-sh/uv](https://github.com/astral-sh/uv)
- **albumentations 增强库**：[https://albumentations.ai](https://albumentations.ai)
- **PyTorch 文档**：[https://pytorch.org/docs/stable/](https://pytorch.org/docs/stable/)