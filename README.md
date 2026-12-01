# EnNeuro: A Lightweight CNN Framework

## 项目介绍

EnNeuro是一个轻量级的卷积神经网络(CNN)框架，专为深度学习研究和教育目的设计。它提供了简洁易用的API，支持构建、训练和评估各种神经网络模型，包括全连接网络和卷积神经网络。

## 主要特性

- **简洁易用的API**：类似于PyTorch的设计风格，易于学习和使用
- **支持多种神经网络层**：线性层、卷积层、池化层、 dropout层等
- **丰富的激活函数**：ReLU、Sigmoid、Softmax等
- **多种损失函数**：均方误差、交叉熵、sigmoid交叉熵等
- **多种优化器**：SGD、MomentumSGD、Adam等
- **支持L1和L2正则化**：防止过拟合
- **模型保存和加载**：支持模型参数的序列化和反序列化
- **数据加载和处理**：内置Dataset和DataLoader类
- **训练可视化**：支持训练过程的可视化
- **单机多进程训练**支持同步 PS 和 Ring Allreduce。业务模块可从 `eneuro.train` 调用 `launch_distributed`。[并发训练用法与性能测试](code/eneuro/distributed/README.md)
- **训练性能采集**支持 CPU、内存、GPU、阶段计时与 Nsight 标记。Trainer、AutoML 和分布式入口共享配置，MCP 客户端可读取运行报告。[训练性能采集指南](doc/training_profiling.md)、[代码 API README](code/eneuro/profiling/README.md)、[使用示例](doc/profiling_examples.md)

## 安装

### 环境要求

- Python 3.7+
- NumPy
- OpenCV (可选，用于可视化)

### 安装步骤

1. 克隆项目到本地：

```bash
git clone https://github.com/yourusername/enneuro.git
cd enneuro
```

2. 安装依赖：

```bash
pip install -r requirements.txt
```

## 运行测试

在运行测试文件之前，需要确保Python能够找到eneuro模块。由于测试文件位于`code/tests`目录下，而eneuro模块位于`code/eneuro`目录下，因此需要在测试文件中添加以下代码来确保正确导入：

```python
import sys
from pathlib import Path

# 添加code目录到Python搜索路径，这样就能找到eneuro模块
sys.path.append(str(Path(__file__).resolve().parent.parent))
```

然后就可以运行测试文件了，例如：

```bash
# 在code目录下运行
python tests/test.py
```

## 快速开始

### 基本使用示例

```python
import numpy as np
from eneuro.nn import Module, Linear, Sequential
from eneuro.nn.optim import SGD
from eneuro.nn.loss import meanSquaredError
from eneuro.base import Tensor

# 创建一个简单的线性模型
model = Sequential(
    Linear(10),
    Linear(1)
)

# 创建优化器
optimizer = SGD(model.get_params_list(), lr=0.01)

# 准备训练数据
x = Tensor(np.random.randn(100, 10))
y = Tensor(np.random.randn(100, 1))

# 训练模型
for epoch in range(100):
    # 前向传播
    y_pred = model(x)
    # 计算损失
    loss = meanSquaredError(y_pred, y)
    # 反向传播
    loss.backward()
    # 更新参数
    optimizer.step()
    # 清空梯度
    optimizer.zero_grad()
    
    if epoch % 10 == 0:
        print(f'Epoch {epoch}, Loss: {loss.data}')
```

### 卷积神经网络示例

```python
from eneuro.nn import Sequential, Conv2d, Linear
from eneuro.base import relu, pooling, softmax

# 创建一个简单的CNN模型
model = Sequential(
    Conv2d(32, 3, pad=1),  # 卷积层
    relu,                   # 激活函数
    pooling(2, 2),          # 池化层
    Conv2d(64, 3, pad=1),
    relu,
    pooling(2, 2),
    Linear(128),
    relu,
    Linear(10),
    softmax                 # Softmax输出
)
```

### 保存模型与迁移训练

| 文件或来源 | Serializer 支持的操作 |
| --- | --- |
| EnNeuro `.npz` | 在一个文件里保存结构、参数、BatchNorm 统计量和冻结标记。二进制数组直接读写，本地重建只需 EnNeuro。 |
| PyTorch `.pt`、`.pth`、`.bin` | 读写 PyTorch 布局的 `state_dict`，可识别 `state_dict` 和 `model_state_dict` 包装。读取需要支持 `weights_only=True` 的 PyTorch。 |
| `.safetensors` | 安装可选依赖 `safetensors` 后可读写权重。导出使用 PyTorch 参数名和轴顺序。 |
| Keras | `from_keras` 导入已构建的二维输入 Sequential Dense 网络。已有 EnNeuro 网络也可通过 `layout="keras"` 加载具名数组或 safetensors，包括 Dense、卷积及 BatchNorm 权重。 |
| 旧版 EnNeuro `.json` | 保留 Web JSON 和旧接口。带受支持结构描述的文件可直接重建，旧版独立的 `*.config.json` 也可使用。 |

下面以本地保存的 torchvision ResNet18 权重为例，加载骨干、更换分类头并创建微调优化器。模型定义应与预训练权重匹配。

```python
import torch
from torchvision.models import resnet18
from eneuro.nn import Linear
from eneuro.nn.optim import SGD
from eneuro.utils import Serializer

source = resnet18(weights=None)
source.load_state_dict(torch.load("resnet18.pth", map_location="cpu", weights_only=True))
model = Serializer.from_pytorch(source)

for param in model.params():
    param.requires_grad = False
model.fc = Linear(out_size=5, in_size=model.fc.in_size)
optimizer = SGD(model.get_params_list(), lr=0.01)

Serializer.save(model, "finetune.npz")
restored = Serializer.load_model("finetune.npz")  # 也可传 device="cuda"
```

已有目标模型时，可直接调用 `report = Serializer.load_weights(target, "pretrained.safetensors", strict=False)`。此模式按名称、层类型和形状加载，保留目标设备、数据类型及冻结设置。通过 `report.loaded_keys`、`missing_keys`、`unexpected_keys`、`mismatched_keys` 和 `ignored_keys` 核对迁移结果。默认的严格模式在修改参数前校验全部权重。名称不同可传入源名到目标路径的映射，例如 `key_map={"classifier.weight": "head/W", "classifier.bias": "head/b"}`。

PyTorch 结构转换支持常见的 Sequential 层与可由 FX 静态追踪的单输入 CNN，包括卷积、全连接、池化、BatchNorm、展平和残差加法。未实现的算子会报告错误。预测对比时使用 PyTorch 的 `eval()` 和 EnNeuro 的 `Config.test_mode()`。Keras Dense 导入支持 linear、relu、sigmoid 和 softmax 激活。

自定义 EnNeuro 模型可通过 `Serializer.load_model("custom.npz", model_factory=MyModel)` 提供本地构造函数。加载外部纯权重文件时可传入 `model_config` 或 `model_factory` 指定结构。继续原训练且需要恢复优化器和 epoch 时，使用已有的 `save_checkpoint` / `load_checkpoint` 接口和对应断点格式。

在仓库根目录运行 `python code/tests/bench_serializer.py` 可测量本机 JSON 与 NPZ 的读写耗时和文件大小。

## 核心模块

### nn 模块

- **Layer**：所有网络层的基类
- **Module**：可序列化的网络模块
- **Sequential**：顺序容器，按顺序执行网络层
- **Linear**：线性全连接层
- **Conv2d**：二维卷积层
- **Dropout**： dropout层，用于防止过拟合
- **MLP**：多层感知机
- **CNNWithPooling**：带有池化层的卷积神经网络

### loss 模块

- **MSELoss**：均方误差损失
- **SoftmaxWithLoss**：softmax+交叉熵损失
- **SigmoidWithLoss**：sigmoid+交叉熵损失
- **CrossEntropyLoss**：交叉熵损失

### optim 模块

- **Optimizer**：优化器基类
- **SGD**：随机梯度下降优化器
- **MomentumSGD**：带动量的随机梯度下降优化器
- **Adam**：Adam优化器

### data 模块

- **Dataset**：数据集基类
- **DataLoader**：数据加载器，支持批量加载和多线程

### train 模块

- **Trainer**：训练器，用于模型训练
- **Meters**：用于跟踪训练指标

### utils 模块

- **StateDict**：状态字典，用于模型参数的序列化和反序列化
- **visualization**：可视化工具，包含训练过程可视化和 Grad-CAM 可视化

### explainability 模块

- **GradCAM**：Grad-CAM 可解释性分析工具
- **GuidedBackpropagation**：引导反向传播
- **GuidedGradCAM**：Grad-CAM 与引导反向传播的融合

## API文档

### AutoML 调参 Agent

支持随机搜索、局部搜索、进化搜索和贝叶斯优化。见 [Agent 接口](doc/automl_agent_api.md) 和 [数据准备与启动指南](doc/automl_agent_guide.md)。

### 模型定义

```python
class Module(Layer, StateDict):
    """模型基类，继承自Layer和StateDict"""
    def forward(self, inputs):
        """前向传播"""
        raise NotImplementedError
    
    def to_dict(self):
        """将模型参数转换为字典"""
        pass
    
    def from_dict(self, d):
        """从字典加载模型参数"""
        pass
```

### 优化器使用

```python
optimizer = SGD(model.get_params_list(), lr=0.01, l2_lambda=0.001)

# 训练步骤
optimizer.zero_grad()  # 清空梯度
loss.backward()        # 反向传播
optimizer.step()       # 更新参数
```

### 损失函数使用

```python
loss = meanSquaredError(y_pred, y_true)
loss = softmaxCrossEntropy(y_pred, y_true)
```

## 示例

### Grad-CAM 可解释性分析

EnNeuro 提供了完整的 Grad-CAM 可解释性分析工具，支持 Grad-CAM、Guided Backpropagation 和 Guided Grad-CAM 可视化。

```python
from eneuro.explainability import GradCAM, GuidedBackpropagation, GuidedGradCAM
from eneuro.utils.visualization import GradCAMVisualizer

# 创建模型
model = SimpleCNN()

# 创建 GradCAMVisualizer
visualizer = GradCAMVisualizer(model)

# 可视化单个图像
result = visualizer.visualize(input_tensor, class_idx=0, save_path='gradcam.png')

# 生成热力图叠加效果
overlay = visualizer.generate_overlay(input_tensor, alpha=0.5)

# 对比不同层的 Grad-CAM
visualizer.visualize_layer_comparison(input_tensor, save_path='layers.png')

# 对比同一图像对不同类别的响应
visualizer.visualize_class_comparison(input_tensor, save_path='classes.png')
```

### 训练MNIST分类模型

```python
from eneuro.data import Dataset, DataLoader
from eneuro.nn import Sequential, Conv2d, Linear
from eneuro.nn.optim import Adam
from eneuro.nn.loss import softmaxCrossEntropy
from eneuro.base import relu, pooling, softmax
from eneuro.train import Trainer

# 准备数据
train_dataset = Dataset(...)  # 加载MNIST数据集
train_loader = DataLoader(train_dataset, batch_size=64)

# 创建模型
model = Sequential(
    Conv2d(32, 3, pad=1),
    relu,
    pooling(2, 2),
    Conv2d(64, 3, pad=1),
    relu,
    pooling(2, 2),
    Linear(128),
    relu,
    Linear(10),
    softmax
)

# 创建优化器
optimizer = Adam(model.get_params_list(), lr=0.001)

# 创建训练器
trainer = Trainer(model, optimizer, softmaxCrossEntropy)

# 训练模型
trainer.train(train_loader, epochs=10, validate=True)
```

## 贡献指南

我们欢迎社区贡献！如果您想为EnNeuro做出贡献，请按照以下步骤：

1. Fork 项目仓库
2. 创建您的特性分支 (`git checkout -b feature/amazing-feature`)
3. 提交您的更改 (`git commit -m 'Add some amazing feature'`)
4. 推送到分支 (`git push origin feature/amazing-feature`)
5. 打开一个 Pull Request

## 许可证

本项目采用 MIT 许可证 - 详情请参阅 LICENSE 文件

## 联系方式

- 项目链接：https://github.com/djh686868/Enneuro-Project
- 问题反馈：https://github.com/djh686868/Enneuro-Project/issues

---

EnNeuro框架旨在提供一个轻量级、易于理解的深度学习框架，适合学习和研究深度学习的基本原理。我们希望它能够帮助开发者快速构建和训练神经网络模型，同时也能够作为深度学习教育的工具。
