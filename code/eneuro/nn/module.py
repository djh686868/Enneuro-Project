import os
import weakref
import numpy as np
try:
    import cupy as cp
    has_cupy = True
except ImportError:
    has_cupy = False
from ..base import functions as F
from .._nvtx import nvtx_range
from ..base import *
from ..base.parameter import Parameter
from ..base.functions import pair, get_array_module
from ..base.functions import depthwise_conv2d, grouped_conv2d
from ..utils.statedict import StateDict

from ..global_config import VISUAL_CONFIG
import cv2

#function为方法，通用工具舍弃保存参数功能，layer为层，保存参数功能，也具备层层嵌套功能
class Layer:
    def __init__(self, device='cpu'):
        self.device = device
        self._params = set()
    #重写setattr方法，当设置的属性是Parameter或Layer时，将属性名加入_params集合，自动识别参数和子层
    def __setattr__(self, name, value):
        if isinstance(value, (Parameter, Layer)):
            self._params.add(name)
        elif name in self.__dict__.get('_params', ()):
            self._params.discard(name)
        super().__setattr__(name, value)

    def __call__(self, *inputs):
        with nvtx_range("nn/forward", type(self)):
            outputs = self.forward(*inputs)
        if not isinstance(outputs, tuple):
            outputs = (outputs,)
        self.inputs = [weakref.ref(x) for x in inputs]
        self.outputs = [weakref.ref(y) for y in outputs]

        if len(outputs) == 0:
            raise
        return outputs if len(outputs) > 1 else outputs[0]
         
    def to(self, device='cpu'):
        if device == self.device:
            return self
        
        for name in self._params:
            obj = self.__dict__[name]
            if isinstance(obj, Layer):
                obj.to(device)
            else:
                param = obj
                if param.data is None:
                    param.device = device
                elif device in ['cuda', 'gpu']:
                    if has_cupy and isinstance(param.data, np.ndarray):
                        with nvtx_range("cuda/copy/H2D"):
                            param._data = cp.asarray(param.data)
                    param.device = 'cuda'
                else:  # cpu
                    if has_cupy and isinstance(param.data, cp.ndarray):
                        with nvtx_range("cuda/copy/D2H"):
                            param._data = cp.asnumpy(param.data)
                    param.device = 'cpu'

        self.device = device
        return self

    def forward(self, inputs):
        raise NotImplementedError()
    
    #参数生成器，递归获取所有参数
    def params(self):
        for name in sorted(self._params):
            obj = self.__dict__[name]

            if isinstance(obj, Layer):
                yield from obj.params()
            else:
                yield obj

    def cleargrads(self):
        for param in self.params():
            param.cleargrad()

    def get_params_list(self) -> list['Parameter']:
        """
        收集并返回当前层及其所有子层中的所有可训练参数。

        Returns:
            list[Parameter]: 一个包含所有 Parameter 对象的列表。
        """
        params_dict = {}
        self._flatten_params(params_dict)
        # 从字典的值中创建一个列表并返回
        return list(params_dict.values())

    def named_parameters(self):
        """Yield full parameter names in the same order across spawned processes."""
        params_dict = {}
        self._flatten_params(params_dict)
        for name in sorted(params_dict):
            yield name, params_dict[name]

    #为保存参数来记录参数字典
    def _flatten_params(self, params_dict, parent_key=""):
        for name in sorted(self._params):
            obj = self.__dict__[name]
            key = parent_key + '/' + name if parent_key else name

            if isinstance(obj, Layer):
                obj._flatten_params(params_dict, key)
            else:
                params_dict[key] = obj

#在function类中已设置常用的函数支持反向传播，后续layer只需要前向传播自动形成计算图，支持反向传播
#layer类中已设置参数管理功能，后续layer只需要定义参数即可自动支持参数管理

class Linear(Layer):
    def __init__(self, out_size, nobias=False, dtype='float32', in_size=None):
        super().__init__()
        self.in_size = in_size
        self.out_size = out_size
        self.dtype = dtype

        self.W = Parameter(None, name='W')
        if self.in_size is not None:
            xp = np
            if has_cupy and self.device in ['cuda', 'gpu']:
                xp = cp
            self._init_W(xp)

        if nobias:
            self.b = None
        else:
            self.b = Parameter(np.zeros(out_size, dtype=dtype), name='b')
    
    def _init_params_on_device(self):
        """初始化时根据设备类型创建参数"""
        xp = np
        if has_cupy and self.device in ['cuda', 'gpu']:
            xp = cp
        
        if self.b is not None:
            self.b.data = xp.array(self.b.data)
        
        if self.W.data is not None:
            self.W.data = xp.array(self.W.data)

    def _init_W(self, xp):
        I, O = self.in_size, self.out_size
        # Keep the scale in the requested dtype. A float64 scale promotes
        # float32 weights to float64 and bypasses the CUDA C fast-route kernels.
        scale = xp.sqrt(xp.asarray(1 / I, dtype=self.dtype))
        W_data = xp.random.randn(I, O).astype(self.dtype) * scale
        self.W.data = W_data

    def forward(self, inputs):
        inputs = inputs.to(self.device)
            
        if self.W.data is None:
            self.in_size = inputs.shape[1]
            self._init_W(get_array_module(inputs.data))

        y = linear(inputs, self.W, self.b)
        return y
    
class Conv2d(Layer):
    def __init__(self, out_channels, kernel_size, stride=1,
                 pad=0, nobias=False, dtype='float32', in_channels=None, visualize=False, 
                 groups=1, depthwise=False, dilation=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.pad = pad
        self.dtype = dtype
        self.visualize = visualize
        self.groups = groups
        self.depthwise = depthwise
        self.dilation = dilation

        # 深度可分离卷积的特殊处理
        if self.depthwise:
            if self.in_channels is None:
                raise ValueError("depthwise convolution requires in_channels to be specified")
            self.groups = self.in_channels
            assert out_channels % in_channels == 0, "out_channels must be divisible by in_channels for depthwise convolution"
            self.channel_multiplier = out_channels // in_channels
        else:
            assert out_channels % groups == 0, "out_channels must be divisible by groups"
            if in_channels is not None:
                assert in_channels % groups == 0, "in_channels must be divisible by groups"

        self.W = Parameter(None, name='W')
        if in_channels is not None:
            xp = np
            if has_cupy and self.device in ['cuda', 'gpu']:
                xp = cp
            self._init_W(xp)

        if nobias:
            self.b = None
        else:
            self.b = Parameter(np.zeros(out_channels, dtype=dtype), name='b')

    def _init_W(self, xp):
        C, OC = self.in_channels, self.out_channels
        KH, KW = pair(self.kernel_size)
        
        if self.depthwise:
            # 深度可分离卷积的权重形状: (OC, 1, KH, KW)
            scale = xp.sqrt(xp.asarray(1 / (C * KH * KW), dtype=self.dtype))
            W_data = xp.random.randn(OC, 1, KH, KW).astype(self.dtype) * scale
        else:
            # 普通卷积或分组卷积的权重形状: (OC, C//groups, KH, KW)
            scale = xp.sqrt(xp.asarray(1 / ((C // self.groups) * KH * KW), dtype=self.dtype))
            W_data = xp.random.randn(OC, C // self.groups, KH, KW).astype(self.dtype) * scale
        
        self.W.data = W_data

    def forward(self, inputs):
        inputs = inputs.to(self.device)

        if self.W.data is None:
            self.in_channels = inputs.shape[1]
            self._init_W(get_array_module(inputs.data))

        if self.depthwise:
            # 深度可分离卷积: 先进行逐通道卷积，再进行1x1卷积
            # 逐通道卷积
            y = depthwise_conv2d(
                inputs, self.W, None,
                stride=self.stride,
                pad=self.pad,
                dilation=self.dilation,
                visualize=self.visualize
            )
            # 1x1卷积
            if self.channel_multiplier > 1:
                xp = np
                if has_cupy and self.device in ['cuda', 'gpu']:
                    xp = cp
                # 创建1x1卷积核
                C = self.in_channels
                OC = self.out_channels
                w_shape = (OC, C, 1, 1)
                scale = xp.sqrt(1 / C)
                w_data = xp.random.randn(*w_shape).astype(self.dtype) * scale
                w = Parameter(w_data, name='W_1x1')
                y = conv2d(y, w, self.b, stride=1, pad=0, visualize=self.visualize)
            else:
                if self.b is not None:
                    y += self.b.reshape(1, -1, 1, 1)
        elif self.groups > 1:
            # 分组卷积
            y = grouped_conv2d(
                inputs, self.W, self.b,
                stride=self.stride,
                pad=self.pad,
                groups=self.groups,
                dilation=self.dilation,
                visualize=self.visualize
            )
        else:
            # 普通卷积
            y = conv2d(
                inputs, self.W, self.b,
                stride=self.stride,
                pad=self.pad,
                dilation=self.dilation,
                visualize=self.visualize
            )
        return y
# 转置卷积层
class Deconv2d(Layer):
    def __init__(self, out_channels, kernel_size, stride=1,
                 pad=0, dilation=1, nobias=False, dtype='float32', in_channels=None, visualize=False):
  
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.pad = pad
        self.dilation = dilation
        self.dtype = dtype
        self.visualize = visualize

        self.W = Parameter(None, name='W')
        if in_channels is not None:
            xp = np
            if has_cupy and self.device in ['cuda', 'gpu']:
                xp = cp
            self._init_W(xp)

        if nobias:
            self.b = None
        else:
            self.b = Parameter(np.zeros(out_channels, dtype=dtype), name='b')

    def _init_W(self, xp):
        C, OC = self.in_channels, self.out_channels
        KH, KW = pair(self.kernel_size)
        scale = xp.sqrt(1 / (C * KH * KW))
        W_data = xp.random.randn(C, OC, KH, KW).astype(self.dtype) * scale
        self.W.data = W_data

    def forward(self, x):
        x = x.to(self.device)

        if self.W.data is None:
            self.in_channels = x.shape[1]
            self._init_W(get_array_module(x.data))

        y = deconv2d(x, self.W, self.b, self.stride, self.pad, dilation=self.dilation, visualize=self.visualize)
        return y

from ..base import Config

class BatchNorm(Layer):
    def __init__(self, num_features, num_dims=4, eps=1e-5, momentum=0.9, dtype='float32'):
        super().__init__()
        self.num_features = num_features
        self.num_dims = num_dims
        self.eps = eps
        self.momentum = momentum
        self.dtype = dtype

        # 为兼容 BatchNorm2d 后端，gamma/beta 统一使用 (C,) 形状
        self.gamma = Parameter(np.ones(num_features, dtype=dtype), name='gamma')
        self.beta = Parameter(np.zeros(num_features, dtype=dtype), name='beta')

        # 运行统计量以 Parameter 形式保存（不参与梯度）
        self.running_mean = Parameter(np.zeros(num_features, dtype=dtype), name='running_mean')
        self.running_mean.requires_grad = False
        self.running_var = Parameter(np.ones(num_features, dtype=dtype), name='running_var')
        self.running_var.requires_grad = False

        # 兼容旧属性名
        self.moving_mean = self.running_mean.data
        self.moving_var = self.running_var.data

    def forward(self, x):
        x = x.to(self.device)

        if self.num_dims == 2:
            n, c = x.shape
            x_4d = x.reshape(n, c, 1, 1)
            y_4d = batch_norm2d((x_4d, self.gamma, self.beta), self.running_mean, self.running_var, self.momentum, self.eps)
            y = y_4d.reshape(n, c)
        else:
            y = batch_norm2d((x, self.gamma, self.beta), self.running_mean, self.running_var, self.momentum, self.eps)

        # 保持旧字段同步
        self.moving_mean = self.running_mean.data
        self.moving_var = self.running_var.data
        return y

class BatchNorm2d(Layer):
    def __init__(self, out_channels, momentum=0.9, eps=1e-5, dtype='float32'):
        super().__init__()
        self.out_channels = out_channels
        self.momentum = momentum
        self.eps = eps

        # 可训练参数 γ 和 β
        self.gamma = Parameter(np.ones(out_channels, dtype=dtype), name='gamma')
        self.beta  = Parameter(np.zeros(out_channels, dtype=dtype), name='beta')
        # 不可训练的运行统计量（仍用 Tensor 存储，但 requires_grad=False）
        self.running_mean = Parameter(np.zeros(out_channels, dtype=dtype), name='running_mean')
        self.running_mean.requires_grad=False
        self.running_var  = Parameter(np.ones(out_channels, dtype=dtype), name='running_var')
        self.running_var.requires_grad=False

    def forward(self, inputs):
        inputs = inputs.to(self.device)

        x = (inputs, self.gamma, self.beta)
        y = batch_norm2d(x, self.running_mean, self.running_var, self.momentum, self.eps)
        return y
    
class FusedConvReLU(Layer):
    def __init__(self, out_channels, kernel_size, stride=1, pad=0, 
                 nobias=False, dtype='float32', in_channels=None, visualize=False, 
                 groups=1, depthwise=False, dilation=1):
        super().__init__()
        self.conv = Conv2d(out_channels, kernel_size, stride, pad, 
                 nobias, dtype, in_channels, visualize, 
                 groups, depthwise, dilation)

    def forward(self, inputs):
        inputs = inputs.to(self.device)
        if self.conv.depthwise:
            # 深度可分离卷积: 先进行逐通道卷积，再进行1x1卷积
            print("Warning: Not supported fusion (depthwise conv). Using not fused function.")
            y = self.conv.forward(inputs)
            y = relu(y)

        elif self.conv.groups > 1:
            # 分组卷积
            print("Warning: Not supported fusion (grouped conv). Using not fused function.")
            y = self.conv.forward(inputs)
            y = relu(y)
            
        else:
            # 普通卷积
            y = fused_conv_relu(inputs, self.conv.W, self.conv.b, self.conv.stride, 
                                self.conv.pad, self.conv.dilation, self.conv.visualize)
        return y

class FusedConvBNReLU(Layer):
    def __init__(self, out_channels, kernel_size, stride=1, pad=0, 
                 nobias=False, dtype='float32', in_channels=None, visualize=False, 
                 groups=1, depthwise=False, dilation=1,
                 momentum=0.9, eps=1e-5):
        super().__init__()
        self.conv = Conv2d(out_channels, kernel_size, stride, pad, 
                 nobias, dtype, in_channels, visualize, 
                 groups, depthwise, dilation)
        self.bn = BatchNorm2d(out_channels, momentum, eps)
        self.visualize = visualize

    def forward(self, inputs):
        inputs = inputs.to(self.device)
        if self.conv.depthwise:
            # 深度可分离卷积: 先进行逐通道卷积，再进行1x1卷积
            print("Warning: Not supported fusion (depthwise conv). Using not fused function.")
            y = self.conv.forward(inputs)
            y = self.bn.forward(y)
            y = relu(y)

        elif self.conv.groups > 1:
            # 分组卷积
            print("Warning: Not supported fusion (grouped conv). Using not fused function.")
            y = self.conv.forward(inputs)
            y = self.bn.forward(y)
            y = relu(y)
            
        else:
            # 普通卷积
            y = fused_conv_bn_relu(
                inputs, self.conv.W, self.conv.b, 
                self.bn.gamma, self.bn.beta,
                self.bn.running_mean, self.bn.running_var,
                stride=self.conv.stride, pad=self.conv.pad, dilation=self.conv.dilation,
                momentum=self.bn.momentum, eps=self.bn.eps,
                visualize=self.visualize
            )
        return y

#由于池化层，relu函数等不需要参数，这些可以直接用function中的函数即可

#用于连接层和加载参数的类class Module(Layer):
class Module(Layer,StateDict):
    def __init__(self):
        Layer.__init__(self)
        # 添加模型特有的属性
        self.metadata = {
            'model_class': self.__class__.__name__,
            'version': '1.0'
        }

    def to_dict(self):
        """序列化：所有参数都是Tensor，直接处理"""
        params_dict = {}
        self._flatten_params(params_dict)  # 输出全是Tensor类型

        serializable_params = {}
        for key, param in params_dict.items():
            # 无需类型判断：param一定是Tensor
            serializable_params[key] = {
                'data': self._to_pure_list(param.data),
                'grad': self._to_pure_list(param.grad.data) if (
                            param.grad is not None and hasattr(param.grad, 'data')) else None,
                'requires_grad': param.requires_grad,
                'name': param.name
            }

        return {
            'metadata': self.metadata,
            'params': serializable_params,
            'training': getattr(self, 'training', True),
            'model_class': self.__class__.__name__
        }

    def from_dict(self, d):
        """反序列化：所有参数都是Tensor，直接恢复"""
        params_data = d.get('params', {})
        current_params = {}
        self._flatten_params(current_params)  # 输出全是Tensor类型

        for key, param_data in params_data.items():
            if key in current_params:
                # 无需类型判断：current_params[key]一定是Tensor
                param = current_params[key]
                # 恢复Tensor核心属性
                # 恢复梯度（仍是Tensor类型）
                xp = get_array_module(param.data) if hasattr(param, 'data') and param.data is not None else np
                param.data = xp.array(self._from_pure_list(param_data['data']))
                if 'grad' in param_data and param_data['grad'] is not None:
                    param.grad = Tensor(xp.array(self._from_pure_list(param_data['grad'])), requires_grad=False)
                else:
                    param.grad = None
                # 恢复其他属性
                param.requires_grad = param_data.get('requires_grad', False)
                param.name = param_data.get('name')

        # 恢复训练状态
        if 'training' in d:
            self.training = d['training']

    # 辅助函数：仅处理numpy/cupy数组→纯列表（适配Tensor）
    def _to_pure_list(self, tensor_like):
        if tensor_like is None:
            return None
        if isinstance(tensor_like, np.ndarray):
            return tensor_like.tolist()
        elif has_cupy and isinstance(tensor_like, cp.ndarray):
            return cp.asnumpy(tensor_like).tolist()
        elif isinstance(tensor_like, (list, tuple)):
            return [self._to_pure_list(item) for item in tensor_like]
        elif isinstance(tensor_like, (int, float, bool)):
            return tensor_like
        else:
            return float(tensor_like)

    def _from_pure_list(self, pure_list):
        if isinstance(pure_list, list):
            return [self._from_pure_list(item) for item in pure_list]
        else:
            return pure_list
    
    #"""类似PyTorch的state_dict，只返回参数数据"""
    # def state_dict(self):    
    #     params_dict = {}
    #     self._flatten_params(params_dict)
        
    #     state = {}
    #     for key, param in params_dict.items():
    #         if hasattr(param, 'data'):
    #             state[key] = {
    #                 'data': param.data,
    #                 'requires_grad': getattr(param, 'requires_grad', True)
    #             }
    #     return state


class Sequential(Module):
    def __init__(self, *layers):
        super().__init__()
        self.layers = []
        for i, layer in enumerate(layers):
            setattr(self, 'l' + str(i), layer)
            self.layers.append(layer)

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        # Replacing lN during fine-tuning must change the executed layer too.
        if name.startswith('l') and name[1:].isdecimal():
            index = int(name[1:])
            if name == f'l{index}' and index < len(self.__dict__.get('layers', ())):
                self.layers[index] = value

    def forward(self, inputs):
        inputs = inputs.to(self.device)
        for layer in self.layers:
            inputs = layer(inputs)
        return inputs

#多层感知机
class MLP(Module):
    def __init__(self, fc_output_sizes, activation=sigmoid):
        super().__init__()
        self.activation = activation
        self.layers = []

        for i, out_size in enumerate(fc_output_sizes):
            layer = Linear(out_size)
            setattr(self, 'l' + str(i), layer)
            self.layers.append(layer)

    def forward(self, inputs):
        inputs = inputs.to(self.device)
        for l in self.layers[:-1]:
            inputs = self.activation(l(inputs))
        return self.layers[-1](inputs)


#简单的卷积模型
class CNNWithPooling(Module):
    def __init__(self, in_channels=3, num_classes=10):
      
        super().__init__()
        self.layers = []
        
        # 卷积层部分
        layers = [
            Conv2d(in_channels=in_channels,out_channels=32, kernel_size=3, pad=1),  # 卷积层
            relu,                   # 激活函数
            F.Pooling(kernel_size=2,stride=2),        # 池化层
            
            Conv2d(out_channels=64, kernel_size=3, pad=1),
            relu,
            F.Pooling(kernel_size=2,stride=2),
       
        ]
        
        # 全连接层部分
        fc_layers = [
            flatten,
            Linear(128),
            relu,
            Linear(64),
            sigmoid,                # Sigmoid激活
            Linear(num_classes),
            softmax              # Softmax输出
        ]
        
        # 合并所有层
        all_layers = layers + fc_layers
        
        # 动态设置属性
        for i, layer in enumerate(all_layers):
            setattr(self, 'l' + str(i), layer)
            self.layers.append(layer)

    def forward(self, inputs):
        inputs = inputs.to(self.device)
        for layer in self.layers:
            inputs = layer(inputs)
        return inputs

class ResidualBlock(Module):
    def __init__(self, in_channels, out_channels, stride=1, downsample=False):
        super().__init__()
        self.conv1 = Conv2d(out_channels, kernel_size=3, stride=stride, pad=1)
        self.bn1 = BatchNorm(out_channels)
        self.relu = relu
        self.conv2 = Conv2d(out_channels, kernel_size=3, stride=1, pad=1)
        self.bn2 = BatchNorm(out_channels)
        if downsample:
            self.conv3 = Conv2d(out_channels, kernel_size=1, stride=stride, in_channels=in_channels)
        else:
            self.conv3 = None
        self.downsample = downsample

    def forward(self, x):
        x = x.to(self.device)
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        if self.conv3:
            x = self.conv3(x)
        y = self.relu(x + y)
        return y


# ─── 经典网络架构 ────────────────────────────────────────────────────────────

class LeNet(Module):
    """
    LeNet-5 变体。
    原始 LeNet-5 面向 32×32 单通道输入（10 类），
    这里支持自定义 in_channels 和 num_classes。
    输入尺寸建议 ≥ 16×16。
    """
    def __init__(self, in_channels=1, num_classes=10):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

        self.conv1 = Conv2d(6,  kernel_size=5, pad=2, in_channels=in_channels)
        self.conv2 = Conv2d(16, kernel_size=5, pad=0)
        self.fc1   = Linear(120)
        self.fc2   = Linear(84)
        self.fc3   = Linear(num_classes)

    def forward(self, x):
        x = x.to(self.device)
        x = F.Pooling(kernel_size=2, stride=2)(relu(self.conv1(x)))
        x = F.Pooling(kernel_size=2, stride=2)(relu(self.conv2(x)))
        x = flatten(x)
        x = relu(self.fc1(x))
        x = relu(self.fc2(x))
        return self.fc3(x)


class AlexNet(Module):
    """
    AlexNet 轻量适配版。
    原始 AlexNet 面向 224×224，本版本对 32×32～224×224 均可运行：
      - 使用 3×3 卷积代替部分 11×11 卷积以兼容小输入
      - 全连接层缩减至 1024，保持参数量合理
    推荐输入尺寸：64×64 及以上以充分体现分层特征提取。
    """
    def __init__(self, in_channels=3, num_classes=10):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

        # 特征提取
        self.conv1 = Conv2d(64,  kernel_size=3, stride=1, pad=1, in_channels=in_channels)
        self.conv2 = Conv2d(192, kernel_size=3, pad=1)
        self.conv3 = Conv2d(384, kernel_size=3, pad=1)
        self.conv4 = Conv2d(256, kernel_size=3, pad=1)
        self.conv5 = Conv2d(256, kernel_size=3, pad=1)
        # 全连接
        self.fc1 = Linear(1024)
        self.fc2 = Linear(512)
        self.fc3 = Linear(num_classes)

    def forward(self, x):
        x = x.to(self.device)
        x = F.Pooling(kernel_size=2, stride=2)(relu(self.conv1(x)))
        x = F.Pooling(kernel_size=2, stride=2)(relu(self.conv2(x)))
        x = relu(self.conv3(x))
        x = relu(self.conv4(x))
        x = F.Pooling(kernel_size=2, stride=2)(relu(self.conv5(x)))
        x = flatten(x)
        x = relu(self.fc1(x))
        x = relu(self.fc2(x))
        return self.fc3(x)


class VGG(Module):
    """
    VGG 系列网络。通过 cfg 参数选择变体：
      - 'VGG11'：每阶段 1 个卷积
      - 'VGG13'：每阶段 2 个卷积（前两阶段 2 层）
      - 'VGG16'：标准 VGG16 配置
    推荐输入尺寸：32×32 以上。全连接层宽度自适应输入大小。
    """
    CONFIGS = {
        'VGG11': [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
        'VGG13': [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
        'VGG16': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M'],
    }

    def __init__(self, cfg='VGG11', in_channels=3, num_classes=10):
        super().__init__()
        self.cfg_name   = cfg
        self.in_channels = in_channels
        self.num_classes = num_classes

        layer_cfg = self.CONFIGS[cfg]
        self._conv_layers = []
        c_in = in_channels
        for i, v in enumerate(layer_cfg):
            if v == 'M':
                self._conv_layers.append(('pool', None))
            else:
                conv = Conv2d(v, kernel_size=3, pad=1, in_channels=c_in)
                bn   = BatchNorm2d(v)
                setattr(self, f'conv_{i}', conv)
                setattr(self, f'bn_{i}',   bn)
                self._conv_layers.append(('conv_bn_relu', (f'conv_{i}', f'bn_{i}')))
                c_in = v

        self.fc1 = Linear(512)
        self.fc2 = Linear(num_classes)

    def forward(self, x):
        x = x.to(self.device)
        for kind, meta in self._conv_layers:
            if kind == 'pool':
                x = F.Pooling(kernel_size=2, stride=2)(x)
            else:
                conv_name, bn_name = meta
                x = relu(getattr(self, bn_name)(getattr(self, conv_name)(x)))
        x = flatten(x)
        x = relu(self.fc1(x))
        return self.fc2(x)


class ResNet18(Module):
    """
    ResNet-18：使用框架内置 ResidualBlock 组建的 18 层残差网络。
    适配小输入（如 32×32）：首层改用 3×3 卷积（stride=1），去掉 MaxPool，
    全局平均池化替代固定大小全连接展平。
    """
    def __init__(self, in_channels=3, num_classes=10):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

        # stem（小输入适配：3×3 conv + stride=1，无 MaxPool）
        self.stem_conv = Conv2d(64, kernel_size=3, stride=1, pad=1, in_channels=in_channels)
        self.stem_bn   = BatchNorm2d(64)

        # layer1: 2 × ResBlock(64→64, stride=1)
        self.l1a = ResidualBlock(64,  64,  stride=1, downsample=False)
        self.l1b = ResidualBlock(64,  64,  stride=1, downsample=False)

        # layer2: 2 × ResBlock(64→128, stride=2)
        self.l2a = ResidualBlock(64,  128, stride=2, downsample=True)
        self.l2b = ResidualBlock(128, 128, stride=1, downsample=False)

        # layer3: 2 × ResBlock(128→256, stride=2)
        self.l3a = ResidualBlock(128, 256, stride=2, downsample=True)
        self.l3b = ResidualBlock(256, 256, stride=1, downsample=False)

        # layer4: 2 × ResBlock(256→512, stride=2)
        self.l4a = ResidualBlock(256, 512, stride=2, downsample=True)
        self.l4b = ResidualBlock(512, 512, stride=1, downsample=False)

        self.fc = Linear(num_classes)

    def forward(self, x):
        x = x.to(self.device)
        # stem
        x = relu(self.stem_bn(self.stem_conv(x)))
        # residual stages
        x = self.l1b(self.l1a(x))
        x = self.l2b(self.l2a(x))
        x = self.l3b(self.l3a(x))
        x = self.l4b(self.l4a(x))
        # global average pool → flatten → fc
        x = F.global_average_pooling(x)   # (N, 512, 1, 1)
        x = flatten(x)                     # (N, 512)
        return self.fc(x)
