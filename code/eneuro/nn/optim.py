from ..base import Tensor,Parameter
from .._nvtx import nvtx_annotate
from ..utils import StateDict
from ..base.functions import to_xp, get_array_module
import numpy as np
from typing import Any
try:
    import cupy as cp
    has_cupy = True
except ImportError:
    has_cupy = False

def is_array(x):
    if isinstance(x, np.ndarray):
        return True
    if has_cupy and isinstance(x, cp.ndarray):
        return True
    return False

LR_KEY = 'lr'
M_KEY = 'm'
S_KEY = 's'
T_KEY = 't'
V_KEY = 'v'
BETA1_KEY = 'beta1'
BETA2_KEY = 'beta2'
EPS_KEY = 'eps'
L2_LAMBDA_KEY = 'l2_lambda'
L1_LAMBDA_KEY = 'l1_lambda'

class Optimizer(StateDict):
    #params: list[Parameter]
    #_state: dict[str, Any] = {}

    def __init__(self, params: list[Parameter], lr: float = 0.01,
                 l2_lambda: float = 0.0, l1_lambda: float = 0.0):
        # 每个 Optimizer 实例独立维护 Adam 动量/步数；类级 _state 会让顺序
        # benchmark 的三方意外共享历史状态，破坏相同初始条件。
        self._state = {}
        # 排除不可训练参数
        params = [param for param in params if param.requires_grad == True]
        
        self.params = list(params)
        self._state: dict[str, Any] = {}
        self._state.update(
            lr=lr, 
            l2_lambda=l2_lambda, 
            l1_lambda=l1_lambda
        )
    
    def step(self):
        """执行单步参数更新，子类必须实现"""
        raise NotImplementedError
    
    def zero_grad(self):
        """清空梯度"""
        for param in self.params:
            param.grad = None

    def to_dict(self) -> dict:
        state = {}
        for k, v in self._state.items():
            if isinstance(v, dict):
                if k not in state:
                    state[k] = {}
                for idx, arr in v.items():
                    # 'key': {'idx': ndarray} -> 'key': {'idx': list}
                    if is_array(arr):
                        state[k][idx] = arr.tolist()

                    # 'key': {'idx': other} -> 'key': {'idx': other}
                    else:
                        state[k][idx] = arr
            else:
                # 'key': ndarray -> 'key': list
                if is_array(v):
                    state[k] = v.tolist()
                
                # 'key': other -> 'key': other
                else:
                    state[k] = v
        return state

    def from_dict(self, d: dict) -> None:
        new_state = {}
        for k, v in d.items():
            if isinstance(v, dict):
                if k not in new_state:
                    new_state[k] = {}
                for idx, arr in v.items():
                    # 'key': {'idx': list} -> 'key': {'idx': ndarray}
                    if isinstance(arr, list):
                        xp = np
                        if self.params and len(self.params) > 0:
                            xp = get_array_module(self.params[0].data)
                        new_state[k][idx] = xp.array(arr)
                    else:
                        new_state[k][idx] = arr
            else:
                new_state[k] = v
        self._state = new_state

    def _apply_regularization(self, param: Parameter, grad_data) -> np.ndarray:
        xp = get_array_module(param.data)
        grad_data = xp.asarray(grad_data)
        if param.name != 'W':
            return grad_data  # 只对权重进行正则化
        """应用正则化到梯度"""
        l2_lambda = self._state.get(L2_LAMBDA_KEY, 0.0)
        l1_lambda = self._state.get(L1_LAMBDA_KEY, 0.0)
        
        # L2正则化 (权重衰减)
        # Loss = Loss + l2_lambda * ||w||^2
        # dLoss/dw = dLoss/dw + 2 * l2_lambda * w
        
        if l2_lambda > 0:
            grad_data += 2 * l2_lambda * param.data
        
        # L1正则化
        # Loss = Loss + l1_lambda * ||w||_1
        # dLoss/dw = dLoss/dw + l1_lambda * sign(w)
        if l1_lambda > 0:
            # 使用次梯度处理0值
            
            sign = xp.sign(param.data)
            sign[param.data == 0] = 0  # 在0处，次梯度可以是[-1, 1]之间的任意值，通常取0
            grad_data += l1_lambda * sign
        
        return grad_data
    
class SGD(Optimizer):
    def __init__(self, params: list[Parameter], lr: float = 0.01,
                 l2_lambda: float = 0.0, l1_lambda: float = 0.0):
        super().__init__(params, lr, l2_lambda, l1_lambda)

    @nvtx_annotate("nn/optimizer:SGD")
    def step(self):
        for param in self.params:
            if param.grad is None:
                continue
            
            # 应用正则化
            grad = self._apply_regularization(param, param.grad.data)
            param.grad.data = grad

            xp = get_array_module(param.data)
            param.data -= xp.asarray(self._state[LR_KEY]) * xp.asarray(param.grad.data)
            
            '''
            print(type(param.grad.data))
            print(param.grad.data)
            t = self._state[LR_KEY] * param.grad.data
            t = param.data - t
            param.data = t
            '''
    
class MomentumSGD(Optimizer):
    def __init__(self, params: list[Parameter], lr: float = 0.01,
                 l2_lambda: float = 0.0, l1_lambda: float = 0.0, momentum: float = 0.9):
        super().__init__(params, lr, l2_lambda, l1_lambda)
        self._state.update(m=momentum)
        
        if V_KEY not in self._state:
            self._state[V_KEY] = {}

    @nvtx_annotate("nn/optimizer:MomentumSGD")
    def step(self):
        _lr, _m = self._state[LR_KEY], self._state[M_KEY]
        _vdict = self._state[V_KEY]

        for idx in range(len(self.params)):
            param = self.params[idx]
            if param.grad is None:
                continue

            xp = get_array_module(param.data)

            # 应用正则化
            grad = self._apply_regularization(param, param.grad.data)

            # 将grad和标量转换为与xp匹配的类型
            if xp is not np:
                dtype = param.data.dtype
                grad = xp.asarray(grad, dtype=dtype)
                lr_value = xp.asarray(_lr, dtype=dtype)
                momentum_value = xp.asarray(_m, dtype=dtype)
            else:
                dtype = param.data.dtype
                grad = np.asarray(grad, dtype=dtype)
                lr_value = np.asarray(_lr, dtype=dtype)
                momentum_value = np.asarray(_m, dtype=dtype)

            _v = _vdict.get(str(idx), xp.zeros_like(param.data))

            # 确保_v是正确类型的数组（与xp匹配）
            if xp is not np:
                _v = xp.asarray(_v, dtype=dtype)
            else:
                _v = np.asarray(_v, dtype=dtype)

            # v = v*m - lr*grad
            _v = _v * momentum_value - lr_value * grad
            # w = w + v
            param.data += _v

            self._state[V_KEY][str(idx)] = _v
    
class Adam(Optimizer):
    def __init__(self, params: list[Parameter], lr: float = 0.01,
                 l2_lambda: float = 0.0, l1_lambda: float = 0.0, beta1: float = 0.9, beta2: float = 0.999, eps = 1e-10):
        super().__init__(params, lr, l2_lambda, l1_lambda)
        self._state.update(beta1=beta1, beta2=beta2, eps=eps)

        if S_KEY not in self._state:
            self._state[S_KEY] = {}
        if V_KEY not in self._state:
            self._state[V_KEY] = {}

        if T_KEY not in self._state:
            self._state[T_KEY] = 0

    @nvtx_annotate("nn/optimizer:Adam")
    def step(self):
        _lr, _b1, _b2, _eps = self._state[LR_KEY], self._state[BETA1_KEY], self._state[BETA2_KEY], self._state[EPS_KEY]
        _vdict = self._state[V_KEY]
        _sdict = self._state[S_KEY]

        self._state[T_KEY] += 1
        _t = self._state[T_KEY]

        for idx in range(len(self.params)):
            param = self.params[idx]
            if param.grad is None:
                continue

            xp = get_array_module(param.data)

            # 应用正则化
            grad = self._apply_regularization(param, param.grad.data)

            # 将grad和标量转换为与xp匹配的类型
            if xp is not np:
                dtype = param.data.dtype
                grad = xp.asarray(grad, dtype=dtype)
                lr_value = xp.asarray(_lr, dtype=dtype)
                beta1_value = xp.asarray(_b1, dtype=dtype)
                beta2_value = xp.asarray(_b2, dtype=dtype)
                eps_value = xp.asarray(_eps, dtype=dtype)
                one_minus_b1 = xp.asarray(1, dtype=dtype) - beta1_value
                one_minus_b2 = xp.asarray(1, dtype=dtype) - beta2_value
            else:
                dtype = param.data.dtype
                grad = np.asarray(grad, dtype=dtype)
                lr_value = np.asarray(_lr, dtype=dtype)
                beta1_value = np.asarray(_b1, dtype=dtype)
                beta2_value = np.asarray(_b2, dtype=dtype)
                eps_value = np.asarray(_eps, dtype=dtype)
                one_minus_b1 = 1 - beta1_value
                one_minus_b2 = 1 - beta2_value

            _v = _vdict.get(str(idx), xp.zeros_like(param.data))
            _s = _sdict.get(str(idx), xp.zeros_like(param.data))

            # 确保_v和_s是正确类型的数组（与xp匹配）
            if xp is not np:
                _v = xp.asarray(_v, dtype=dtype)
                _s = xp.asarray(_s, dtype=dtype)
            else:
                _v = np.asarray(_v, dtype=dtype)
                _s = np.asarray(_s, dtype=dtype)

            # v = v*beta1 + (1-beta1)*grad
            _v = _v * beta1_value + one_minus_b1 * grad
            # s = s*beta2 + (1-beta2)*grad*grad
            _s = _s * beta2_value + one_minus_b2 * xp.power(grad, 2)

            # 计算修正
            v_hat = _v / (1 - beta1_value ** _t)
            s_hat = _s / (1 - beta2_value ** _t)

            # w = w - lr*v / sqrt(s + eps)
            param.data -= lr_value * v_hat / xp.sqrt(s_hat + eps_value)

            self._state[V_KEY][str(idx)], self._state[S_KEY][str(idx)] = _v, _s
