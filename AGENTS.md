# EnNeuro 项目说明

## 开发分支

本项目的后续修改统一在 `agent` 分支进行，除非用户明确指定其他分支。修改文件前用 `git branch --show-current` 确认分支。如果 `agent` 已在其他工作区检出，用 `git worktree list` 找到并进入该工作区。

## 验证脚本与交付

- 验证脚本应兼容下面两个本地数据目录。涉及车辆数据时，提供可配置的数据路径参数，使用对应的数据集目录。示例命令使用完整路径。
  - Car Behavioral Cloning：`D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data`
  - DonkeyCar：`D:\Undergraduate\WZH\EnNeuro\Enneuro-Project\tests\test_donkey\data`
- 每完成一部分修改，交付时提供对应的验证脚本和可直接运行的 PowerShell 启动命令。
- 用户使用 PowerShell 7.7，可以使用 PowerShell 7 语法。Python 脚本的启动命令直接用 `python`，不要使用 `$Py` 变量替代。

## CUDA 版本兼容性

当运行测试或代码时遇到因 **CUDA 版本过新导致 API 不支持** 的错误（例如 `cupy` 或 CUDA kernel 相关的 `CUDADriverError`、`cupy.cuda.driver.CUDADriverError` 等），请临时将 CUDA 切换到 **12.6** 版本。

机器上已安装 CUDA 12.6，路径为：

```
C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6
```

**切换方式（在当前终端会话中临时生效）：**

PowerShell：
```powershell
$env:CUDA_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
$env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin;" + $env:PATH
```

CMD：
```cmd
set CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6
set PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin;%PATH%
```

切换后重新运行失败的命令即可。此操作仅对当前终端会话有效，不影响系统全局配置。
