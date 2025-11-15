## 使用 CUTLASS Profiler 测试 MNIST 上 ResNet‑9 的 Conv2D（H200）

下面是从进入 `cutlass` 仓库开始，到使用 `cutlass_profiler` 进行 Conv2D 测试的完整指引。请按顺序在终端中执行。

---

## 1. 进入 CUTLASS 源码目录

如果你还没有 `cutlass` 源码，可以先在你习惯的工作目录中克隆：

```bash
git clone https://github.com/NVIDIA/cutlass.git
```

之后进入 `cutlass` 仓库：

```bash
cd cutlass
```

> 如果你已经有本地 `cutlass` 仓库，可以用 `cd` 进入已有路径即可。

---

## 2. 创建并进入构建目录

```bash
mkdir -p build
cd build
```

---

## 3. 使用 CMake 配置（只关心 Conv2D Tensor Core 内核）

假设你的 H200 对应的 Compute Capability 是 **sm90a**，可以先按下面命令配置（若实际是 sm90，则把所有 `90a` 改成 `90`）：

```bash
cmake .. \
  -DCUTLASS_NVCC_ARCHS="90" \
  -DCUTLASS_ENABLE_EXAMPLES=OFF \
  -DCUTLASS_ENABLE_TESTS=OFF \
  -DCUTLASS_UNITY_BUILD_ENABLED=ON \
  -DCUTLASS_LIBRARY_KERNELS="cutlass3x_sm90_tensorop_conv2d_fprop*"
```

- `CUTLASS_NVCC_ARCHS`：设置目标 GPU 架构（Hopper 一般是 90 或 90a）。
- `CUTLASS_LIBRARY_KERNELS`：只实例化 `sm90 tensorop conv2d fprop` 内核，减少编译时间和二进制大小。

如果你的 GPU 不是 90a，请先用下面命令确认：

```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv
```

根据输出的 `compute_cap` 调整 `CUTLASS_NVCC_ARCHS` 与 `CUTLASS_LIBRARY_KERNELS` 中的架构编号。

---

## 4. 编译 cutlass_profiler

仍然在 `cutlass/build` 目录下执行：

```bash
make cutlass_profiler -j$(nproc)
```

编译完成后，可以检查可执行文件是否存在：

```bash
ls tools/profiler/cutlass_profiler
./tools/profiler/cutlass_profiler --help | head
```

---

## 5. 选择一组适用于 MNIST 上 ResNet‑9 的 Conv2D 超参

这里先为 **ResNet‑9 的第一层卷积** 选择一组典型配置，你可以先用这组参数验证 profiler 是否工作正常：

- **输入（来自 MNIST）**
  - 批大小：`N = 128`
  - 通道数：`C = 1`
  - 高度：`H = 28`
  - 宽度：`W = 28`
- **卷积核**
  - 输出通道数（卷积核个数）：`K = 64`
  - 卷积核尺寸：`R = 3`，`S = 3`
  - 步幅：`stride_h = 1`，`stride_w = 1`
  - 填充：`pad_h = 1`，`pad_w = 1`
  - 膨胀：`dilation_h = 1`，`dilation_w = 1`

这是一个典型的 “3×3, stride 1, same padding” 配置，与 MNIST+ResNet‑9 很匹配。

---

## 6. 使用 cutlass_profiler 测试这组 Conv2D 配置

在 `cutlass/build` 目录中运行下面命令：

```bash
./tools/profiler/cutlass_profiler \
  --operation=conv2d \
  --kernels=tensorop*fprop \
  --verification-providers=device \
  --n=128 \
  --h=28 \
  --w=28 \
  --c=1 \
  --k=64 \
  --r=3 \
  --s=3 \
  --pad_h=1 \
  --pad_w=1 \
  --stride_h=1 \
  --stride_w=1 \
  --dilation_h=1 \
  --dilation_w=1
```

参数和之后你要替换的真实超参一一对应：

- `--n`：batch size
- `--h, --w`：输入特征图高、宽
- `--c`：输入通道数
- `--k`：输出通道数（卷积核个数）
- `--r, --s`：卷积核高、宽
- `--pad_h, --pad_w`：padding
- `--stride_h, --stride_w`：stride
- `--dilation_h, --dilation_w`：dilation

`--kernels=tensorop*fprop` 指定只测试 Tensor Core 的前向卷积内核，  
`--verification-providers=device` 则使用 GPU 做结果验证。

命令执行完后，终端会输出不同内核在该配置下的性能指标。

---

## 7. 按真实 ResNet‑9 超参调整命令

当你有了真实训练脚本中某一层的超参，只需要在上面的命令中替换对应部分即可。例如：

```bash
./tools/profiler/cutlass_profiler \
  --operation=conv2d \
  --kernels=tensorop*fprop \
  --verification-providers=device \
  --n=你的batch_size \
  --h=你的H \
  --w=你的W \
  --c=该层输入通道C \
  --k=该层输出通道K \
  --r=卷积核高R \
  --s=卷积核宽S \
  --pad_h=该层pad_h \
  --pad_w=该层pad_w \
  --stride_h=该层stride_h \
  --stride_w=该层stride_w \
  --dilation_h=该层dilation_h \
  --dilation_w=该层dilation_w
```

你可以为 ResNet‑9 的每一层 Conv2D 分别运行一遍 profiler，观察在 H200 上不同空间尺寸、通道数和 batch 下 Tensor Core 内核的性能表现。


