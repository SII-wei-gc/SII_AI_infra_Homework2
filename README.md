# ResNet9 CUTLASS Implementation

PyTorch ResNet9 实现，包含标准卷积、CUTLASS优化卷积和混合精度训练对比。

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
cd src/cutlass_ops && pip install -e . --no-build-isolation
```

### 2. 下载数据集

```bash
python3 scripts/download_mnist.py --output-dir data
```

### 3. 训练模型

```bash
# FP32 baseline
python3 scripts/train.py --config configs/baseline_resnet9.yaml --data-dir data --device cuda

# PyTorch AMP 
python3 scripts/train.py --config configs/pytorch_amp_resnet9.yaml --data-dir data --device cuda

# 手动混合精度 
python3 scripts/train.py --config configs/mixed_precision_resnet9.yaml --data-dir data --device cuda

# CUTLASS FP16
python3 scripts/train.py --config configs/resnet9_amp_cutlass.yaml --data-dir data --device cuda

# CUTLASS Mixed Precision
python3 scripts/train.py --config configs/resnet9_mixed_precision_cutlass.yaml --data-dir data --device cuda
```

### 4. 查看结果

```bash
# TensorBoard
tensorboard --logdir outputs/

# 对比结果
python3 scripts/compare_results.py
```

## 详细文档

完整的实验步骤和结果分析请查看：

📄 **[实验日志](reports/experiment_log.md)**

包含：
- 详细的执行步骤
- 预期输出结果
- 性能对比分析
- 关键发现和最佳实践

## 项目结构

```
.
├── configs/              # YAML配置文件
├── src/                  # 源代码
│   ├── models/          # 模型定义
│   └── data/            # 数据加载
├── scripts/             # 训练和工具脚本
├── outputs/             # 训练输出
└── reports/             # 实验报告
```

## 任务进度

- [x] ResNet9 标准实现
- [x] FP32 训练
- [x] 手动混合精度训练
- [x] PyTorch AMP训练
- [x] CUTLASS卷积算子实现
- [x] PyTorch custom operator注册
- [ ] CUTLASS编译和性能调优
- [ ] 不同tile配置对比实验

## 参考

- [task.md](task.md) - 项目任务说明
- [reports/experiment_log.md](reports/experiment_log.md) - 详细实验日志

