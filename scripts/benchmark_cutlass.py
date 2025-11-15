#!/usr/bin/env python3
"""
CUTLASS Conv2d Performance Benchmark

Benchmark CUTLASS convolution operators with different tile configurations.
Measures forward/backward time, throughput, memory usage, and compares with PyTorch baseline.
"""

import argparse
import csv
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Dict, Any
import itertools

import torch
import torch.nn as nn
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cutlass_ops import CutlassConv2d


# ResNet9 MNIST 卷积层配置
RESNET9_CONV_CONFIGS = [
    # (in_ch, out_ch, h, w, kernel, stride, padding, name)
    (1, 64, 28, 28, 3, 1, 1, "conv1"),
    (64, 128, 28, 28, 3, 1, 1, "conv2"),
    (128, 128, 14, 14, 3, 1, 1, "res1_conv1"),
    (128, 128, 14, 14, 3, 1, 1, "res1_conv2"),
    (128, 256, 14, 14, 3, 1, 1, "conv3"),
    (256, 256, 7, 7, 3, 1, 1, "res2_conv1"),
    (256, 256, 7, 7, 3, 1, 1, "res2_conv2"),
    (256, 512, 7, 7, 3, 1, 1, "conv4"),
    (512, 512, 7, 7, 3, 1, 1, "res3_conv1"),
    (512, 512, 7, 7, 3, 1, 1, "res3_conv2"),
]


@dataclass
class BenchmarkResult:
    """Benchmark 结果数据类"""
    layer_name: str
    batch_size: int
    in_channels: int
    out_channels: int
    height: int
    width: int
    kernel_size: int
    stride: int
    padding: int
    
    # CUTLASS 配置
    tile_m: int
    tile_n: int
    tile_k: int
    warp_m: int
    warp_n: int
    warp_k: int
    stages: int
    
    # 性能指标
    forward_time_ms: float
    backward_time_ms: float
    total_time_ms: float
    forward_gflops: float
    backward_gflops: float
    throughput_samples_per_sec: float
    memory_mb: float
    
    # Baseline 对比
    baseline_forward_ms: float
    baseline_backward_ms: float
    speedup_forward: float
    speedup_backward: float


def compute_conv_flops(
    batch_size: int,
    in_channels: int,
    out_channels: int,
    input_height: int,
    input_width: int,
    kernel_height: int,
    kernel_width: int,
    stride: int,
    padding: int,
) -> int:
    """
    计算卷积操作的 FLOPs.
    
    FLOPs = 2 * N * H_out * W_out * C_out * (C_in * kH * kW)
    因子 2 是因为每次乘累加算 2 个操作
    """
    output_height = (input_height + 2 * padding - kernel_height) // stride + 1
    output_width = (input_width + 2 * padding - kernel_width) // stride + 1
    
    flops = (
        2 * batch_size * output_height * output_width * out_channels 
        * in_channels * kernel_height * kernel_width
    )
    return flops


def benchmark_forward(
    conv_layer: nn.Module,
    input_tensor: torch.Tensor,
    warmup: int = 10,
    iterations: int = 100,
) -> float:
    """
    Benchmark forward pass.
    
    Returns:
        Average forward time in milliseconds
    """
    conv_layer.eval()
    
    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = conv_layer(input_tensor)
    
    torch.cuda.synchronize()
    
    # Timing
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    
    with torch.no_grad():
        start_event.record()
        for _ in range(iterations):
            _ = conv_layer(input_tensor)
        end_event.record()
    
    torch.cuda.synchronize()
    elapsed_time = start_event.elapsed_time(end_event)
    
    return elapsed_time / iterations


def benchmark_backward(
    conv_layer: nn.Module,
    input_tensor: torch.Tensor,
    warmup: int = 10,
    iterations: int = 100,
    use_torch_autograd: bool = False,
) -> float:
    """
    Benchmark backward pass.
    
    Note: CUTLASS kernels don't have custom backward implementation,
    so we use PyTorch's autograd which may call standard Conv2d backward.
    
    Returns:
        Average backward time in milliseconds
    """
    if use_torch_autograd:
        # For CUTLASS, we measure backward using PyTorch's autograd
        # This will use PyTorch's standard backward, not CUTLASS
        conv_layer.train()
        
        # Warmup
        for _ in range(warmup):
            input_tensor.grad = None
            output = conv_layer(input_tensor)
            loss = output.sum()
            loss.backward()
        
        torch.cuda.synchronize()
        
        # Timing
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        start_event.record()
        for _ in range(iterations):
            input_tensor.grad = None
            output = conv_layer(input_tensor)
            loss = output.sum()
            loss.backward()
        end_event.record()
        
        torch.cuda.synchronize()
        elapsed_time = start_event.elapsed_time(end_event)
        
        return elapsed_time / iterations
    else:
        # Standard backward for PyTorch baseline
        conv_layer.train()
        
        # Warmup
        for _ in range(warmup):
            input_tensor.grad = None
            output = conv_layer(input_tensor)
            loss = output.sum()
            loss.backward()
        
        torch.cuda.synchronize()
        
        # Timing
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        start_event.record()
        for _ in range(iterations):
            input_tensor.grad = None
            output = conv_layer(input_tensor)
            loss = output.sum()
            loss.backward()
        end_event.record()
        
        torch.cuda.synchronize()
        elapsed_time = start_event.elapsed_time(end_event)
        
        return elapsed_time / iterations


def benchmark_conv_config(
    conv_config: Tuple,
    cutlass_params: Dict[str, int],
    batch_size: int,
    device: torch.device,
    warmup: int = 10,
    iterations: int = 100,
) -> BenchmarkResult:
    """
    Benchmark 单个卷积配置.
    """
    in_ch, out_ch, h, w, kernel, stride, padding, name = conv_config
    
    # 创建 CUTLASS Conv
    cutlass_conv = CutlassConv2d(
        in_ch, out_ch,
        kernel_size=kernel,
        stride=stride,
        padding=padding,
        bias=False,
        **cutlass_params
    ).to(device).half()
    
    # 创建 PyTorch baseline Conv
    pytorch_conv = nn.Conv2d(
        in_ch, out_ch,
        kernel_size=kernel,
        stride=stride,
        padding=padding,
        bias=False
    ).to(device).half()
    
    # 创建输入 - 确保内存对齐
    input_tensor = torch.randn(
        batch_size, in_ch, h, w,
        device=device,
        dtype=torch.float16
    ).contiguous()
    input_tensor.requires_grad = True
    
    # 清空显存统计
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.empty_cache()
    
    # Benchmark CUTLASS
    cutlass_forward_time = benchmark_forward(cutlass_conv, input_tensor, warmup, iterations)
    # Note: CUTLASS backward uses PyTorch's autograd (not a custom CUTLASS backward kernel)
    cutlass_backward_time = benchmark_backward(cutlass_conv, input_tensor, warmup, iterations, use_torch_autograd=True)
    
    # 记录显存使用
    memory_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    
    # Benchmark PyTorch baseline
    baseline_forward_time = benchmark_forward(pytorch_conv, input_tensor, warmup, iterations)
    baseline_backward_time = benchmark_backward(pytorch_conv, input_tensor, warmup, iterations)
    
    # 计算 FLOPs
    flops = compute_conv_flops(
        batch_size, in_ch, out_ch, h, w, kernel, kernel, stride, padding
    )
    
    # 计算 GFLOPS
    forward_gflops = (flops / (cutlass_forward_time / 1000)) / 1e9
    backward_gflops = (flops * 2 / (cutlass_backward_time / 1000)) / 1e9  # backward 约 2x FLOPs
    
    # 计算吞吐量
    total_time = cutlass_forward_time + cutlass_backward_time
    throughput = (batch_size * 1000) / total_time  # samples per second
    
    # 计算加速比
    speedup_forward = baseline_forward_time / cutlass_forward_time
    speedup_backward = baseline_backward_time / cutlass_backward_time
    
    return BenchmarkResult(
        layer_name=name,
        batch_size=batch_size,
        in_channels=in_ch,
        out_channels=out_ch,
        height=h,
        width=w,
        kernel_size=kernel,
        stride=stride,
        padding=padding,
        tile_m=cutlass_params['tile_m'],
        tile_n=cutlass_params['tile_n'],
        tile_k=cutlass_params['tile_k'],
        warp_m=cutlass_params['warp_m'],
        warp_n=cutlass_params['warp_n'],
        warp_k=cutlass_params['warp_k'],
        stages=cutlass_params['stages'],
        forward_time_ms=cutlass_forward_time,
        backward_time_ms=cutlass_backward_time,
        total_time_ms=total_time,
        forward_gflops=forward_gflops,
        backward_gflops=backward_gflops,
        throughput_samples_per_sec=throughput,
        memory_mb=memory_mb,
        baseline_forward_ms=baseline_forward_time,
        baseline_backward_ms=baseline_backward_time,
        speedup_forward=speedup_forward,
        speedup_backward=speedup_backward,
    )


def generate_param_grid(args) -> List[Dict[str, int]]:
    """
    生成参数网格搜索空间.
    """
    if args.single_config:
        # 测试单个配置
        return [{
            'tile_m': args.tile_m,
            'tile_n': args.tile_n,
            'tile_k': args.tile_k,
            'warp_m': args.warp_m,
            'warp_n': args.warp_n,
            'warp_k': args.warp_k,
            'stages': args.stages,
        }]
    
    # 网格搜索
    tile_m_values = [64, 128]
    tile_n_values = [64, 128]
    tile_k_values = [32, 64]
    warp_m_values = [32, 64]
    warp_n_values = [32, 64]
    warp_k_values = [32, 64]
    stages_values = [2, 3]
    
    param_grid = []
    for tile_m, tile_n, tile_k, warp_m, warp_n, warp_k, stages in itertools.product(
        tile_m_values, tile_n_values, tile_k_values,
        warp_m_values, warp_n_values, warp_k_values,
        stages_values
    ):
        # 过滤无效配置：warp 必须小于等于 threadblock
        if warp_m <= tile_m and warp_n <= tile_n and warp_k <= tile_k:
            param_grid.append({
                'tile_m': tile_m,
                'tile_n': tile_n,
                'tile_k': tile_k,
                'warp_m': warp_m,
                'warp_n': warp_n,
                'warp_k': warp_k,
                'stages': stages,
            })
    
    return param_grid


def save_results_to_csv(results: List[BenchmarkResult], output_path: Path):
    """保存结果到 CSV 文件."""
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        
        # 写入表头
        writer.writerow([
            'layer_name', 'batch_size',
            'in_channels', 'out_channels', 'height', 'width',
            'kernel_size', 'stride', 'padding',
            'tile_m', 'tile_n', 'tile_k',
            'warp_m', 'warp_n', 'warp_k', 'stages',
            'forward_time_ms', 'backward_time_ms', 'total_time_ms',
            'forward_gflops', 'backward_gflops',
            'throughput_samples_per_sec', 'memory_mb',
            'baseline_forward_ms', 'baseline_backward_ms',
            'speedup_forward', 'speedup_backward'
        ])
        
        # 写入数据
        for r in results:
            writer.writerow([
                r.layer_name, r.batch_size,
                r.in_channels, r.out_channels, r.height, r.width,
                r.kernel_size, r.stride, r.padding,
                r.tile_m, r.tile_n, r.tile_k,
                r.warp_m, r.warp_n, r.warp_k, r.stages,
                f"{r.forward_time_ms:.4f}", f"{r.backward_time_ms:.4f}", f"{r.total_time_ms:.4f}",
                f"{r.forward_gflops:.2f}", f"{r.backward_gflops:.2f}",
                f"{r.throughput_samples_per_sec:.2f}", f"{r.memory_mb:.2f}",
                f"{r.baseline_forward_ms:.4f}", f"{r.baseline_backward_ms:.4f}",
                f"{r.speedup_forward:.2f}x", f"{r.speedup_backward:.2f}x"
            ])


def print_summary(results: List[BenchmarkResult]):
    """打印性能摘要."""
    if not results:
        return
    
    print("\n" + "="*80)
    print("BENCHMARK SUMMARY")
    print("="*80)
    
    # 按层分组统计
    layers = {}
    for r in results:
        if r.layer_name not in layers:
            layers[r.layer_name] = []
        layers[r.layer_name].append(r)
    
    print(f"\nTested {len(results)} configurations across {len(layers)} layers")
    print(f"Total configurations per layer: {len(results) // len(layers)}")
    
    # 找出每层的最佳配置
    print("\n" + "-"*80)
    print("BEST CONFIGURATIONS PER LAYER")
    print("-"*80)
    print(f"{'Layer':<15} {'Config':<30} {'Fwd(ms)':<10} {'Bwd(ms)':<10} {'Speedup':<10}")
    print("-"*80)
    
    for layer_name, layer_results in sorted(layers.items()):
        # 按总时间排序
        best = min(layer_results, key=lambda x: x.total_time_ms)
        config_str = f"T{best.tile_m}x{best.tile_n}x{best.tile_k}_W{best.warp_m}x{best.warp_n}x{best.warp_k}_S{best.stages}"
        avg_speedup = (best.speedup_forward + best.speedup_backward) / 2
        print(f"{layer_name:<15} {config_str:<30} {best.forward_time_ms:<10.3f} "
              f"{best.backward_time_ms:<10.3f} {avg_speedup:<10.2f}x")
    
    # 全局统计
    print("\n" + "-"*80)
    print("GLOBAL STATISTICS")
    print("-"*80)
    
    avg_speedup_fwd = sum(r.speedup_forward for r in results) / len(results)
    avg_speedup_bwd = sum(r.speedup_backward for r in results) / len(results)
    best_speedup_fwd = max(r.speedup_forward for r in results)
    best_speedup_bwd = max(r.speedup_backward for r in results)
    
    print(f"Average Forward Speedup:  {avg_speedup_fwd:.2f}x")
    print(f"Average Backward Speedup: {avg_speedup_bwd:.2f}x")
    print(f"Best Forward Speedup:     {best_speedup_fwd:.2f}x")
    print(f"Best Backward Speedup:    {best_speedup_bwd:.2f}x")
    
    avg_gflops_fwd = sum(r.forward_gflops for r in results) / len(results)
    avg_gflops_bwd = sum(r.backward_gflops for r in results) / len(results)
    
    print(f"\nAverage Forward GFLOPS:   {avg_gflops_fwd:.2f}")
    print(f"Average Backward GFLOPS:  {avg_gflops_bwd:.2f}")
    
    print("="*80 + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--output',
        type=Path,
        default=None,
        help='Output CSV file path'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=64,
        help='Batch size for benchmarking (default: 64)'
    )
    parser.add_argument(
        '--warmup',
        type=int,
        default=10,
        help='Number of warmup iterations (default: 10)'
    )
    parser.add_argument(
        '--iterations',
        type=int,
        default=100,
        help='Number of benchmark iterations (default: 100)'
    )
    parser.add_argument(
        '--single-config',
        action='store_true',
        help='Test only a single configuration'
    )
    parser.add_argument('--tile-m', type=int, default=128)
    parser.add_argument('--tile-n', type=int, default=128)
    parser.add_argument('--tile-k', type=int, default=64)
    parser.add_argument('--warp-m', type=int, default=64)
    parser.add_argument('--warp-n', type=int, default=64)
    parser.add_argument('--warp-k', type=int, default=64)
    parser.add_argument('--stages', type=int, default=3)
    
    args = parser.parse_args()
    
    # 设置输出路径
    if args.output is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output = PROJECT_ROOT / "outputs" / f"benchmark_results_{timestamp}.csv"
    
    args.output.parent.mkdir(parents=True, exist_ok=True)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        print("Error: CUDA device not available!")
        sys.exit(1)
    
    print("="*80)
    print("CUTLASS Conv2d Performance Benchmark")
    print("="*80)
    print(f"Device: {torch.cuda.get_device_name(device)}")
    print(f"CUDA Version: {torch.version.cuda}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Warmup Iterations: {args.warmup}")
    print(f"Benchmark Iterations: {args.iterations}")
    print(f"Output: {args.output}")
    print("="*80 + "\n")
    
    # 生成参数网格
    param_grid = generate_param_grid(args)
    print(f"Testing {len(param_grid)} parameter configurations")
    print(f"Across {len(RESNET9_CONV_CONFIGS)} ResNet9 layers")
    print(f"Total benchmarks: {len(param_grid) * len(RESNET9_CONV_CONFIGS)}\n")
    
    # 运行 benchmark
    results = []
    total_benchmarks = len(param_grid) * len(RESNET9_CONV_CONFIGS)
    
    with tqdm(total=total_benchmarks, desc="Benchmarking") as pbar:
        for conv_config in RESNET9_CONV_CONFIGS:
            for params in param_grid:
                try:
                    result = benchmark_conv_config(
                        conv_config,
                        params,
                        args.batch_size,
                        device,
                        args.warmup,
                        args.iterations
                    )
                    results.append(result)
                    
                    # 更新进度条显示
                    pbar.set_postfix({
                        'layer': conv_config[7],
                        'config': f"T{params['tile_m']}x{params['tile_n']}x{params['tile_k']}",
                        'speedup': f"{result.speedup_forward:.2f}x"
                    })
                except Exception as e:
                    print(f"\nError benchmarking {conv_config[7]} with {params}: {e}")
                
                pbar.update(1)
    
    # 保存结果
    save_results_to_csv(results, args.output)
    print(f"\nResults saved to: {args.output}")
    
    # 打印摘要
    print_summary(results)


if __name__ == "__main__":
    main()

