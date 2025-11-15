#!/usr/bin/env python3
"""
Simple script to compare precision training results from metrics.json
"""

import json
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def read_metrics(metrics_path: Path) -> Dict:
    """Read metrics from JSON file."""
    with open(metrics_path, 'r') as f:
        data = json.load(f)
    return data


def print_comparison():
    """Print comparison table of different precision modes."""
    
    output_dirs = [
        ("FP32 Baseline", PROJECT_ROOT / "outputs/baseline"),
        ("Manual Mixed Precision", PROJECT_ROOT / "outputs/mixed_precision"),
        ("PyTorch AMP", PROJECT_ROOT / "outputs/pytorch_amp"),
    ]
    
    print("\n" + "="*100)
    print("PERFORMANCE COMPARISON: ResNet9 on MNIST")
    print("="*100)
    print(f"{'Configuration':<30} {'Best Acc (%)':<15} {'Avg Throughput':<25} {'Speedup':<15}")
    print("-"*100)
    
    results = []
    baseline_throughput = None
    
    for name, output_dir in output_dirs:
        metrics_path = output_dir / "metrics.json"
        
        if not metrics_path.exists():
            print(f"{name:<30} {'N/A':<15} {'N/A':<25} {'N/A':<15}")
            continue
        
        metrics = read_metrics(metrics_path)
        
        # Find best validation accuracy
        best_acc = max([epoch["eval"]["accuracy"] for epoch in metrics])
        
        # Calculate average throughput (samples/sec)
        throughputs = [epoch["train"]["samples_per_sec"] for epoch in metrics]
        avg_throughput = sum(throughputs) / len(throughputs)
        
        if "Baseline" in name:
            baseline_throughput = avg_throughput
        
        results.append({
            "name": name,
            "best_acc": best_acc * 100,
            "avg_throughput": avg_throughput,
        })
        
        # Format output
        acc_str = f"{best_acc * 100:.2f}"
        throughput_str = f"{avg_throughput:.1f} samples/sec"
        
        if baseline_throughput and "Baseline" not in name:
            speedup = avg_throughput / baseline_throughput
            speedup_str = f"{speedup:.2f}x"
        else:
            speedup_str = "1.00x (baseline)"
        
        print(f"{name:<30} {acc_str:<15} {throughput_str:<25} {speedup_str:<15}")
    
    print("="*100)
    
    # Additional analysis
    print("\n📊 Analysis:")
    print("-" * 100)
    
    if len(results) >= 2:
        baseline = results[0]
        
        for result in results[1:]:
            name = result["name"]
            acc_diff = result["best_acc"] - baseline["best_acc"]
            speedup = result["avg_throughput"] / baseline["avg_throughput"]
            
            print(f"\n{name} vs Baseline:")
            print(f"  • Accuracy: {result['best_acc']:.2f}% ({acc_diff:+.2f}%)")
            print(f"  • Throughput: {result['avg_throughput']:.1f} samples/sec ({speedup:.2f}x)")
            
            if speedup < 1.0:
                print(f"  ⚠️  Slower than baseline (likely due to small model/batch size)")
                print(f"      Mixed precision typically benefits large models with large batches")
    
    print("\n" + "="*100)
    print("\n💡 Key Takeaways:")
    print("  1. On small models (MNIST), FP16 overhead can exceed speedup benefits")
    print("  2. PyTorch AMP is well-optimized and typically faster than manual implementations")
    print("  3. Mixed precision shines on: large models, large batches, modern GPUs (Tensor Cores)")
    print("  4. For production: use PyTorch AMP (autocast) - it's easier and well-tested")
    print("  5. Manual implementation helps understand the internals and provides more control")
    print()


if __name__ == "__main__":
    print_comparison()

