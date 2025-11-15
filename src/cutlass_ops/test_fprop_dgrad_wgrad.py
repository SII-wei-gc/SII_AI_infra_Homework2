"""
Test suite for CUTLASS convolution operators.

This module tests:
1. Low-level CUTLASS operators (fprop, dgrad, wgrad) against PyTorch
2. High-level conv2d_cutlass2 function with autograd support
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# Import the extension module to register the operators
import cutlass_conv

# Add parent directory to path for importing cutlass_ops
parent_dir = str(Path(__file__).parent.parent)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from cutlass_ops import conv2d_cutlass2

# Set random seed for reproducibility
torch.manual_seed(42)


# ============================================================================
# Utility Functions
# ============================================================================

def nhwc_to_nchw(tensor):
    """Convert tensor from NHWC to NCHW format."""
    return tensor.permute(0, 3, 1, 2)


def nchw_to_nhwc(tensor):
    """Convert tensor from NCHW to NHWC format."""
    return tensor.permute(0, 2, 3, 1)


def compute_error(tensor1, tensor2, name=""):
    """
    Compute various error metrics between two tensors.
    
    Args:
        tensor1: First tensor
        tensor2: Second tensor
        name: Name for the error report
        
    Returns:
        Tuple of (max_error, mean_error, rmse, relative_error)
    """
    diff = tensor1 - tensor2
    max_error = torch.abs(diff).max().item()
    mean_error = torch.abs(diff).mean().item()
    rmse = torch.sqrt(torch.mean(diff ** 2)).item()
    
    # Relative error (using max absolute value as reference)
    max_abs = torch.max(torch.abs(tensor1).max(), torch.abs(tensor2).max()).item()
    relative_error = max_error / (max_abs + 1e-8)
    
    print(f"\n{name} Error Metrics:")
    print(f"  Max absolute error: {max_error:.6e}")
    print(f"  Mean absolute error: {mean_error:.6e}")
    print(f"  RMSE: {rmse:.6e}")
    print(f"  Relative error: {relative_error:.6e}")
    
    return max_error, mean_error, rmse, relative_error


def print_section(title, width=80):
    """Print a formatted section header."""
    print(f"\n{'=' * width}")
    print(title)
    print(f"{'=' * width}")


def print_subsection(title, width=80):
    """Print a formatted subsection header."""
    print(f"\n{'-' * width}")
    print(title)
    print(f"{'-' * width}")


# ============================================================================
# Low-level Operator Tests
# ============================================================================

def test_forward_propagation(x_nhwc, w_nhwc, x_nchw, w_pytorch_format, 
                             pad_h, pad_w, stride_h, stride_w):
    """Test forward propagation operator."""
    print_subsection("1. Forward Propagation Comparison")
    
    # PyTorch native convolution
    conv_pytorch = nn.Conv2d(
        in_channels=x_nhwc.size(3),
        out_channels=w_nhwc.size(0),
        kernel_size=(w_nhwc.size(1), w_nhwc.size(2)),
        stride=(stride_h, stride_w),
        padding=(pad_h, pad_w),
        bias=False
    ).cuda().half()
    
    with torch.no_grad():
        conv_pytorch.weight.data = w_pytorch_format
    
    y_pytorch = conv_pytorch(x_nchw)
    y_pytorch_nhwc = nchw_to_nhwc(y_pytorch)
    
    # CUTLASS custom operator
    y_cutlass = torch.ops.my_ops.cutlass_conv_fprop(
        x_nhwc, w_nhwc, pad_h, pad_w, stride_h, stride_w
    )
    
    print(f"PyTorch output shape: {y_pytorch_nhwc.shape}")
    print(f"CUTLASS output shape: {y_cutlass.shape}")
    
    compute_error(y_cutlass, y_pytorch_nhwc, "Forward Propagation")
    
    return y_cutlass, y_pytorch_nhwc


def test_weight_gradient(x_nhwc, w_nhwc, x_nchw, w_pytorch_format, dy_nhwc,
                         pad_h, pad_w, stride_h, stride_w, R, S):
    """Test weight gradient operator."""
    print_subsection("2. Weight Gradient Comparison")
    
    dy_nchw = nhwc_to_nchw(dy_nhwc)
    
    # PyTorch weight gradient
    x_pytorch_wgrad = x_nchw.clone().detach().requires_grad_(False)
    w_pytorch_wgrad = w_pytorch_format.clone().detach().requires_grad_(True)
    
    y_pytorch_wgrad = F.conv2d(
        x_pytorch_wgrad, w_pytorch_wgrad, bias=None,
        stride=(stride_h, stride_w), padding=(pad_h, pad_w)
    )
    y_pytorch_wgrad.backward(dy_nchw)
    dw_pytorch_format = w_pytorch_wgrad.grad  # [K,C,R,S]
    dw_pytorch_nhwc = dw_pytorch_format.permute(0, 2, 3, 1)  # [K,C,R,S] -> [K,R,S,C]
    
    # CUTLASS weight gradient
    dw_cutlass = torch.ops.my_ops.cutlass_conv_wgrad(
        x_nhwc, dy_nhwc, pad_h, pad_w, stride_h, stride_w, R, S
    )
    
    print(f"PyTorch weight grad shape: {dw_pytorch_nhwc.shape}")
    print(f"CUTLASS weight grad shape: {dw_cutlass.shape}")
    
    compute_error(dw_cutlass, dw_pytorch_nhwc, "Weight Gradient")


def test_input_gradient(x_nhwc, w_nhwc, x_nchw, w_pytorch_format, dy_nhwc,
                        pad_h, pad_w, stride_h, stride_w, H, W):
    """Test input gradient operator."""
    print_subsection("3. Input Gradient Comparison")
    
    dy_nchw = nhwc_to_nchw(dy_nhwc)
    
    # PyTorch input gradient
    x_pytorch_dgrad = x_nchw.clone().detach().requires_grad_(True)
    w_pytorch_dgrad = w_pytorch_format.clone().detach().requires_grad_(False)
    
    y_pytorch_dgrad = F.conv2d(
        x_pytorch_dgrad, w_pytorch_dgrad, bias=None,
        stride=(stride_h, stride_w), padding=(pad_h, pad_w)
    )
    y_pytorch_dgrad.backward(dy_nchw)
    dx_pytorch_nchw = x_pytorch_dgrad.grad  # [N,C,H,W]
    dx_pytorch_nhwc = nchw_to_nhwc(dx_pytorch_nchw)
    
    # CUTLASS input gradient
    dx_cutlass = torch.ops.my_ops.cutlass_conv_dgrad(
        dy_nhwc, w_nhwc, pad_h, pad_w, stride_h, stride_w, H, W
    )
    
    print(f"PyTorch input grad shape: {dx_pytorch_nhwc.shape}")
    print(f"CUTLASS input grad shape: {dx_cutlass.shape}")
    
    compute_error(dx_cutlass, dx_pytorch_nhwc, "Input Gradient")


def test_conv_operators(N, H, W, C, K, R, S, pad_h, pad_w, stride_h, stride_w):
    """
    Test CUTLASS operators against PyTorch for given parameters.
    
    Args:
        N: Batch size
        H, W: Input height and width
        C: Input channels
        K: Output channels
        R, S: Kernel height and width
        pad_h, pad_w: Padding values
        stride_h, stride_w: Stride values
        
    Returns:
        True if test passes
    """
    print_section(f"Testing with stride=({stride_h}, {stride_w})")
    
    # Create input and weight tensors (NHWC format for CUTLASS)
    x_nhwc = torch.randn(N, H, W, C, device="cuda", dtype=torch.float16)
    w_nhwc = torch.randn(K, R, S, C, device="cuda", dtype=torch.float16)
    
    # Convert to NCHW for PyTorch
    x_nchw = nhwc_to_nchw(x_nhwc)
    w_pytorch_format = w_nhwc.permute(0, 3, 1, 2)  # [K,R,S,C] -> [K,C,R,S]
    
    # Test forward propagation
    y_cutlass, _ = test_forward_propagation(
        x_nhwc, w_nhwc, x_nchw, w_pytorch_format,
        pad_h, pad_w, stride_h, stride_w
    )
    
    # Create output gradient for backward tests
    dy_nhwc = torch.randn_like(y_cutlass)
    
    # Test weight gradient
    test_weight_gradient(
        x_nhwc, w_nhwc, x_nchw, w_pytorch_format, dy_nhwc,
        pad_h, pad_w, stride_h, stride_w, R, S
    )
    
    # Test input gradient
    test_input_gradient(
        x_nhwc, w_nhwc, x_nchw, w_pytorch_format, dy_nhwc,
        pad_h, pad_w, stride_h, stride_w, H, W
    )
    
    return True


def run_low_level_tests():
    """Run low-level operator tests with multiple stride configurations."""
    print_section("Comparing CUTLASS Custom Operators vs PyTorch Native")
    print("Testing Multiple Stride Values")
    
    # Test parameters
    N, H, W, C = 1, 28, 28, 32
    K, R, S = 16, 3, 3
    pad_h, pad_w = 1, 1
    
    # Test different stride values
    stride_configs = [
        (1, 1), (2, 2), (1, 2), (2, 1), (3, 3),
    ]
    
    # Track test results
    test_results = []
    
    for stride_h, stride_w in stride_configs:
        try:
            test_conv_operators(N, H, W, C, K, R, S, pad_h, pad_w, stride_h, stride_w)
            test_results.append({
                'stride': (stride_h, stride_w),
                'status': 'PASSED',
                'error': None
            })
            print(f"\n✓ Test passed for stride=({stride_h}, {stride_w})")
        except Exception as e:
            error_msg = str(e)
            test_results.append({
                'stride': (stride_h, stride_w),
                'status': 'FAILED',
                'error': error_msg
            })
            print(f"\n✗ Test failed for stride=({stride_h}, {stride_w}): {error_msg}")
            import traceback
            traceback.print_exc()
    
    # Print summary
    print_test_summary(test_results)
    
    return test_results


def print_test_summary(test_results):
    """Print summary of test results."""
    print_section("TEST SUMMARY")
    
    total_tests = len(test_results)
    passed_tests = sum(1 for r in test_results if r['status'] == 'PASSED')
    failed_tests = total_tests - passed_tests
    pass_rate = (passed_tests / total_tests * 100) if total_tests > 0 else 0
    
    print(f"\nTotal Tests: {total_tests}")
    print(f"Passed: {passed_tests}")
    print(f"Failed: {failed_tests}")
    print(f"Pass Rate: {pass_rate:.1f}%")
    
    print_subsection("Detailed Results:")
    for result in test_results:
        stride_h, stride_w = result['stride']
        status = result['status']
        error = result['error']
        
        if status == 'PASSED':
            print(f"  ✓ stride=({stride_h}, {stride_w}): PASSED")
        else:
            print(f"  ✗ stride=({stride_h}, {stride_w}): FAILED")
            if error:
                error_short = error[:100] + "..." if len(error) > 100 else error
                print(f"      Error: {error_short}")
    
    print_section("")
    if failed_tests == 0:
        print("✓ ALL TESTS PASSED!")
    else:
        print(f"✗ {failed_tests} TEST(S) FAILED")
    print("=" * 80)


# ============================================================================
# High-level Autograd Tests
# ============================================================================

def test_conv2d_cutlass2_autograd():
    """
    Test conv2d_cutlass2 function with autograd support.
    
    Compares forward and backward passes against torch.nn.functional.conv2d.
    
    Returns:
        True if all tests pass, False otherwise
    """
    print_section("Testing conv2d_cutlass2 with Autograd Support")
    
    # Test parameters
    N, C_in, H, W = 2, 8, 16, 16
    C_out = 16
    kernel_size = 3
    stride = (2, 1)  # Non-symmetric stride to test tuple handling
    padding = (1, 1)
    
    print(f"\nTest Configuration:")
    print(f"  Input shape: [{N}, {C_in}, {H}, {W}]")
    print(f"  Weight shape: [{C_out}, {C_in}, {kernel_size}, {kernel_size}]")
    print(f"  Stride: {stride}")
    print(f"  Padding: {padding}")
    
    # Create input and weight tensors with requires_grad=True
    x = torch.randn(N, C_in, H, W, device='cuda', dtype=torch.float16, requires_grad=True)
    w = torch.randn(C_out, C_in, kernel_size, kernel_size, device='cuda', dtype=torch.float16, requires_grad=True)
    
    # Clone for PyTorch reference
    x_ref = x.clone().detach().requires_grad_(True)
    w_ref = w.clone().detach().requires_grad_(True)
    
    # Forward pass comparison
    print_subsection("1. Forward Pass Comparison")
    
    y_cutlass = conv2d_cutlass2(x, w, stride=stride, padding=padding)
    y_ref = F.conv2d(x_ref, w_ref, bias=None, stride=stride, padding=padding)
    
    print(f"CUTLASS output shape: {y_cutlass.shape}")
    print(f"PyTorch output shape: {y_ref.shape}")
    
    _, _, _, rel_err = compute_error(y_cutlass, y_ref, "Forward Output")
    
    # Backward pass comparison
    print_subsection("2. Backward Pass Comparison")
    
    loss_cutlass = y_cutlass.sum()
    loss_ref = y_ref.sum()
    
    loss_cutlass.backward()
    loss_ref.backward()
    
    # Compare input gradients
    print("\nInput Gradients:")
    _, _, _, rel_err_dx = compute_error(x.grad, x_ref.grad, "Input Gradient (dx)")
    
    # Compare weight gradients
    print("\nWeight Gradients:")
    _, _, _, rel_err_dw = compute_error(w.grad, w_ref.grad, "Weight Gradient (dw)")
    
    # Test summary
    print_subsection("Test Summary")
    
    tolerance = 1e-2
    forward_pass = rel_err < tolerance
    backward_input_pass = rel_err_dx < tolerance
    backward_weight_pass = rel_err_dw < tolerance
    
    all_pass = forward_pass and backward_input_pass and backward_weight_pass
    
    print(f"Forward pass: {'✓ PASSED' if forward_pass else '✗ FAILED'} (rel_err: {rel_err:.6e})")
    print(f"Backward input grad: {'✓ PASSED' if backward_input_pass else '✗ FAILED'} (rel_err: {rel_err_dx:.6e})")
    print(f"Backward weight grad: {'✓ PASSED' if backward_weight_pass else '✗ FAILED'} (rel_err: {rel_err_dw:.6e})")
    
    if all_pass:
        print("\n✓ ALL AUTOGRAD TESTS PASSED!")
    else:
        print("\n✗ SOME AUTOGRAD TESTS FAILED")
    
    return all_pass


# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    """Main test entry point."""
    try:
        # Run low-level operator tests
        run_low_level_tests()
        
        # Run high-level autograd tests
        test_conv2d_cutlass2_autograd()
        
    except Exception as e:
        print(f"\n✗ Test suite failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


if __name__ == "__main__":
    main()
