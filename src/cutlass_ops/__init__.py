import torch
import torch.nn.functional as F

# Import the extension module to register the operators
try:
    import cutlass_conv
except ImportError:
    raise ImportError(
        "cutlass_conv module not found. Please build the extension first using: "
        "cd src/cutlass_ops && pip install -e ."
    )


class Conv2dCutlassFunction(torch.autograd.Function):
    """
    Autograd Function for CUTLASS-based 2D convolution.
    
    This function wraps the CUTLASS convolution operators (fprop, dgrad, wgrad)
    to provide a PyTorch-compatible interface with automatic differentiation.
    """
    
    @staticmethod
    def forward(ctx, input, weight, stride=1, padding=0):
        """
        Forward pass of CUTLASS convolution.
        
        Args:
            ctx: Context object to save information for backward pass
            input: Input tensor of shape [N, C, H, W]
            weight: Weight tensor of shape [K, C, R, S]
            stride: Stride value (int or tuple of 2 ints), default 1
            padding: Padding value (int or tuple of 2 ints), default 0
            
        Returns:
            Output tensor of shape [N, K, P, Q]
        """
        # Parse stride and padding
        if isinstance(stride, int):
            stride_h = stride_w = stride
        elif isinstance(stride, (tuple, list)) and len(stride) == 2:
            stride_h, stride_w = stride
        else:
            raise ValueError(f"stride must be int or tuple of 2 ints, got {type(stride)}")
        
        if isinstance(padding, int):
            pad_h = pad_w = padding
        elif isinstance(padding, (tuple, list)) and len(padding) == 2:
            pad_h, pad_w = padding
        else:
            raise ValueError(f"padding must be int or tuple of 2 ints, got {type(padding)}")
        
        # Check inputs
        if not input.is_cuda:
            raise RuntimeError("input must be on CUDA")
        if not weight.is_cuda:
            raise RuntimeError("weight must be on CUDA")
        
        # Get input dimensions
        N, C, H, W = input.shape
        K, C_in, R, S = weight.shape
        
        if C != C_in:
            raise ValueError(f"Input channels mismatch: input has {C}, weight expects {C_in}")
        
        # Save original dtype for backward
        input_dtype = input.dtype
        weight_dtype = weight.dtype
        
        # Convert to float16 for CUTLASS operations (if not already)
        # CUTLASS operators expect float16
        input_fp16 = input.to(torch.float16).contiguous()
        weight_fp16 = weight.to(torch.float16).contiguous()
        
        # Convert from NCHW to NHWC for CUTLASS
        # input: [N, C, H, W] -> [N, H, W, C]
        x_nhwc = input_fp16.permute(0, 2, 3, 1).contiguous()
        # weight: [K, C, R, S] -> [K, R, S, C]
        w_nhwc = weight_fp16.permute(0, 2, 3, 1).contiguous()
        
        # Call CUTLASS forward propagation
        y_nhwc = torch.ops.my_ops.cutlass_conv_fprop(
            x_nhwc, w_nhwc,
            pad_h, pad_w,
            stride_h, stride_w
        )
        
        # Convert back from NHWC to NCHW
        # y_nhwc: [N, P, Q, K] -> [N, K, P, Q]
        y = y_nhwc.permute(0, 3, 1, 2).contiguous()
        
        # Convert back to original dtype if needed
        if input_dtype != torch.float16:
            y = y.to(input_dtype)
        
        # Save tensors and parameters for backward pass
        ctx.save_for_backward(x_nhwc, w_nhwc)
        ctx.stride_h = stride_h
        ctx.stride_w = stride_w
        ctx.pad_h = pad_h
        ctx.pad_w = pad_w
        ctx.H = H
        ctx.W = W
        ctx.R = R
        ctx.S = S
        ctx.input_dtype = input_dtype
        ctx.weight_dtype = weight_dtype
        
        return y
    
    @staticmethod
    def backward(ctx, grad_output):
        """
        Backward pass of CUTLASS convolution.
        
        Args:
            ctx: Context object with saved information from forward pass
            grad_output: Gradient of output tensor of shape [N, K, P, Q]
            
        Returns:
            Tuple of (grad_input, grad_weight, None, None)
        """
        # Retrieve saved tensors and parameters
        x_nhwc, w_nhwc = ctx.saved_tensors
        stride_h = ctx.stride_h
        stride_w = ctx.stride_w
        pad_h = ctx.pad_h
        pad_w = ctx.pad_w
        H = ctx.H
        W = ctx.W
        R = ctx.R
        S = ctx.S
        input_dtype = ctx.input_dtype
        weight_dtype = ctx.weight_dtype
        
        # Convert grad_output from NCHW to NHWC
        # grad_output: [N, K, P, Q] -> [N, P, Q, K]
        grad_output_fp16 = grad_output.to(torch.float16).contiguous()
        dy_nhwc = grad_output_fp16.permute(0, 2, 3, 1).contiguous()
        
        # Compute weight gradient using CUTLASS wgrad
        dw_nhwc = torch.ops.my_ops.cutlass_conv_wgrad(
            x_nhwc, dy_nhwc,
            pad_h, pad_w,
            stride_h, stride_w,
            R, S
        )
        
        # Compute input gradient using CUTLASS dgrad
        dx_nhwc = torch.ops.my_ops.cutlass_conv_dgrad(
            dy_nhwc, w_nhwc,
            pad_h, pad_w,
            stride_h, stride_w,
            H, W
        )
        
        # Convert gradients back from NHWC to NCHW / KCRS
        # dx_nhwc: [N, H, W, C] -> [N, C, H, W]
        grad_input = dx_nhwc.permute(0, 3, 1, 2).contiguous()
        # dw_nhwc: [K, R, S, C] -> [K, C, R, S]
        grad_weight = dw_nhwc.permute(0, 3, 1, 2).contiguous()
        
        # Convert back to original dtype if needed
        if input_dtype != torch.float16:
            grad_input = grad_input.to(input_dtype)
        if weight_dtype != torch.float16:
            grad_weight = grad_weight.to(weight_dtype)
        
        # Return gradients: (grad_input, grad_weight, None, None)
        # None values correspond to stride and padding (non-tensor arguments)
        return grad_input, grad_weight, None, None


def conv2d_cutlass2(input, weight, stride=1, padding=0):
    """
    CUTLASS-based 2D convolution with automatic differentiation support.
    
    This function provides a PyTorch-compatible interface to CUTLASS convolution
    operators, similar to torch.nn.functional.conv2d.
    
    Args:
        input: Input tensor of shape [N, C, H, W]
        weight: Weight tensor of shape [K, C, R, S]
        stride: Stride value (int or tuple of 2 ints), default 1
        padding: Padding value (int or tuple of 2 ints), default 0
        
    Returns:
        Output tensor of shape [N, K, P, Q]
        
    Example:
        >>> x = torch.randn(2, 8, 16, 16, device='cuda', dtype=torch.float16)
        >>> w = torch.randn(16, 8, 3, 3, device='cuda', dtype=torch.float16)
        >>> y = conv2d_cutlass2(x, w, stride=2, padding=1)
    """
    return Conv2dCutlassFunction.apply(input, weight, stride, padding)

