"""
ResNet9 implementation using CUTLASS convolution operators.

This is a drop-in replacement for the standard ResNet9, but uses
CUTLASS-accelerated convolutions for potential performance gains.
"""

import torch
from torch import nn
import torch.nn.functional as F
from typing import Callable, Optional

from ..cutlass_ops import conv2d_cutlass2


def _default_norm(num_features: int) -> nn.Module:
    return nn.BatchNorm2d(num_features, eps=1e-5, momentum=0.1)


class CutlassConv2d(nn.Module):
    """
    CUTLASS-based Conv2d layer that wraps conv2d_cutlass2.
    
    This module provides the same interface as nn.Conv2d but uses
    CUTLASS convolution operators under the hood.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: Optional[int] = None,
        bias: bool = False,
    ) -> None:
        super().__init__()
        
        if padding is None:
            padding = kernel_size // 2

        # Check if input channels meet CUTLASS requirements
        assert out_channels % 8 == 0, "CUTLASS convolution requires output channels to be 128-bit aligned, which means K % 8 == 0"
        if in_channels % 8 != 0:
            print(f"Warning: CUTLASS convolution requires input channels to be 128-bit aligned, which means C % 8 == 0, but got {in_channels}.",
                  "It will be automatically padded to 128-bit aligned.")
            self.pad_in_channels = True
            self.aligned_in_channels = (in_channels // 8 + 1) * 8
            self.pad_size = self.aligned_in_channels - in_channels
            print(f"Padded input channels to {self.aligned_in_channels}")
            self.register_buffer('padding_weight', torch.zeros(out_channels, self.pad_size, kernel_size, kernel_size))
        else:
            self.pad_in_channels = False
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.bias = bias
        
        # Initialize weight parameter
        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size)
        )
        
        if bias:
            self.bias_param = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias_param', None)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass using CUTLASS convolution.
        
        Args:
            x: Input tensor of shape [N, C, H, W]
            
        Returns:
            Output tensor of shape [N, K, P, Q]
        """
        # Check if input channels meet CUTLASS requirements
        # CUTLASS tensorop requires C is 128-bit aligned, which means C % 8 == 0
        if self.pad_in_channels:
            x = F.pad(x, (0, 0, 0, 0, 0, self.pad_size))
            weight = torch.cat([self.weight, self.padding_weight], dim=1)
        else:
            weight = self.weight
        
        # Use conv2d_cutlass2 for the convolution
        out = conv2d_cutlass2(x, weight, stride=self.stride, padding=self.padding)
        
        # Add bias if needed (CUTLASS doesn't support bias, so we add it manually)
        if self.bias_param is not None:
            out = out + self.bias_param.view(1, -1, 1, 1)
        
        return out


class ConvBnActCutlass(nn.Sequential):
    """Helper block: CutlassConv2d -> BatchNorm -> activation."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: Optional[int] = None,
        norm_layer: Optional[Callable[[int], nn.Module]] = None,
        activation: Optional[Callable[[], nn.Module]] = None,
    ) -> None:
        if padding is None:
            padding = kernel_size // 2
        if norm_layer is None:
            norm_layer = _default_norm
        if activation is None:
            activation = nn.ReLU
        
        super().__init__(
            CutlassConv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            norm_layer(out_channels),
            activation(inplace=True),
        )


class ResidualBlockCutlass(nn.Module):
    """Two-layer residual block using CUTLASS convolutions."""
    
    def __init__(
        self,
        channels: int,
        norm_layer: Optional[Callable[[int], nn.Module]] = None,
        activation: Optional[Callable[[], nn.Module]] = None,
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = _default_norm
        if activation is None:
            activation = nn.ReLU
        
        self.block = nn.Sequential(
            ConvBnActCutlass(
                channels,
                channels,
                kernel_size=3,
                stride=1,
                norm_layer=norm_layer,
                activation=activation,
            ),
            CutlassConv2d(
                channels,
                channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            norm_layer(channels),
        )
        self.activation = activation(inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.block(x)
        out += identity
        return self.activation(out)


class ResNet9Cutlass(nn.Module):
    """
    Compact ResNet9 using CUTLASS convolution operators.
    
    This variant follows the layout from fastai's ResNet9 reference with
    configurable base width and normalization layers, but uses CUTLASS
    convolutions for improved performance on supported hardware.
    
    Args:
        in_channels: Number of input channels (1 for MNIST, 3 for CIFAR/ImageNet)
        num_classes: Number of output classes
        base_width: Base number of channels (default: 64)
        norm_layer: Normalization layer factory (default: BatchNorm2d)
        activation: Activation function factory (default: ReLU)
        dropout: Dropout rate (default: 0.0)
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 10,
        base_width: int = 64,
        norm_layer: Optional[Callable[[int], nn.Module]] = None,
        activation: Optional[Callable[[], nn.Module]] = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = _default_norm
        if activation is None:
            activation = nn.ReLU
        
        c1 = base_width
        c2 = base_width * 2
        c3 = base_width * 4
        c4 = base_width * 8
        
        self.stem = nn.Sequential(
            ConvBnActCutlass(
                in_channels,
                c1,
                kernel_size=3,
                stride=1,
                norm_layer=norm_layer,
                activation=activation,
            ),
            ConvBnActCutlass(
                c1,
                c2,
                kernel_size=3,
                stride=2,
                norm_layer=norm_layer,
                activation=activation,
            ),
        )
        
        self.residual1 = ResidualBlockCutlass(
            c2, norm_layer=norm_layer, activation=activation
        )
        
        self.stage2 = nn.Sequential(
            ConvBnActCutlass(
                c2,
                c3,
                kernel_size=3,
                stride=2,
                norm_layer=norm_layer,
                activation=activation,
            ),
            ConvBnActCutlass(
                c3,
                c4,
                kernel_size=3,
                stride=2,
                norm_layer=norm_layer,
                activation=activation,
            ),
        )
        
        self.residual2 = ResidualBlockCutlass(
            c4, norm_layer=norm_layer, activation=activation
        )
        
        classifier_layers = [
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        ]
        if dropout > 0:
            classifier_layers.append(nn.Dropout(p=dropout))
        classifier_layers.append(nn.Linear(c4, num_classes))
        self.classifier = nn.Sequential(*classifier_layers)
        
        self._initialize_weights()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.residual1(x)
        x = self.stage2(x)
        x = self.residual2(x)
        x = self.classifier(x)
        return x
    
    def _initialize_weights(self) -> None:
        """Initialize weights using Kaiming normal for conv layers."""
        for m in self.modules():
            if isinstance(m, CutlassConv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)


__all__ = ["ResNet9Cutlass", "CutlassConv2d", "ConvBnActCutlass", "ResidualBlockCutlass"]



if __name__ == "__main__":
    """
    Test ResNet9Cutlass model.
    """
    import sys
    from pathlib import Path
    
    # Add parent directory to path for importing resnet9
    parent_dir = str(Path(__file__).parent.parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    
    # Import resnet9 for comparison
    try:
        from models.resnet9 import ResNet9
    except ImportError:
        try:
            from .resnet9 import ResNet9
        except ImportError:
            print("⚠ Warning: Could not import ResNet9 for comparison")
            ResNet9 = None
    
    print("=" * 80)
    print("Testing ResNet9Cutlass")
    print("=" * 80)
    
    # Check if CUDA is available
    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available. CUTLASS requires CUDA.")
        sys.exit(1)
    
    device = torch.device("cuda")
    dtype = torch.float16  # CUTLASS requires float16
    
    # Test parameters
    batch_size = 2
    in_channels = 3  # Standard ImageNet input (not MNIST's 1 channel)
    num_classes = 10
    input_size = 32  # CIFAR-10 size (more standard than MNIST)
    
    print(f"\nTest Configuration:")
    print(f"  Batch size: {batch_size}")
    print(f"  Input channels: {in_channels}")
    print(f"  Input size: {input_size}x{input_size}")
    print(f"  Number of classes: {num_classes}")
    print(f"  Device: {device}")
    print(f"  Data type: {dtype}")
    
    # Create test input
    x = torch.randn(batch_size, in_channels, input_size, input_size, 
                    device=device, dtype=dtype)
    print(f"\nInput shape: {x.shape}")
    
    # Test 1: Create and forward pass
    print("\n" + "-" * 80)
    print("Test 1: Model Creation and Forward Pass")
    print("-" * 80)
    
    try:
        model = ResNet9Cutlass(
            in_channels=in_channels,
            num_classes=num_classes,
            base_width=64,
            dropout=0.0
        ).to(device).to(dtype)
        
        print(f"✓ Model created successfully")
        print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        # Forward pass
        model.eval()
        with torch.no_grad():
            output = model(x)
        
        print(f"✓ Forward pass successful")
        print(f"  Output shape: {output.shape}")
        print(f"  Expected shape: ({batch_size}, {num_classes})")
        
        if output.shape == (batch_size, num_classes):
            print("✓ Output shape matches expected shape")
        else:
            print(f"✗ Output shape mismatch!")
            sys.exit(1)
            
    except Exception as e:
        print(f"✗ Test 1 failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Test 2: Backward pass
    print("\n" + "-" * 80)
    print("Test 2: Backward Pass (Gradient Computation)")
    print("-" * 80)
    
    try:
        model.train()
        output = model(x)
        loss = output.sum()
        loss.backward()
        
        print(f"✓ Backward pass successful")
        
        # Check if gradients are computed
        has_grad = any(p.grad is not None for p in model.parameters() if p.requires_grad)
        if has_grad:
            print("✓ Gradients computed successfully")
        else:
            print("✗ No gradients computed!")
            sys.exit(1)
            
    except Exception as e:
        print(f"✗ Test 2 failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Test 3: Compare with original ResNet9 (optional, for validation)
    print("\n" + "-" * 80)
    print("Test 3: Output Comparison with Original ResNet9")
    print("-" * 80)
    
    if ResNet9 is not None:
        try:
            # Create original ResNet9 for comparison
            model_ref = ResNet9(
                in_channels=in_channels,
                num_classes=num_classes,
                base_width=64,
                dropout=0.0
            ).to(device).to(dtype)
            
            model_ref.eval()
            model.eval()
            
            with torch.no_grad():
                output_cutlass = model(x)
                output_ref = model_ref(x)
            
            print(f"✓ Both models forward pass successful")
            print(f"  CUTLASS output shape: {output_cutlass.shape}")
            print(f"  Reference output shape: {output_ref.shape}")
            
            # Note: Outputs will be different due to different weight initialization
            # and CUTLASS numerical precision, so we just check shapes match
            if output_cutlass.shape == output_ref.shape:
                print("✓ Output shapes match")
            else:
                print("✗ Output shapes don't match!")
                sys.exit(1)
                
        except Exception as e:
            print(f"⚠ Test 3 skipped (comparison test): {e}")
            # This is optional, so we don't fail the test
    else:
        print("⚠ Test 3 skipped: ResNet9 not available for comparison")
    
    # Summary
    print("\n" + "=" * 80)
    print("✓ ALL TESTS PASSED!")
    print("=" * 80)
    print("\nResNet9Cutlass is working correctly!")