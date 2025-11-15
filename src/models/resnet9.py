import torch
from torch import nn
from typing import Callable, Optional


def _default_norm(num_features: int) -> nn.Module:
    return nn.BatchNorm2d(num_features, eps=1e-5, momentum=0.1)


class ConvBnAct(nn.Sequential):
    """Helper block: Conv2d -> BatchNorm -> activation."""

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
            nn.Conv2d(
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


class ResidualBlock(nn.Module):
    """Two-layer residual block used in ResNet9."""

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
            ConvBnAct(
                channels,
                channels,
                kernel_size=3,
                stride=1,
                norm_layer=norm_layer,
                activation=activation,
            ),
            nn.Conv2d(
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


class ResNet9(nn.Module):
    """
    Compact ResNet suitable for small input resolutions (e.g., 32x32, 28x28).

    This variant follows the layout from fastai's ResNet9 reference with
    configurable base width and normalization layers.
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
            ConvBnAct(
                in_channels,
                c1,
                kernel_size=3,
                stride=1,
                norm_layer=norm_layer,
                activation=activation,
            ),
            ConvBnAct(
                c1,
                c2,
                kernel_size=3,
                stride=2,
                norm_layer=norm_layer,
                activation=activation,
            ),
        )

        self.residual1 = ResidualBlock(c2, norm_layer=norm_layer, activation=activation)

        self.stage2 = nn.Sequential(
            ConvBnAct(
                c2,
                c3,
                kernel_size=3,
                stride=2,
                norm_layer=norm_layer,
                activation=activation,
            ),
            ConvBnAct(
                c3,
                c4,
                kernel_size=3,
                stride=2,
                norm_layer=norm_layer,
                activation=activation,
            ),
        )

        self.residual2 = ResidualBlock(c4, norm_layer=norm_layer, activation=activation)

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
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)


__all__ = ["ResNet9"]

