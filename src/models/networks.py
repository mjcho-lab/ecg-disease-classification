"""Small 1D convolutional models that emit five independent logits."""

from torch import Tensor, nn

from src.data.ptbxl import LABELS, LEADS


def conv_block(in_channels: int, channels: int, kernel: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(in_channels, channels, kernel, stride=stride, padding=kernel // 2, bias=False),
        nn.BatchNorm1d(channels),
        nn.ReLU(inplace=True),
    )


class CNN(nn.Module):
    """Three temporal convolutional stages followed by global average pooling."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            conv_block(len(LEADS), 16, 15, stride=4),
            nn.MaxPool1d(2),
            conv_block(16, 32, 9),
            nn.MaxPool1d(2),
            conv_block(32, 64, 7),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(1),
            nn.Linear(64, len(LABELS)),
        )

    def forward(self, signal: Tensor) -> Tensor:
        return self.layers(signal)


class ResidualBlock(nn.Module):
    """Two convolutions and an identity or learned projection shortcut."""

    def __init__(self, in_channels: int, channels: int, stride: int = 1) -> None:
        super().__init__()
        self.residual = nn.Sequential(
            conv_block(in_channels, channels, 7, stride),
            nn.Conv1d(channels, channels, 7, padding=3, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.shortcut = (
            nn.Identity() if stride == 1 and in_channels == channels else nn.Sequential(
                nn.Conv1d(in_channels, channels, 1, stride=stride, bias=False),
                nn.BatchNorm1d(channels),
            )
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, signal: Tensor) -> Tensor:
        return self.activation(self.residual(signal) + self.shortcut(signal))


class ResNet(nn.Module):
    """Three residual stages with two blocks per stage."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            conv_block(len(LEADS), 16, 15, stride=4),
            nn.MaxPool1d(2),
            ResidualBlock(16, 16),
            ResidualBlock(16, 16),
            ResidualBlock(16, 32, stride=2),
            ResidualBlock(32, 32),
            ResidualBlock(32, 64, stride=2),
            ResidualBlock(64, 64),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(1),
            nn.Linear(64, len(LABELS)),
        )

    def forward(self, signal: Tensor) -> Tensor:
        return self.layers(signal)


NETWORKS = {"cnn": CNN, "resnet": ResNet}
