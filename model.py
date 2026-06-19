import torch
import torch.nn as nn
import torch.nn.functional as F


class LULCCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(LULCCNN, self).__init__()

        # Convolution Block 1
        self.conv1 = nn.Conv2d(
            in_channels=13,
            out_channels=32,
            kernel_size=3,
            padding=1
        )
        self.bn1 = nn.BatchNorm2d(32)

        # Convolution Block 2
        self.conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            padding=1
        )
        self.bn2 = nn.BatchNorm2d(64)

        # Convolution Block 3
        self.conv3 = nn.Conv2d(
            in_channels=64,
            out_channels=128,
            kernel_size=3,
            padding=1
        )
        self.bn3 = nn.BatchNorm2d(128)

        # Pooling layer
        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )

        # Fully connected layers
        # Input size after 3 poolings:
        # 64x64 -> 32x32 -> 16x16 -> 8x8
        self.fc1 = nn.Linear(
            128 * 8 * 8,
            256
        )

        self.dropout = nn.Dropout(0.5)

        self.fc2 = nn.Linear(
            256,
            num_classes
        )

    def forward(self, x):
        # Conv Block 1
        x = self.pool(
            F.relu(self.bn1(self.conv1(x)))
        )

        # Conv Block 2
        x = self.pool(
            F.relu(self.bn2(self.conv2(x)))
        )

        # Conv Block 3
        x = self.pool(
            F.relu(self.bn3(self.conv3(x)))
        )

        # Flatten
        x = torch.flatten(x, start_dim=1)

        # Fully Connected
        x = F.relu(self.fc1(x))
        x = self.dropout(x)

        # Output layer
        x = self.fc2(x)

        return x


# Test model
if __name__ == "__main__":
    model = LULCCNN()
    print(model)

    sample = torch.randn(1, 13, 64, 64)
    output = model(sample)

    print("Output shape:", output.shape)
