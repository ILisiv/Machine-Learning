import torch.nn as nn
import torch.nn.functional as F


class OversizedCNN(nn.Module):
    """~1M parameter CNN for 28x28 Fashion-MNIST."""

    def __init__(self, c1: int = 96, c2: int = 192, c3: int = 256, fc_dim: int = 256, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c1, kernel_size=3, padding=1)     # 28x28
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1)    # 14x14 after pool
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, padding=1)    # 7x7 after pool
        self.pool = nn.MaxPool2d(2, 2)
        self.feat_dim = c3 * 3 * 3
        self.fc1 = nn.Linear(self.feat_dim, fc_dim)
        self.fc2 = nn.Linear(fc_dim, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = F.relu(self.pool(self.conv3(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class CompactStudentCNN(nn.Module):
    """~100k parameter student CNN for Fashion-MNIST."""

    def __init__(self, c1: int = 24, c2: int = 48, c3: int = 64, fc_dim: int = 96, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c1, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(c3 * 3 * 3, fc_dim)
        self.fc2 = nn.Linear(fc_dim, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = F.relu(self.pool(self.conv3(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_nonzero_params(model: nn.Module) -> int:
    return sum((p != 0).sum().item() for p in model.parameters())