import base64
import io
import zlib
import numpy as np
import torch
import torch.nn as nn


class LeNet5(nn.Module):
    """LeNet-5 adapted for 28x28 MNIST arriving as flat 784-d vectors from River."""
    def __init__(self, n_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, padding=2),   # 28x28 -> 28x28
            nn.Tanh(),
            nn.AvgPool2d(kernel_size=2, stride=2),       # 28x28 -> 14x14
            nn.Conv2d(6, 16, kernel_size=5),             # 14x14 -> 10x10
            nn.Tanh(),
            nn.AvgPool2d(kernel_size=2, stride=2),       # 10x10 -> 5x5
        )
        self.classifier = nn.Sequential(
            nn.Linear(16 * 5 * 5, 120),
            nn.Tanh(),
            nn.Linear(120, 84),
            nn.Tanh(),
            nn.Linear(84, n_classes),
        )

    def forward(self, x):
        # River passes (batch_size, 784); reshape to (batch_size, 1, 28, 28)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = x.view(-1, 1, 28, 28)
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def encode_weights(state_dict: dict) -> str:
    buffer = io.BytesIO()
    cpu_state = {k: v.detach().cpu() for k, v in state_dict.items()}
    torch.save(cpu_state, buffer)
    compressed = zlib.compress(buffer.getvalue(), level=6)
    return base64.b64encode(compressed).decode("utf-8")


def decode_weights(encoded_str: str) -> dict:
    raw = zlib.decompress(base64.b64decode(encoded_str.encode("utf-8")))
    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)


def dirichlet_partition(labels: np.ndarray, num_clients: int = 3, alpha: float = 0.5, seed: int = 42):
    """
    Splits dataset indices across `num_clients` using a Dirichlet(alpha) distribution.
    Lower alpha (e.g., 0.1) = highly non-IID; higher alpha (e.g., 10.0) = near-IID.
    """
    rng = np.random.default_rng(seed)
    n_classes = len(np.unique(labels))
    client_indices = [[] for _ in range(num_clients)]

    for c in range(n_classes):
        idx_c = np.where(labels == c)[0]
        rng.shuffle(idx_c)
        proportions = rng.dirichlet(np.repeat(alpha, num_clients))
        splits = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
        for client_id, split in enumerate(np.split(idx_c, splits)):
            client_indices[client_id].extend(split.tolist())

    for cid in range(num_clients):
        rng.shuffle(client_indices[cid])
    return client_indices