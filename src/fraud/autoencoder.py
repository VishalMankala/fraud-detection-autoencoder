"""PyTorch autoencoder trained on normal transactions only.

It learns to compress and rebuild "normal" behaviour. A transaction it rebuilds badly
(high reconstruction error) is unusual, and therefore suspicious. No fraud labels are
needed to train it, which matters when labels arrive weeks late (chargebacks).
"""

from __future__ import annotations

import copy
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

log = logging.getLogger(__name__)


@dataclass
class AEConfig:
    input_dim: int
    hidden: tuple[int, ...] = (20, 10)
    bottleneck: int = 6
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 512
    epochs: int = 40
    patience: int = 5
    seed: int = 42


class _Net(nn.Module):
    def __init__(self, cfg: AEConfig):
        super().__init__()
        dims = [cfg.input_dim, *cfg.hidden, cfg.bottleneck]
        enc: list[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:], strict=True):
            enc += [nn.Linear(a, b), nn.ReLU()]
            if b != cfg.bottleneck:
                enc.append(nn.Dropout(cfg.dropout))
        dec: list[nn.Module] = []
        rev = dims[::-1]
        for i, (a, b) in enumerate(zip(rev[:-1], rev[1:], strict=True)):
            dec.append(nn.Linear(a, b))
            if i < len(rev) - 2:
                dec.append(nn.ReLU())
        self.encoder, self.decoder = nn.Sequential(*enc), nn.Sequential(*dec)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class AutoencoderDetector:
    name = "autoencoder"

    def __init__(self, cfg: AEConfig):
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        self.net = _Net(cfg)
        self.history: list[dict] = []

    def fit(self, X_normal: np.ndarray, X_val_normal: np.ndarray) -> AutoencoderDetector:
        """Train on normals; early-stop on validation normals' reconstruction loss."""
        torch.manual_seed(self.cfg.seed)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        loss_fn = nn.MSELoss()
        X = torch.from_numpy(X_normal)
        Xv = torch.from_numpy(X_val_normal)
        gen = torch.Generator().manual_seed(self.cfg.seed)

        best, best_state, bad_epochs = float("inf"), None, 0
        for epoch in range(1, self.cfg.epochs + 1):
            self.net.train()
            perm = torch.randperm(len(X), generator=gen)
            total = 0.0
            for i in range(0, len(X), self.cfg.batch_size):
                batch = X[perm[i:i + self.cfg.batch_size]]
                opt.zero_grad()
                loss = loss_fn(self.net(batch), batch)
                loss.backward()
                opt.step()
                total += loss.item() * len(batch)
            val = float(self._errors(Xv).mean())
            self.history.append({"epoch": epoch, "train_loss": total / len(X), "val_loss": val})
            if val < best - 1e-5:
                best, best_state, bad_epochs = val, copy.deepcopy(self.net.state_dict()), 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.cfg.patience:
                    log.info("early stopping at epoch %d (best val %.4f)", epoch, best)
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def _errors(self, X: torch.Tensor) -> np.ndarray:
        self.net.eval()
        out = []
        for i in range(0, len(X), 8192):
            batch = X[i:i + 8192]
            out.append(((self.net(batch) - batch) ** 2).mean(dim=1))
        return torch.cat(out).numpy()

    def score(self, X: np.ndarray) -> np.ndarray:
        """Per-transaction reconstruction error (higher = more anomalous)."""
        return self._errors(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)))

    @torch.no_grad()
    def feature_errors(self, X: np.ndarray) -> np.ndarray:
        """Per-feature squared error: which features the model could not explain."""
        self.net.eval()
        x = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        return ((self.net(x) - x) ** 2).numpy()

    def save(self, path: Path) -> None:
        torch.save({"config": asdict(self.cfg), "state_dict": self.net.state_dict(),
                    "history": self.history}, path)

    @classmethod
    def load(cls, path: Path) -> AutoencoderDetector:
        blob = torch.load(path, map_location="cpu", weights_only=False)
        cfg = blob["config"]
        cfg["hidden"] = tuple(cfg["hidden"])
        model = cls(AEConfig(**cfg))
        model.net.load_state_dict(blob["state_dict"])
        model.history = blob.get("history", [])
        model.net.eval()
        return model
