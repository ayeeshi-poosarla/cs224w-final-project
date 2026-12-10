"""1D CNN and GRU for hormone windows, with masked losses and modality dropout.

Copied unchanged from our CS230 project (github.com/tanyabhatia/wearable-hormone-estimation, models/sequence_models.py),
except that the three training constants are set here instead of imported.

Adapted from the team's earlier code (Zhiyong Xia): same architecture
(CNN: two Conv1d layers, kernel 3, last-step and mean pooling; GRU: one layer, last hidden state; dropout before a
linear head), same masked MSE, same modality dropout (whole streams dropped, Fitbit kept if all would be dropped).
Changes: channel/hidden size, dropout and weight decay are settings; the head can output one value (regression)
or k class scores (classification).
"""
import numpy as np
import torch
from torch import nn

from types import SimpleNamespace

# training constants of the CS230 project (common/config.py there)
C = SimpleNamespace(PATIENCE=10, LEARNING_RATE=2e-3, BATCH_SIZE=128)

GROUP_NAMES = ["fitbit", "glucose", "diary"]       # days since period counts as diary (it comes from the flow diary)


def modality_groups(channels):
    """Channel indices of each stream, values and their observed flags together."""
    def group(f):
        f = f.removeprefix("observed_")
        if f.startswith("glucose"):
            return "glucose"
        if f.startswith("diary") or f == "days_since_period":
            return "diary"
        return "fitbit"
    return [np.array([i for i, c in enumerate(channels) if group(c) == g]) for g in GROUP_NAMES]


class SequenceModel(nn.Module):
    """1D CNN or GRU encoder over the days of the window, then dropout and a linear head."""
    def __init__(self, kind, n_channels, n_out, channels=24, hidden=24, dropout=0.2, **_):
        super().__init__()
        self.kind = kind
        if kind == "cnn":
            self.encoder = nn.Sequential(nn.Conv1d(n_channels, channels, 3, padding=1), nn.ReLU(),
                                         nn.Conv1d(channels, channels, 3, padding=1), nn.ReLU())
            size = 2 * channels
        else:
            self.encoder = nn.GRU(n_channels, hidden, batch_first=True)
            size = hidden
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(size, n_out))

    def forward(self, x):
        """x: [batch, days, channels] -> [batch, n_out]."""
        if self.kind == "cnn":
            z = self.encoder(x.transpose(1, 2))
            z = torch.cat((z[:, :, -1], z.mean(dim=2)), dim=1)
        else:
            _, h = self.encoder(x)
            z = h[-1]
        return self.head(z)


def loss_fn(kind, class_weights=None, loss="mse"):
    """masked loss for regression (NaN targets are skipped) or class-weighted cross-entropy for classification."""
    if kind == "regression" and loss == "l1":
        def masked_l1(pred, y):                       # absolute error: targets the median, matching MAE
            mask = torch.isfinite(y)
            return ((pred[:, 0] - y.nan_to_num()).abs() * mask).sum() / mask.sum().clamp_min(1)
        return masked_l1
    if kind == "regression":
        def masked_mse(pred, y):
            mask = torch.isfinite(y)
            return ((pred[:, 0] - y.nan_to_num()) ** 2 * mask).sum() / mask.sum().clamp_min(1)
        return masked_mse
    ce = nn.CrossEntropyLoss(weight=class_weights)
    return lambda pred, y: ce(pred, y.long())


def fit(x, y, arch, task_kind, n_out, settings, groups, seed, max_epochs, validation=None, md_p=0.0,
        class_weights=None, history=None, patience=None, loss="mse"):
    """Train one model. With `validation`=(x_val, y_val), stops early and returns the best epoch.
    Returns (model, best_epoch, best_validation_loss).
    history: optional list; one dict per epoch is appended with the training loss (mean over batches, as trained,
    with modality dropout) and the validation loss, for loss curves. patience: overrides config.PATIENCE."""
    patience = C.PATIENCE if patience is None else patience
    torch.manual_seed(seed)
    model = SequenceModel(arch, x.shape[-1], n_out, **settings)
    opt = torch.optim.Adam(model.parameters(), lr=C.LEARNING_RATE, weight_decay=settings.get("weight_decay", 0.0))
    lf = loss_fn(task_kind, class_weights, loss)
    xt, yt = torch.from_numpy(x), torch.tensor(y, dtype=torch.float32)
    if validation is not None:
        assert len(validation[0]) > 0, "empty validation set: early stopping would never trigger"
        xv, yv = torch.from_numpy(validation[0]), torch.tensor(validation[1], dtype=torch.float32)
    best, best_epoch = float("inf"), max_epochs
    for epoch in range(1, max_epochs + 1):
        model.train()
        batch_losses = []
        for idx in torch.randperm(len(xt)).split(C.BATCH_SIZE):
            batch = xt[idx].clone()
            # modality dropout: zero out whole streams at random for each example
            if md_p:
                keep = torch.rand((len(idx), len(groups))) >= md_p
                keep[~keep.any(dim=1), 0] = True                     # keep Fitbit if all would be dropped
                for j, g in enumerate(groups):
                    batch[:, :, g] *= keep[:, j, None, None]
            opt.zero_grad(set_to_none=True)
            loss = lf(model(batch), yt[idx])
            loss.backward()
            opt.step()
            batch_losses.append((loss.item(), len(idx)))
        score = np.nan
        if validation is not None:
            model.eval()
            with torch.no_grad():
                score = lf(model(xv), yv).item()
            if score < best - 1e-5:
                best, best_epoch = score, epoch
        if history is not None:
            history.append({"epoch": epoch, "train_loss": sum(l * n for l, n in batch_losses) / len(xt),
                            "validation_loss": score})
        if validation is not None and epoch - best_epoch >= patience:
            break
    model.eval()
    return model, best_epoch, best


def predict(model, x, task_kind):
    """predicted values and class probabilities (None for regression) for x."""
    with torch.no_grad():
        out = model(torch.from_numpy(x))
    if task_kind == "regression":
        return out[:, 0].numpy(), None
    prob = torch.softmax(out, dim=1).numpy()
    return prob.argmax(1).astype(float), prob
