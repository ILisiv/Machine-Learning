import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader


def train_epochs(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    epochs: int = 5,
    lr: float = 1e-3,
    mask_fn=None,
):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            if mask_fn is not None:
                mask_fn()


def apply_unstructured_pruning(model: nn.Module, amount: float, mode: str = "global"):
    layers = [
        (model.conv1, "weight"),
        (model.conv2, "weight"),
        (model.conv3, "weight"),
        (model.fc1, "weight"),
        (model.fc2, "weight"),
    ]
    if amount <= 0.0:
        return
    if mode == "global":
        prune.global_unstructured(layers, pruning_method=prune.L1Unstructured, amount=amount)
    elif mode == "layer":
        for module, name in layers:
            prune.l1_unstructured(module, name=name, amount=amount)
    else:
        raise ValueError(f"Unsupported pruning mode: {mode}")


def remove_prune_reparametrizations(model: nn.Module):
    for module in [model.conv1, model.conv2, model.conv3, model.fc1, model.fc2]:
        if prune.is_pruned(module):
            prune.remove(module, "weight")


def structured_prune_filters(model: nn.Module, drop_frac: float) -> nn.Module:
    """Remove whole conv filters by L2 norm for conv1, conv2, conv3 and adjust fc1."""
    m = copy.deepcopy(model).cpu()
    if drop_frac <= 0.0:
        return m

    def keep_indices_l2(weight_4d: torch.Tensor, frac: float):
        out_c = weight_4d.size(0)
        n_drop = min(int(round(out_c * frac)), out_c - 1)
        n_keep = out_c - n_drop
        norms = weight_4d.view(out_c, -1).norm(p=2, dim=1)
        return torch.argsort(norms, descending=True)[:n_keep].sort().values

    keep1 = keep_indices_l2(m.conv1.weight.data, drop_frac)
    new_c1 = len(keep1)
    m.conv1 = nn.Conv2d(1, new_c1, kernel_size=3, padding=1, bias=m.conv1.bias is not None)
    m.conv1.weight.data = model.conv1.weight.data[keep1].cpu().clone()
    if m.conv1.bias is not None:
        m.conv1.bias.data = model.conv1.bias.data[keep1].cpu().clone()

    keep2 = keep_indices_l2(m.conv2.weight.data, drop_frac)
    new_c2 = len(keep2)
    m.conv2 = nn.Conv2d(new_c1, new_c2, kernel_size=3, padding=1, bias=m.conv2.bias is not None)
    m.conv2.weight.data = model.conv2.weight.data[keep2][:, keep1].cpu().clone()
    if m.conv2.bias is not None:
        m.conv2.bias.data = model.conv2.bias.data[keep2].cpu().clone()

    keep3 = keep_indices_l2(m.conv3.weight.data, drop_frac)
    new_c3 = len(keep3)
    m.conv3 = nn.Conv2d(new_c2, new_c3, kernel_size=3, padding=1, bias=m.conv3.bias is not None)
    m.conv3.weight.data = model.conv3.weight.data[keep3][:, keep2].cpu().clone()
    if m.conv3.bias is not None:
        m.conv3.bias.data = model.conv3.bias.data[keep3].cpu().clone()

    c3_old = model.conv3.out_channels
    fc_dim = m.fc1.out_features
    old_fc1_w = model.fc1.weight.data.cpu()
    fc1_reshaped = old_fc1_w.view(fc_dim, c3_old, 3, 3)[:, keep3, :, :].contiguous()
    new_feat_dim = new_c3 * 3 * 3
    m.fc1 = nn.Linear(new_feat_dim, fc_dim, bias=m.fc1.bias is not None)
    m.fc1.weight.data = fc1_reshaped.view(fc_dim, new_feat_dim).clone()
    if m.fc1.bias is not None:
        m.fc1.bias.data = model.fc1.bias.data.cpu().clone()

    return m


def train_student(
    student: nn.Module,
    teacher: nn.Module | None,
    loader: DataLoader,
    device: torch.device,
    epochs: int = 8,
    lr: float = 1e-3,
    alpha: float = 0.5,
    temperature: float = 4.0,
):
    optimizer = torch.optim.Adam(student.parameters(), lr=lr)
    ce_loss_fn = nn.CrossEntropyLoss()
    if teacher is not None:
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    for _ in range(epochs):
        student.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            s_logits = student(x)
            ce = ce_loss_fn(s_logits, y)
            if teacher is None:
                loss = ce
            else:
                with torch.no_grad():
                    t_logits = teacher(x)
                kd = F.kl_div(
                    F.log_softmax(s_logits / temperature, dim=1),
                    F.softmax(t_logits / temperature, dim=1),
                    reduction="batchmean",
                )
                loss = alpha * ce + (1.0 - alpha) * (temperature ** 2) * kd
            loss.backward()
            optimizer.step()