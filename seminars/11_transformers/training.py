"""One training loop and one full-catalog evaluator for the seminar."""

from copy import deepcopy
from pathlib import Path
from time import perf_counter

import torch
from tqdm.auto import tqdm


@torch.inference_mode()
def evaluate(score_fn, loader, device, k=10, show_progress=True):
    """One target/query: HR is also Recall; repeated tracks remain candidates.

    Slices describe observed interactions. Organic/recommended comparisons do
    not identify a causal effect of the previous recommendation policy.
    """
    groups = {name: [0, 0.0, 0.0]
              for name in ["all", "repeat", "novel", "organic", "recommended"]}
    for batch in tqdm(loader, desc="Evaluation", leave=False,
                      disable=not show_progress):
        history = batch["history"].to(device)
        target = batch["target"].to(device)
        organic = batch["is_organic"].to(device)
        scores = score_fn(history)
        if not 1 <= k < scores.size(1):
            raise ValueError("k must lie between 1 and the number of catalog items.")
        top = scores.topk(k, dim=1).indices
        matches = top == target[:, None]
        hit = matches.any(dim=1).float()
        discounts = torch.log2(torch.arange(k, device=target.device) + 2)
        ndcg = (matches / discounts).sum(dim=1)
        repeat = (history == target[:, None]).any(dim=1)
        masks = {"all": torch.ones_like(organic), "repeat": repeat,
                 "novel": ~repeat, "organic": organic, "recommended": ~organic}
        for name, mask in masks.items():
            groups[name][0] += int(mask.sum())
            groups[name][1] += float(hit[mask].sum())
            groups[name][2] += float(ndcg[mask].sum())
    return {
        name: {"n": n, f"HR@{k}": hits / n if n else None,
               f"NDCG@{k}": ndcg / n if n else None}
        for name, (n, hits, ndcg) in groups.items()
    }


def fit(model, train_loader, valid_loader, device, epochs=20, learning_rate=1e-3,
        patience=4, k=10, checkpoint_path=None, show_progress=True,
        beta2=0.98, weight_decay=0.0, warmup_steps=0,
        max_steps=None, min_steps=0, name=None):
    """Restore the best validation weights; max_steps overrides epochs.

    min_steps postpones early stopping, not validation or checkpoint selection.
    """
    if len(train_loader) == 0 or len(valid_loader.dataset) == 0:
        raise ValueError("Training and validation must both contain examples.")
    total_steps = max_steps if max_steps is not None else epochs * len(train_loader)
    if total_steps < 1 or not 0 <= min_steps <= total_steps:
        raise ValueError("Require a positive training budget and 0 <= min_steps <= total_steps.")
    epochs = (total_steps + len(train_loader) - 1) // len(train_loader)
    name = name or type(model).__name__
    model.to(device)
    if weight_decay:
        groups = [
            {"params": [p for p in model.parameters() if p.ndim > 1], "weight_decay": weight_decay},
            {"params": [p for p in model.parameters() if p.ndim <= 1], "weight_decay": 0.0},
        ]
        optimizer = torch.optim.AdamW(groups, lr=learning_rate, betas=(0.9, beta2))
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9, beta2))
    scheduler = None
    if warmup_steps:
        warmup_steps = min(warmup_steps, max(1, total_steps // 10))

        def lr_multiplier(step):
            if step < warmup_steps:
                return step / warmup_steps
            return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    best_ndcg, best_epoch, best_state = -1.0, 0, None
    optimizer_steps = 0
    history = []
    started = perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, total_targets = 0.0, 0
        batches = tqdm(train_loader, desc=f"{name} {epoch}/{epochs}",
                       leave=False, disable=not show_progress)
        for batch in batches:
            inputs = batch["input_ids"].to(device)
            targets = batch["targets"].to(device)
            optimizer.zero_grad(set_to_none=True)
            if "negatives" in batch:
                loss = model.loss(inputs, targets, batch["negatives"].to(device))
            else:
                loss = model.loss(inputs, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer_steps += 1
            if scheduler is not None:
                scheduler.step()
            count = int((targets > 0).sum())
            total_targets += count
            total_loss += float(loss.detach()) * count
            batches.set_postfix(loss=f"{total_loss / total_targets:.4f}")
            if optimizer_steps == total_steps:
                break

        model.eval()
        validation = evaluate(model.predict, valid_loader, device, k,
                              show_progress=show_progress)["all"]
        record = {
            "epoch": epoch,
            "train_loss": total_loss / total_targets,
            "supervised_positions": total_targets,
            "optimizer_steps": optimizer_steps,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "seconds": perf_counter() - started,
            **validation,
        }
        history.append(record)
        if show_progress:
            tqdm.write(f"{name} | epoch {epoch:02d} | "
                       f"loss {record['train_loss']:.4f} | "
                       f"val NDCG@{k} {record[f'NDCG@{k}']:.4f} | "
                       f"step {optimizer_steps}/{total_steps} | "
                       f"lr {record['learning_rate']:.2g} | "
                       f"{record['seconds']:.1f}s")
        if record[f"NDCG@{k}"] > best_ndcg:
            best_ndcg = record[f"NDCG@{k}"]
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            if checkpoint_path is not None:
                path = Path(checkpoint_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"state_dict": {name: value.cpu() for name, value in best_state.items()},
                            "best_epoch": best_epoch, "optimizer_steps": optimizer_steps,
                            "validation_ndcg": best_ndcg}, path)
        if optimizer_steps >= min_steps and epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return history
