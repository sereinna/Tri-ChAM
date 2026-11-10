"""Train Tri-ChAM and save its selected weights and preprocessing state."""

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from .data import read_data, vocabulary
from .features import DESCRIPTOR_NAMES, FeatureData, numerical_metadata
from .inference import probabilities
from .metrics import select_threshold
from .model import TriChAM


def train(data_path, checkpoint, device="cpu", esm_checkpoint=None):
    checkpoint = Path(checkpoint)
    if checkpoint.suffix != ".pt":
        raise ValueError("The model output must end in .pt")
    frame = read_data(data_path, require_labels=True)
    frame = frame.loc[frame.split.isin(["train", "validation"])].reset_index(drop=True)
    rows = {
        role: np.flatnonzero(frame.split.eq(role)) for role in ["train", "validation"]
    }
    for role, indices in rows.items():
        if len(indices) == 0 or set(frame.iloc[indices].label) != {0, 1}:
            raise ValueError(f"{role} must contain both label classes")
    print("Preparing molecular and frozen ESM features...", flush=True)
    data = FeatureData(frame, esm_checkpoint, device)
    statistics = data.standardize(rows["train"])
    metadata = numerical_metadata(data.x[rows["train"]])
    vocab = vocabulary()
    model = TriChAM(max(vocab.values()) + 1, metadata).to(device)
    parameters = list(model.named_parameters())
    groups = [
        dict(
            params=[
                p for n, p in parameters if n != "expert_query" and ".film." not in n
            ],
            lr=0.00015,
        ),
        dict(params=[p for n, p in parameters if n == "expert_query"], lr=0.015),
        dict(params=[p for n, p in parameters if ".film." in n], lr=0.0015),
    ]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=32, eta_min=1e-6
    )
    labels = frame.label.to_numpy(dtype=np.float32)
    training_labels = labels[rows["train"]]
    positive_weight = torch.tensor(
        float(np.sqrt((1 - training_labels).sum() / training_labels.sum())),
        device=device,
    )
    best_score, stale, best_state = -float("inf"), 0, None
    use_autocast = (
        torch.device(device).type == "cuda" and torch.cuda.is_bf16_supported()
    )
    for epoch in range(32):
        model.train()
        losses = []
        for selected, batch, values in data.batches(
            rows["train"], device, shuffle=True
        ):
            target = torch.as_tensor(labels[selected], device=device)
            optimizer.zero_grad(set_to_none=True)
            context = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if use_autocast
                else nullcontext()
            )
            with context:
                output = model(batch, values)
                main = F.binary_cross_entropy_with_logits(
                    output.logit.float(), target, pos_weight=positive_weight
                )
                auxiliary = torch.stack(
                    [
                        F.binary_cross_entropy_with_logits(
                            value.float(), target, pos_weight=positive_weight
                        )
                        for value in output.auxiliary.values()
                    ]
                ).mean()
                loss = main + 0.05 * auxiliary
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for n, p in parameters if ".film." not in n], 5.0
            )
            torch.nn.utils.clip_grad_norm_(
                [p for n, p in parameters if ".film." in n], 5.0
            )
            optimizer.step()
            losses.append(float(loss.detach()))
        validation = probabilities(model, data, rows["validation"], device)
        score = float(roc_auc_score(labels[rows["validation"]], validation))
        print(
            f"Epoch {epoch + 1}: loss={np.mean(losses):.6f}, validation ROC-AUC={score:.6f}",
            flush=True,
        )
        schedule.step()
        if score > best_score + 1e-4:
            best_score, stale = score, 0
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
        else:
            stale += 1
            if stale >= 10:
                break
    model.load_state_dict(best_state)
    validation = probabilities(model, data, rows["validation"], device)
    threshold = select_threshold(labels[rows["validation"]], validation)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            model_state=best_state,
            numerical_metadata=metadata,
            statistics=statistics,
            vocabulary=vocab,
            descriptor_names=list(DESCRIPTOR_NAMES),
            threshold=threshold,
        ),
        checkpoint,
    )
    print(f"Saved {checkpoint.name}", flush=True)
