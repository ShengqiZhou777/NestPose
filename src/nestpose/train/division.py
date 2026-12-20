"""Train the classifier on labeled mothers."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..data import sha256, write_json
from ..infer import save_model
from ..models import CanonDivEncoder, CanonDivHead
from ..phenotypes import mother_views
from .sampling import _rng, _tensor


def train_div(data, manifest, config, output, weights, device):

    rng = _rng(config)
    options = config.get("division", {})
    tiny = options.get("encoder", "vitl") == "tiny"
    seed = config.get("seed", 20261127)
    encoder = CanonDivEncoder(weights, tiny=tiny).to(device)
    hidden, min_area = options.get("hidden", 128), options.get("min_area", 50)
    head = CanonDivHead(encoder.channels, hidden).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=options.get("lr", 0.001))
    output = Path(output)
    checkpoint = output / "division.pt"
    encoder_digest = None if tiny else sha256(weights)
    opts = {
        "kind": "division",
        "tiny": tiny,
        "seed": seed,
        "hidden": hidden,
        "min_area": min_area,
        "encoder_sha256": encoder_digest,
    }

    def features(split):
        examples = []
        for row in data.split(split):
            labels = {
                int(key): int(value) for key, value in row.get("dividing", {}).items()
            }
            if not labels:
                continue
            if set(labels.values()) - {0, 1}:
                raise ValueError("CanonDiv labels must be 0 or 1")
            rgb, masks, _ = data.work(row, config)
            # RGB features and mother occupancy train the head. The extra ROI
            # probability channel is reserved for morphology-informed readers.
            probability = np.zeros(masks[0].shape, np.float32)
            for identity, crop in mother_views(
                masks[0], rgb, probability, min_area=min_area, selected=labels
            ):
                values = _tensor(crop[None], device)
                code = encoder(values[:, :3])[0].detach().cpu()
                examples.append((code, values[0, 3:4].detach().cpu(), labels[identity]))
        if not examples:
            raise ValueError(
                f"CanonDiv {split} needs explicit mother labels in metadata"
            )
        return examples

    def objective(examples):
        vectors, mothers, labels = zip(*examples, strict=True)
        logits = head(torch.stack(vectors).to(device), torch.stack(mothers).to(device))
        return F.binary_cross_entropy_with_logits(logits, logits.new_tensor(labels))

    train, val = features("train"), features("val")
    if {item[2] for item in train} != {0, 1}:
        raise ValueError("CanonDiv training requires both division classes")
    epochs, batch_size = options.get("epochs", 20), options.get("batch_size", 32)
    if min(epochs, batch_size) < 1:
        raise ValueError("CanonDiv epochs and batch size must be positive")
    best, records = float("inf"), []
    for epoch in range(epochs):
        order = rng.permutation(len(train))
        for start in range(0, len(order), batch_size):
            batch = [train[i] for i in order[start : start + batch_size]]
            optimizer.zero_grad(set_to_none=True)
            loss = objective(batch)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            total = sum(
                float(objective(val[start : start + batch_size]))
                * len(val[start : start + batch_size])
                for start in range(0, len(val), batch_size)
            )
        value = total / len(val)
        records.append({"epoch": epoch + 1, "val_bce": value})
        if value < best:
            best = value
            save_model(checkpoint, head, **opts)
    write_json(
        output / "division.json",
        {
            "checkpoint_sha256": sha256(checkpoint),
            "manifest_sha256": sha256(manifest),
            "encoder_sha256": encoder_digest,
            "train_mothers": len(train),
            "val_mothers": len(val),
            "history": records,
        },
    )
    return checkpoint
