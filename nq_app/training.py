"""Refit the selected token configuration without changing the shipped weights."""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from nq_app import ROOT, STATE
from nq_app.data import MANIFEST, digest, read_pairs
from nq_forecast import CLASSES, candle_features
from nq_forecast.token_model import (
    TokenEncoder,
    fit_cutoffs,
    load_token_model,
    tokenize,
)


def train(epochs=10, smoke=False):
    """Select the lowest validation loss and verify the restored checkpoint."""
    torch.set_num_threads(2)
    torch.manual_seed(42)
    data = read_pairs()
    train_idx, valid_idx = [
        np.flatnonzero(data["train"] == flag) for flag in (True, False)
    ]
    if smoke:
        train_idx, valid_idx, epochs = train_idx[:128], valid_idx[:64], 1
    features = candle_features(data["current"], False)
    cuts = fit_cutoffs(features[train_idx])
    ids = torch.from_numpy(tokenize(features, cuts))
    labels = torch.tensor(data["labels"], dtype=torch.long)
    run = json.loads((ROOT / "artifacts/project_5/run_summary.json").read_text())
    config = run["configurations"][run["best_token"]]
    model = TokenEncoder(**config)
    optim = torch.optim.Adam(model.parameters(), lr=0.001)
    rng = torch.Generator().manual_seed(42)
    best, best_epoch, history = float("inf"), 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        for order in torch.randperm(len(train_idx), generator=rng).split(64):
            batch = train_idx[order.numpy()]
            optim.zero_grad()
            loss = cross_entropy(model(ids[batch]), labels[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
        model.eval()
        with torch.inference_mode():
            logits = torch.cat([model(x) for x in ids[valid_idx].split(64)])
            score = cross_entropy(logits, labels[valid_idx]).item()
        if not np.isfinite(score):
            raise ValueError("Non-finite validation loss.")
        history.append(score)
        print(f"Epoch {epoch}: validation log loss {score:.5f}", flush=True)
        if score < best:
            best, best_epoch = score, epoch
            weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
            expected = logits.clone()
        elif epoch - best_epoch >= 3:
            break
    meta = dict(
        format_version=1,
        model_kind="candle_tokens",
        classes=CLASSES,
        configuration=config,
        cutoffs=cuts.tolist(),
        best_epoch=best_epoch,
        seed=42,
        source_sha256=MANIFEST["file"]["sha256"],
        validation_loss=history,
        training_pairs=len(train_idx),
        validation_pairs=len(valid_idx),
        smoke=smoke,
    )
    with tempfile.TemporaryDirectory(dir=STATE) as folder:
        path = Path(folder) / "model.pt"
        torch.save(dict(meta, state_dict=weights), path)
        restored, restored_cuts = load_token_model(path)
        with torch.inference_mode():
            inputs = torch.from_numpy(tokenize(features[valid_idx], restored_cuts))
            actual = torch.cat([restored(x) for x in inputs.split(64)])
            torch.testing.assert_close(actual, expected)
        meta["sha256"] = digest(path)
        name = "smoke" if smoke else "trained"
        path.replace(STATE / (meta["sha256"] + ".pt"))
        info = Path(folder) / "model.json"
        info.write_text(json.dumps(meta, indent=2))
        os.replace(info, STATE / (name + ".json"))
    print(f"Verified {name} checkpoint at epoch {best_epoch}.")
