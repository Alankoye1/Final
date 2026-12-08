"""Training and evaluation of the GNN and the baseline models on the multi-dataset."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score, roc_auc_score)

from .features import instance_features, timetable_features
from .gnn import (InstanceGraph, TimetableGNN, loss_fn, make_batch, node_budget_batches, predict,
                  save_model)

# Held-out instances (never used for training): about 20% of every dataset.
TEST_INSTANCES = {
    "ITC-2007": ["comp16", "comp17", "comp18", "comp19", "comp20", "comp21"],
    "Udine": ["DDS5", "DDS6", "test4", "Udine8", "Udine9"],
    "Toronto": ["pur-s-93", "ute-s-92", "yor-f-83"],
    "ITC-2019": ["pu-cs-fal07", "tg-spr18", "yach-fal17"],
}
TEST_SET = {n for v in TEST_INSTANCES.values() for n in v}


def build_samples(instances, data):
    """Flatten into a table (one row per timetable) + a list of GNN samples."""
    rows, samples = [], []
    for inst in instances:
        d = data[inst.name]
        if int(d["n_valid_bases"]) == 0:          # solver found no valid timetable: no valid examples
            print(f"skipping {inst.name}: no valid base timetable found")
            continue
        ig = InstanceGraph(inst)
        for s in range(len(d["k"])):
            c = d["counts"][s]
            rows.append({"instance": inst.name, "dataset": inst.dataset, "sample": s, "events": inst.n_events,
                         "conflict": c[0], "room": c[1], "unavailable": c[2], "room_unavailable": c[3],
                         "total": c[4], "label": int(c[4] > 0), "k": int(d["k"][s]),
                         "split": "test" if inst.name in TEST_SET else "train"})
            samples.append((ig, d["time"][s].astype(np.int64), d["room"][s].astype(np.int64),
                            d["bad"][s], float(c[4] > 0)))
    return pd.DataFrame(rows), samples


def add_validation(df, frac=0.15, seed=0):
    rng = np.random.default_rng(seed)
    tr = np.where(df["split"] == "train")[0]
    val = rng.choice(tr, int(frac * len(tr)), replace=False)
    df.loc[val, "split"] = "val"
    return df


from .gnn import sample_cost as cost_of


def binary_metrics(y, p, th=0.5):
    pred = (p >= th).astype(int)
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "F1": f1_score(y, pred), "ROC AUC": roc_auc_score(y, p)}


# ====================================================================== GNN
def train_gnn(samples, df, device, hidden=128, layers=4, dropout=0.1, lr=1e-3, epochs=20, budget=250_000,
              seed=0, verbose=True, train_frac=1.0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr = np.where(df["split"] == "train")[0]
    va = np.where(df["split"] == "val")[0]
    if train_frac < 1:                              # quick experiments on a subset
        tr = rng.choice(tr, int(train_frac * len(tr)), replace=False)
        va = rng.choice(va, int(train_frac * len(va)), replace=False)
    costs = np.array([cost_of(s) for s in samples])
    model = TimetableGNN(hidden, layers, dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best = (-1, None)
    history = []
    for ep in range(epochs):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for bidx in node_budget_batches(costs[tr], budget, rng):
            b = make_batch([samples[tr[i]] for i in bidx], device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(str(device) == "cuda")):
                gl, nl = model(b)
            loss, _, _ = loss_fn(gl.float(), nl.float(), b, edge_logit=model.last_edge_logit.float())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(bidx); n += len(bidx)
        sched.step()
        gp, _ = predict(model, [samples[i] for i in va], device)
        yv = df["label"].values[va]
        auc = roc_auc_score(yv, gp)
        f1 = f1_score(yv, gp >= 0.5)
        history.append({"epoch": ep + 1, "train_loss": tot / n, "val_auc": auc, "val_f1": f1,
                        "seconds": time.time() - t0})
        if verbose:
            print(f"  epoch {ep + 1:2d}  loss {tot / n:.4f}  val AUC {auc:.4f}  val F1 {f1:.4f}  ({time.time() - t0:.0f}s)",
                  flush=True)
        if auc > best[0]:
            best = (auc, {k: v.detach().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    return model, pd.DataFrame(history)


# ====================================================================== baselines
def baseline_table(instances, data, df):
    base = {inst.name: instance_features(inst) for inst in instances}
    by = {inst.name: inst for inst in instances}
    rows = []
    for inst_name, s in zip(df["instance"], df["sample"]):
        d = data[inst_name]
        rows.append(timetable_features(by[inst_name], d["time"][s], d["room"][s], base[inst_name]))
    return pd.DataFrame(rows)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=float))
