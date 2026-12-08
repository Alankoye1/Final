"""Train and evaluate everything on the multi-dataset. Run from the Final folder:

    python scripts/train_all.py            (GPU is used if available)

Outputs
    models/gnn.pt                     trained graph neural network
    models/baseline_*.joblib          trained baseline models (summary features)
    reports/*.csv / *.json            all numbers used in the notebook and the app
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from timetabling.generate import generate_all
from timetabling.gnn import predict, save_model
from timetabling.loaders import load_all
from timetabling.train import (TEST_INSTANCES, add_validation, baseline_table, binary_metrics, build_samples,
                               save_json, train_gnn)

SEARCH = [  # small hyper-parameter search on half of the training data, chosen on the validation split
    {"hidden": 64, "layers": 3, "lr": 1e-3},
    {"hidden": 128, "layers": 4, "lr": 1e-3},
    {"hidden": 64, "layers": 3, "lr": 3e-3},
]
SEARCH_EPOCHS, FINAL_EPOCHS, BUDGET = 5, 15, 40_000

if __name__ == "__main__":
    t_start = time.time()
    (ROOT / "models").mkdir(exist_ok=True)
    rep = ROOT / "reports"
    rep.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    insts, sols = load_all(ROOT / "data")
    data = generate_all(insts, sols, ROOT / "data" / "generated" / "graphs")
    df, samples = build_samples(insts, data)
    df = add_validation(df)
    df.to_csv(rep / "dataset_index.csv", index=False)
    print(df.groupby(["dataset", "split"]).size().unstack(), "\nvalid share:", 1 - df["label"].mean())

    # ---------------- baselines on summary features
    print("\nBaselines ...")
    fpath = rep / "baseline_features.csv"
    X = pd.read_csv(fpath) if fpath.exists() and len(pd.read_csv(fpath)) == len(df) else baseline_table(insts, data, df)
    X.to_csv(fpath, index=False)
    y = df["label"].values
    tr, va, te = (df["split"] == s for s in ["train", "val", "test"])
    trv = tr | va
    baselines = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
        "Random Forest": RandomForestClassifier(n_estimators=400, random_state=0, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=0),
    }
    results, probs = [], {}
    for name, m in baselines.items():
        m.fit(X[trv], y[trv])
        p = m.predict_proba(X[te])[:, 1]
        probs[name] = p
        results.append({"model": name, **binary_metrics(y[te], p)})
        joblib.dump(m, ROOT / "models" / f"baseline_{name.split()[0].lower()}.joblib")
        print(f"  {name}: AUC {results[-1]['ROC AUC']:.3f}")

    # ---------------- GNN: hyper-parameter search, then final training
    print("\nGNN hyper-parameter search ...")
    search_rows = []
    for cfg in SEARCH:
        _, hist = train_gnn(samples, df, device, hidden=cfg["hidden"], layers=cfg["layers"], lr=cfg["lr"],
                            epochs=SEARCH_EPOCHS, budget=BUDGET, verbose=False, train_frac=0.5)
        search_rows.append({**cfg, "best val AUC": hist["val_auc"].max(), "seconds": hist["seconds"].sum()})
        print("  ", search_rows[-1], flush=True)
    search = pd.DataFrame(search_rows)
    search.to_csv(rep / "gnn_search.csv", index=False)
    best = search.sort_values("best val AUC", ascending=False).iloc[0]
    print("\nFinal GNN:", dict(best))
    model, hist = train_gnn(samples, df, device, hidden=int(best["hidden"]), layers=int(best["layers"]),
                            lr=float(best["lr"]), epochs=FINAL_EPOCHS, budget=BUDGET)
    hist.to_csv(rep / "gnn_history.csv", index=False)
    save_model(model, ROOT / "models" / "gnn.pt", {"val_auc": float(hist["val_auc"].max()),
                                                    "test_instances": TEST_INSTANCES})

    # ---------------- test evaluation
    test_idx = np.where(te)[0]
    gp, nps = predict(model, [samples[i] for i in test_idx], device)
    probs["GNN"] = gp
    results.append({"model": "GNN (ours)", **binary_metrics(y[te], gp)})
    pd.DataFrame(results).to_csv(rep / "test_results.csv", index=False)

    node_y = np.concatenate([samples[i][3] for i in test_idx])
    node_p = np.concatenate(nps)
    node_metrics = {"node ROC AUC": roc_auc_score(node_y, node_p),
                    "node recall@0.5": float(((node_p >= 0.5) & (node_y == 1)).sum() / max(node_y.sum(), 1)),
                    "node precision@0.5": float(((node_p >= 0.5) & (node_y == 1)).sum() / max((node_p >= 0.5).sum(), 1))}
    # did the GNN point at the right event? (top-1 node is in a violation, for broken timetables)
    hits = [s[3][np.argmax(p)] for s, p in zip([samples[i] for i in test_idx], nps) if s[4] == 1]
    node_metrics["top-1 event is truly in a violation"] = float(np.mean(hits))
    save_json(node_metrics, rep / "gnn_node_metrics.json")

    pred = df.loc[te, ["instance", "dataset", "sample", "events", "label", "total", "conflict", "room",
                       "unavailable", "room_unavailable", "k"]].copy()
    for name, p in probs.items():
        pred[f"p_{name}"] = p
    pred.to_csv(rep / "test_predictions.csv", index=False)
    print(pd.DataFrame(results).round(3).to_string(index=False))
    print(node_metrics)
    print(f"done in {(time.time() - t_start) / 60:.1f} min")
