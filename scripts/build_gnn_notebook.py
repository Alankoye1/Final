"""Write final_multidataset_gnn.ipynb (run from the Final folder: python scripts/build_gnn_notebook.py)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Timetable Conflict Prediction with a Graph Neural Network on Four Real Datasets

**Final project, part 2.** Part 1 (`timetable_final_itc2007.ipynb`) moved the Midterm to one real dataset (ITC-2007). This notebook scales up the whole project:

| | Midterm | Final part 1 | **Final part 2 (this notebook)** |
|---|---|---|---|
| Datasets | 1 invented problem | ITC-2007 (21 instances) | **ITC-2007 + Udine + Toronto + ITC-2019: 67 real instances** |
| Problem types | course timetabling | course timetabling | **course timetabling, university class timetabling, exam timetabling** |
| Largest instance | 20 lectures | 434 lectures | **2,419 exams / 1,144 classes with 3,759 time patterns** |
| Labelled timetables | 6,000 | 6,300 | **10,560** |
| Model | Logistic Regression, Random Forest | + HistGradientBoosting | **Graph neural network (PyTorch, trained on GPU)** + 3 baselines |
| Output | risk per timetable | risk per timetable | **risk per timetable AND which events clash** |
| Solver | backtracking | DSatur + min-conflicts | **one solver for all 4 problem types** (min-conflicts + TabuCol) |
| App | - | - | **Streamlit app** (`app.py`) |

**Main question (unchanged):** can a machine-learning model replace exact constraint checking? We now test it with a much stronger model on much more varied real data.

Code lives in the package `timetabling/` (loaders, checker, solver, generator, GNN, training). This notebook runs it and explains the results. Slow steps are switched off by default and their saved results are loaded instead.
""")

code(r"""
import sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import roc_curve, roc_auc_score

sys.path.insert(0, ".")
from timetabling.core import CONFLICT_TYPES, check, list_violations
from timetabling.loaders import load_all
from timetabling.solver import solve
from timetabling.generate import generate_all
from timetabling.train import TEST_INSTANCES, build_samples, add_validation
from timetabling.gnn import InstanceGraph, load_model, predict

RETRAIN = False          # True: run scripts/train_all.py logic again (about 30-60 min on an RTX 3060)
RUN_ALL_SOLVERS = False  # True: solve all 67 instances again (a few minutes)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
REP = Path("reports")
plt.rcParams["figure.dpi"] = 100
print("device:", DEVICE)
""")

md(r"""
## 1. Four real datasets

| Dataset | What | Instances | Source |
|---|---|---|---|
| **ITC-2007 Track 3** | curriculum-based course timetabling, University of Udine | 21 (`comp01`–`comp21`) | ITC-2007 (Di Gaspero, McCollum, Schaerf 2007) |
| **Udine / DDS / Test** | same problem type, more real Udine and other Italian instances (`.ectt` format with room restrictions) | 21 | CB-CTT benchmark collection, `potassco/teaspoon` repository |
| **Toronto** | real **exam** timetabling (Toronto, Carleton, York, Purdue, ... 1983–1993), uncapacitated | 13 | Carter, Laporte & Lee (1996), University of Nottingham mirror |
| **ITC-2019** | real university **class** timetabling: weeks, days, start times, room options, distributions | 12 | ITC-2019 (Müller, Rudová, Müllerová 2019), `ADDALemos/MPPTimetables` mirror, incl. 10 published solutions |

All four are converted to **one common format** (`timetabling/core.py`):
- **events**: lectures, classes or exams;
- **time patterns**: (weeks, days, start, length). ITC-2019 uses 5-minute slots over up to 20 weeks; the others use periods;
- **rooms** with capacities (Toronto exams have none);
- **conflict edges**: pairs of events that must not overlap (same teacher, same curriculum, shared students, `SameAttendees` / `NotOverlap` rules).

**Hard constraints** checked exactly: `conflict` (an edge overlaps), `room` (double booking), `unavailable` (forbidden time), `room_unavailable` (room closed / not allowed).
""")

code(r"""
instances, known_solutions = load_all("data")
INST = {i.name: i for i in instances}
summary = pd.DataFrame([i.summary() for i in instances]).set_index("instance")
display(summary.groupby("dataset").agg(instances=("events", "size"), events_total=("events", "sum"),
                                       events_max=("events", "max"), edges_max=("conflict edges", "max")))
display(summary)
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(15, 4))
colors = {"ITC-2007": "steelblue", "Udine": "seagreen", "Toronto": "darkorange", "ITC-2019": "indianred"}
for ds, g in summary.groupby("dataset"):
    ax[0].scatter(g["events"], g["conflict edges"], label=ds, color=colors[ds], s=40)
    ax[1].scatter(g["events"], g["times"], label=ds, color=colors[ds], s=40)
for a in ax:
    a.set_xscale("log"); a.set_yscale("log"); a.legend()
ax[0].set(title="Size: events vs. conflict edges", xlabel="events", ylabel="conflict edges")
ax[1].set(title="Events vs. number of distinct time patterns", xlabel="events", ylabel="time patterns")
plt.tight_layout(); plt.show()
""")

md(r"""
### Checking the checker with real competition solutions

The ITC-2019 mirror contains **published solutions** produced by real solvers. Our checker enforces a subset of the official hard rules (see limitations), so a correct official solution must give **0 violations**. This is an independent test of the loader and the checker.
""")

code(r"""
rows = []
for name, (t, r) in known_solutions.items():
    res = check(INST[name], t, r)
    rows.append({"instance": name, "classes": INST[name].n_events, **res,
                 "required rules not modelled": sum(INST[name].meta["ignored_required"].values())})
display(pd.DataFrame(rows))
assert all(r["total"] == 0 for r in rows)
print("All published ITC-2019 solutions pass the checker.")

# ... and a broken copy must fail: move one class onto the time and room of another
name = "mary-fal18"; t, r = (a.copy() for a in known_solutions[name])
t[1], r[1] = t[0], r[0]
print("Broken copy:", check(INST[name], t, r))
""")

md(r"""
## 2. One constraint solver for every problem type

- **Construction**: events with the fewest options and most conflicts first; each takes the cheapest (time, room) option. Cost of an option = overlapping neighbours + overlapping events in that room + closed room. Computed with one matrix product per event.
- **Repair**: min-conflicts with a tabu list: move a violating event to its best option.
- **Exams without rooms (Toronto)** are graph colouring: **TabuCol** (Hertz & de Werra 1987) with restarts.

The table shows how many valid base timetables the generator obtained per instance (published solutions count too). Only **DDS1** (900 lectures, 75 periods) was not solved within the time limit; it is left out of training.
""")

code(r"""
data = generate_all(instances, known_solutions, "data/generated/graphs")      # cached .npz files
bases = pd.DataFrame([{"instance": n, "dataset": INST[n].dataset, "valid bases": int(d["n_valid_bases"]),
                       "valid samples %": round(100 * float((d["counts"][:, 4] == 0).mean()), 1)}
                      for n, d in data.items()])
display(bases.groupby("dataset")[["valid bases", "valid samples %"]].agg(["min", "mean"]).round(1))

if RUN_ALL_SOLVERS:
    rows = []
    for inst in instances:
        t0 = time.time(); t, r, steps = solve(inst, seed=1)
        rows.append({"instance": inst.name, "dataset": inst.dataset, "violations": check(inst, t, r)["total"],
                     "seconds": round(time.time() - t0, 1)})
    display(pd.DataFrame(rows))
else:
    for name in ["comp07", "Udine1", "car-s-91", "pu-cs-fal07"]:
        t0 = time.time(); t, r, steps = solve(INST[name], seed=1)
        print(f"{name:12s} ({INST[name].dataset:8s}) violations: {check(INST[name], t, r)['total']}  {time.time() - t0:.1f}s")
""")

md(r"""
## 3. The labelled dataset

Same recipe as before, now for all four problem types (`timetabling/generate.py`):
1. start from a valid timetable (published solution or solver),
2. 40 random **safe moves** for variety,
3. inject `k` = 0..6 mistakes (conflict clash, room clash, forbidden time, random move),
4. label with the exact checker: valid/invalid **and which events are involved** (node labels for the GNN).

160 timetables per instance; 66 usable instances → **10,560 graphs**. Test instances (about 20% of every dataset) are never used for training or model selection.
""")

code(r"""
df, samples = build_samples(instances, data)
df = add_validation(df)
print(f"{len(df)} timetables | valid {1 - df.label.mean():.1%} | events per timetable: "
      f"{df.events.min()}-{df.events.max()} | total events {df.events.sum():,}")
display(df.groupby(["dataset", "split"]).size().unstack())
print("Held-out test instances:", TEST_INSTANCES)

fig, ax = plt.subplots(1, 2, figsize=(14, 3.8))
(df.groupby("dataset")[CONFLICT_TYPES].apply(lambda g: (g > 0).mean())).plot.bar(ax=ax[0])
ax[0].set(title="Share of timetables with each violation type", ylabel="fraction")
ax[1].hist(np.clip(df.total, 0, 20), bins=21, color="steelblue")
ax[1].set(title="Violations per timetable (clipped at 20)", xlabel="violations")
plt.tight_layout(); plt.show()
""")

md(r"""
## 4. The graph neural network

A timetable becomes a graph (`timetabling/gnn.py`):
- **nodes** = events, with 48 features: the assigned time pattern (20 week bits, 7 day bits, start, end, length), size, degree, share of allowed times, allowed days, room capacity ratio, dataset;
- **edges** = the instance's conflict edges (with shared-student weight) **plus** "same room" edges between events placed in the same room. Every edge carries the **relative time geometry** of its two events: do they share a day, do they share a week, the gap between the two time intervals, and both lengths.

The edge features are the *ingredients* of the overlap rule, not the answer. The model still has to learn three things: that a negative gap + shared day + shared week means overlap; that overlap only matters on conflict or same-room edges; and how to aggregate this over hundreds of neighbours.

**A failed first attempt (worth reporting).** The first version only had the raw time bits on the nodes and had to discover overlap itself. After 6 epochs its validation ROC AUC was **0.54**, about chance. A debugging test showed that gradient descent struggles to learn an exact-equality test such as "same start period" from raw numbers. Changing the *representation* to the interval gap fixed this: the same network then fitted the task within a few epochs. Lesson: for a GNN, the inductive bias in the graph design matters more than model size.

**Architecture:** input MLP → message-passing layers (message = MLP of both endpoints' states, raw time features and edge features; sum + max aggregation; residual + LayerNorm) → three heads:
- **edge head**: does this pair of events clash? It is trained with edge labels from the exact checker. Without this extra signal, training often stayed stuck at chance level for many epochs before it started to learn (validation AUC 0.51 after 5 epochs in one search run). With it, learning starts after 1–2 epochs.
- **node head**: is this event in a violation? Its score is the maximum of its own score and the scores of its edges (loss weighted ×10 for the rare positives).
- **graph head**: mean + max pooling + the highest event score → risk of the whole timetable.

**Training:** AdamW, cosine learning rate, mini-batches packed by graph size, bfloat16 mixed precision, gradient clipping. The best epoch is chosen on the validation split. A small hyper-parameter search over width, depth and learning rate comes first.

**Baselines:** Logistic Regression, Random Forest and HistGradientBoosting on 20 summary features (`timetabling/features.py`), which is the Midterm approach.
""")

code(r"""
if RETRAIN:
    import subprocess
    subprocess.run([sys.executable, "scripts/train_all.py"], check=True)

search = pd.read_csv(REP / "gnn_search.csv"); hist = pd.read_csv(REP / "gnn_history.csv")
print("Hyper-parameter search (validation AUC after a short run):"); display(search.round(4))
fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
ax[0].plot(hist.epoch, hist.train_loss, marker="o"); ax[0].set(title="Training loss", xlabel="epoch")
ax[1].plot(hist.epoch, hist.val_auc, marker="o", label="val ROC AUC")
ax[1].plot(hist.epoch, hist.val_f1, marker="o", label="val F1"); ax[1].legend(); ax[1].set(title="Validation", xlabel="epoch")
plt.tight_layout(); plt.show()
gnn, extra = load_model("models/gnn.pt", DEVICE)
print(f"GNN parameters: {sum(p.numel() for p in gnn.parameters()):,} | config: {gnn.config}")
""")

md(r"""
## 5. Results on held-out instances
""")

code(r"""
results = pd.read_csv(REP / "test_results.csv").set_index("model")
display(results.round(3))

pred = pd.read_csv(REP / "test_predictions.csv")
models_p = [c for c in pred.columns if c.startswith("p_")]
rows = []
for ds, g in pred.groupby("dataset"):
    rows.append({"dataset": ds, "timetables": len(g), **{c[2:]: roc_auc_score(g.label, g[c]) for c in models_p}})
print("ROC AUC per dataset:"); display(pd.DataFrame(rows).set_index("dataset").round(3))

fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
for c in models_p:
    fpr, tpr, _ = roc_curve(pred.label, pred[c]); ax[0].plot(fpr, tpr, label=f"{c[2:]} ({roc_auc_score(pred.label, pred[c]):.3f})")
ax[0].plot([0, 1], [0, 1], "k--"); ax[0].legend(); ax[0].set(title="ROC, all held-out instances", xlabel="FPR", ylabel="TPR")
pd.DataFrame(rows).set_index("dataset").plot.bar(ax=ax[1]); ax[1].set(title="ROC AUC per dataset", ylim=(0.4, 1.02))
ax[1].legend(fontsize=8, loc="lower right")
plt.tight_layout(); plt.show()

node = json.loads((REP / "gnn_node_metrics.json").read_text())
print("GNN event-level results:", {k: round(v, 3) for k, v in node.items()})
""")

md(r"""
## 6. Model vs. constraints: can the GNN be trusted as a safety filter?

Same experiment as the Midterm: keep the timetables a model calls **low-risk**, then check them exactly.
""")

code(r"""
rows = []
for c in ["p_HistGradientBoosting", "p_GNN"]:
    for th in [0.5, 0.3, 0.2, 0.1, 0.05, 0.01]:
        keep = pred[c] < th
        bad = int((keep & (pred.label == 1)).sum())
        rows.append({"model": c[2:], "threshold": th, "kept as safe": int(keep.sum()),
                     "...of the truly valid": f"{int((keep & (pred.label == 0)).sum())}/{int((pred.label == 0).sum())}",
                     "with violations": bad, "% wrong": round(100 * bad / max(keep.sum(), 1), 2)})
display(pd.DataFrame(rows))

TH = 0.3
rows = []
for kind in CONFLICT_TYPES:
    others = [k for k in CONFLICT_TYPES if k != kind]
    only = (pred[kind] > 0) & (pred[others].sum(axis=1) == 0)
    rows.append({"violation type (only this one)": kind, "timetables": int(only.sum()),
                 **{c[2:]: round(float((pred.loc[only, c] >= TH).mean()), 3) if only.any() else np.nan
                    for c in ["p_HistGradientBoosting", "p_GNN"]}})
print(f"Share flagged (risk >= {TH}) by violation type:"); display(pd.DataFrame(rows))

rows = []
for k, g in pred[pred.label == 1].groupby(np.minimum(pred.loc[pred.label == 1, "total"], 5)):
    rows.append({"violations": "5+" if k == 5 else int(k), "timetables": len(g),
                 **{c[2:]: round(float((g[c] >= 0.5).mean()), 3) for c in models_p}})
print("Recall by number of violations (a single clash in 1,000 events is the hardest case):")
display(pd.DataFrame(rows))
""")

md(r"""
**Summary (Sections 5–6).**
- **The GNN beats the classic models.** On 2,720 timetables from 17 *never-seen* instances it reaches ROC AUC **0.996** and precision **1.00**. The best summary-feature model reaches AUC **0.71**, and it is at chance level on ITC-2019 and Toronto, where crowding statistics say little about the real conflicts. Seeing the structure (who conflicts with whom, who shares a room) is what makes the difference.
- **The GNN finds the right events.** For 98% of broken timetables, the event it rates most suspicious really is in a violation. It points at the clash, not only at "something is wrong".
- **It is still not a guarantee.** Recall is 0.98: **31 broken timetables are rated perfectly safe** at every threshold from 0.5 down to 0.05.
- **The misses have one cause: forbidden times.** The GNN flags **0%** of timetables whose only problem is an event placed in a period it is not allowed to use. It only receives each event's allowed *days*, not its allowed periods, so this rule is invisible to it. A missing input cannot be fixed by more training.
- **Single clashes are the hardest case** (recall 0.85 with exactly one violation).

This is the Midterm's lesson again, now with a far stronger model: **a model only knows what its inputs show it; the exact checker knows every rule.**
""")

md(r"""
### Example: what the GNN points at

For one broken test timetable: the exact checker's list of violations next to the events the GNN rates most suspicious. Then the solver repairs the timetable, moving only the events that need it.
""")

code(r"""
test_rows = pred[(pred.label == 1) & (pred.total <= 3) & (pred.dataset == "ITC-2019")]
row = test_rows.iloc[0]
inst = INST[row.instance]; d = data[row.instance]
t, r = d["time"][row["sample"]].astype(int), d["room"][row["sample"]].astype(int)
res, bad = check(inst, t, r, per_event=True)
gp, nps = predict(gnn, [(InstanceGraph(inst), t, r, bad, 1.0)], DEVICE)
print(f"{inst.name}: {inst.n_events} classes | checker {res} | GNN risk {gp[0]:.2f}\n")
print("\n".join(list_violations(inst, t, r)))
top = np.argsort(-nps[0])[:8]
display(pd.DataFrame({"event": [inst.event_names[e] for e in top], "time": [inst.describe_time(t[e]) for e in top],
                      "GNN prob": nps[0][top].round(3), "really in violation": bad[top]}))

t0 = time.time(); t2, r2, steps = solve(inst, seed=0, start=(t, r))
print(f"Repair: {check(inst, t2, r2)} after {steps} steps, {int(((t2 != t) | (r2 != r)).sum())} events moved, {time.time() - t0:.1f}s")
""")

md(r"""
## 7. Conclusion

**What we built**
- Loaders for **four real benchmark families** (67 instances, 26,179 events), converted to one common format with one exact checker. The checker was validated against **10 published ITC-2019 competition solutions**.
- One solver for course, class and exam timetabling, which produced valid timetables for 66 of 67 instances.
- A labelled dataset of **10,560 timetable graphs** with event-level labels.
- A **graph neural network** that predicts both the risk of a timetable and which events clash, compared against three classic models on held-out instances from every dataset.
- A **Streamlit app** (`python -m streamlit run app.py`) that checks a benchmark timetable, an uploaded problem file, or a PDF/screenshot, shows the GNN's suspicious events, and repairs the timetable with the solver.

**Answer to the project question.** The GNN is far stronger than the summary-feature models: held-out ROC AUC **0.996 vs. 0.71**, and it names the clashing events. It still **cannot guarantee validity**. Its output is a probability, and it approved 31 broken timetables with near-zero risk: every rule it cannot see (here, forbidden periods) is invisible to it. The exact checker and the solver have no such blind spot: 0 errors.

The design that works is the **hybrid**. The GNN ranks timetables and points at suspicious events (fast triage, explanation). The exact checker decides. The solver repairs, moving only the events that need it.

**Limitations**
- ITC-2019 is simplified: only room, time-option, room-availability and `SameAttendees` / `NotOverlap` rules are enforced. Other required rules (SameTime, SameDays, Precedence, MaxDayLoad, ...) and student sectioning are not modelled.
- Toronto exams use the standard slot counts but ignore room capacity (the classic uncapacitated version).
- Labelled timetables are still produced by our own mistake-injection process; real planner mistakes may look different.
- DDS1 was dropped because no valid base timetable was found within the time limit.
- Only one training run per configuration; more seeds would give error bars.

**References.**
- Di Gaspero, McCollum, Schaerf (2007), ITC-2007 Track 3 technical report.
- Bonutti, De Cesco, Di Gaspero, Schaerf (2012), *Benchmarking curriculum-based course timetabling*, Annals of OR.
- Carter, Laporte, Lee (1996), *Examination timetabling: algorithmic strategies and applications*, JORS.
- Müller, Rudová, Müllerová (2018), *University course timetabling and International Timetabling Competition 2019*, PATAT.
- Hertz, de Werra (1987), *Using tabu search techniques for graph coloring*, Computing.
- Gilmer et al. (2017), *Neural message passing for quantum chemistry*, ICML.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "final_multidataset_gnn.ipynb")
print("written final_multidataset_gnn.ipynb")
