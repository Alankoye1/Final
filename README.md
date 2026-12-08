# University Timetable Conflict Prediction: Final Project

The Midterm asked whether machine learning can replace exact constraint checking for university timetables. The Final answers it on **four real benchmark datasets** with a **graph neural network (GNN)**, and adds a **Streamlit app** that reads timetables from benchmark files, PDFs or screenshots.

```text
4 real datasets (67 instances)  ──►  one common format + exact checker  ──►  solver (valid timetables)
                                                                               │
                         10,560 labelled timetable graphs  ◄──  mistake injection
                                        │
              ┌─────────────────────────┴─────────────────────────┐
   3 classic models (summary features)            GNN (PyTorch, trained on GPU)
              └──────────────► evaluation on held-out instances ◄─┘
                                        │
             Streamlit app: check • GNN risk + suspicious events • repair with solver
```

## Results (17 held-out instances, never used in training)

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.581 | 0.584 | 0.986 | 0.733 | 0.567 |
| Random Forest | 0.634 | 0.659 | 0.773 | 0.711 | 0.711 |
| HistGradientBoosting | 0.631 | 0.660 | 0.761 | 0.707 | 0.701 |
| **GNN (ours)** | **0.989** | **1.000** | **0.980** | **0.990** | **0.996** |

- **Finds the right events.** The GNN's most suspicious event is really in a violation for 98% of broken timetables. Event-level ROC AUC is 0.998.
- **Still not a guarantee.** 31 broken timetables were rated safe. All of them break a forbidden-time rule, which the GNN cannot see from its inputs.
- **The exact checker and the solver make no errors.** The checker also gives 0 violations on all 10 published ITC-2019 competition solutions.

## Datasets (`data/`)

| Dataset | Problem | Instances | Source |
|---|---|---|---|
| ITC-2007 Track 3 | curriculum-based course timetabling (Udine) | 21 | ITC-2007, mirror `Docheinstein/itc2007-cct` |
| Udine / DDS / Test | same, more real instances, `.ectt` with room restrictions | 21 | `potassco/teaspoon` benchmark collection |
| Toronto | real exam timetabling (Carter et al. 1996) | 13 | University of Nottingham mirror |
| ITC-2019 | real university class timetabling + 10 published solutions | 12 | ITC-2019, mirror `ADDALemos/MPPTimetables` |

`data/generated/graphs/*.npz` holds the labelled timetables, one file per instance.

## Project structure

```text
Final/
├── final_multidataset_gnn.ipynb    main notebook: 4 datasets, GNN, results
├── timetable_final_itc2007.ipynb   part 1: ITC-2007 only, classic models, PDF/screenshot import
├── app.py                          Streamlit app
├── timetable_import.py             read timetables from PDF (pdfplumber) or screenshots (EasyOCR)
├── timetabling/                    the package
│   ├── core.py        common format + exact checker
│   ├── loaders.py     .ctt / .ectt / ITC-2019 XML / Toronto loaders
│   ├── solver.py      min-conflicts + tabu repair, TabuCol for exams
│   ├── generate.py    labelled dataset generator
│   ├── features.py    summary features for the baselines
│   ├── gnn.py         graph building + GNN (edge, node and graph heads)
│   ├── train.py       training and evaluation helpers
│   └── imported.py    PDF/screenshot records -> common format
├── scripts/
│   ├── build_dataset.py   generate the labelled dataset
│   ├── train_all.py       train baselines + GNN, write models/ and reports/
│   └── build_gnn_notebook.py
├── models/            gnn.pt, baseline_*.joblib
├── reports/           results tables, training history, predictions, train_log.txt
└── samples/           sample timetable PDF + screenshots with planted conflicts
```

## How to run

Run every command from the `Final` folder.

```powershell
pip install -r requirements.txt

python -m streamlit run app.py        # the app, opens http://localhost:8501
```

Notebooks: open them in VS Code and choose **Run All**. Saved models and results are loaded, so no training is needed. Set `RETRAIN = True` at the top of `final_multidataset_gnn.ipynb` to train again.

To rebuild everything:

```powershell
python scripts/build_dataset.py       # about 2 min (skips files that already exist)
python scripts/train_all.py           # about 50 min on an RTX 3060 laptop GPU (CPU works, much slower)
```

On Anaconda, `torch` and `easyocr` can clash with `OMP: Error #15`. `app.py` and `timetable_import.py` set `KMP_DUPLICATE_LIB_OK=TRUE` to avoid this.

## Limitations

- **ITC-2019 is simplified.** Only the room, time-option, room-availability, `SameAttendees` and `NotOverlap` rules are enforced. Other required rules and student sectioning are not modelled.
- **Toronto** is the uncapacitated version, without room capacity.
- **The labelled timetables are synthetic.** They come from our own mistake injection, applied to valid solutions of real problems.
- **DDS1 is excluded** because the solver found no valid base timetable within its time limit.
