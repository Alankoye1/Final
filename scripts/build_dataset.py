"""Build the labelled multi-dataset (one .npz per instance) in data/generated/graphs/.
Run from the Final folder:  python scripts/build_dataset.py
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from timetabling.loaders import load_all
from timetabling.generate import generate_all

if __name__ == "__main__":
    t0 = time.time()
    insts, sols = load_all("data")
    data = generate_all(insts, sols, "data/generated/graphs", n_samples=160)
    n = sum(len(d["k"]) for d in data.values())
    print(f"{n} timetables from {len(data)} instances in {time.time() - t0:.0f}s")
