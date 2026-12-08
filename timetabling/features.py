"""Summary features for the classic (non-graph) baseline models, same idea as the Midterm.

They work for every dataset because everything is normalized. Like in the Midterm, they describe
crowding and load well but only hint at exact clashes, which the GNN can see through its edges.
"""
import numpy as np

from .gnn import DATASETS


def instance_features(inst):
    E = inst.n_events
    return {
        "log_events": np.log1p(E),
        "log_times": np.log1p(inst.n_times),
        "rooms_per_event": inst.n_rooms / E,
        "conflict_density": 2 * len(inst.edges) / max(E * (E - 1), 1),
        "mean_degree": inst.degree.mean() / E,
        "allowed_share": float(np.mean([len(t) for t in inst.event_times]) / inst.n_times),
        **{f"ds_{d}": float(inst.dataset == d) for d in DATASETS},
    }


def timetable_features(inst, time, room, base=None):
    f = dict(base) if base is not None else instance_features(inst)
    E, T = inst.n_events, inst.n_times
    per_time = np.bincount(time, minlength=T)
    R = max(inst.n_rooms, 1)
    day = np.array([int(np.log2(d & -d)) for d in inst.t_days])[time]      # first day of the pattern
    f["max_events_per_time"] = per_time.max() / R
    f["std_events_per_time"] = per_time.std() / R
    f["times_used"] = (per_time > 0).mean()
    if len(inst.edges):
        a, b = inst.edges[:, 0], inst.edges[:, 1]
        same_day = day[a] == day[b]
        deg_day = np.bincount(np.concatenate([a[same_day], b[same_day]]), minlength=E)
        f["max_neighbours_same_day"] = deg_day.max()
        f["share_edges_same_day"] = same_day.mean()
    else:
        f["max_neighbours_same_day"] = 0
        f["share_edges_same_day"] = 0
    has = room >= 0
    if has.any():
        use = np.bincount(room[has], minlength=R) / T
        f["room_util_max"], f["room_util_std"] = use.max(), use.std()
        rd = np.bincount(room[has] * 7 + day[has], minlength=R * 7)
        f["room_max_per_day"] = rd.max()
        ratio = inst.room_capacity[room[has]] / np.maximum(inst.event_size[has], 1)
        f["min_capacity_ratio"], f["mean_capacity_ratio"] = ratio.min(), np.minimum(ratio, 5).mean()
    else:
        f.update(room_util_max=0, room_util_std=0, room_max_per_day=0, min_capacity_ratio=1, mean_capacity_ratio=1)
    return f
