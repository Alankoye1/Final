"""Turn records read from a PDF / screenshot (see timetable_import.py) into an Instance + timetable."""
import numpy as np
import pandas as pd

from .core import Instance

DEFAULT_DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _teachers(value):
    """'Kosrat + Milad' -> {'kosrat', 'milad'}."""
    if not isinstance(value, str) or not value.strip():
        return set()
    return {t.strip().lower() for t in value.split("+") if t.strip()}


def records_to_generic(df, course_students=None, room_capacity=None, default_students=30, default_capacity=60):
    """df columns: group, day, period, course, teacher, room (+ day_name, period_label).

    One event per lecture hour. Two events must not overlap when they share a teacher or a group.
    A lecture with no readable room gets no room, so it cannot be double-booked by mistake.
    Returns (Instance, time, room).
    """
    course_students = course_students or {}
    room_capacity = room_capacity or {}
    df = df.copy()
    df["room"] = df["room"].fillna("").astype(str)
    df["teacher"] = df["teacher"].fillna("").astype(str)
    n_days = max(5, int(df["day"].max()) + 1)
    n_ppd = int(df["period"].max()) + 1
    P = n_days * n_ppd

    # Labels shown in the app: the real day names and hours when the document gives them.
    day_names = list(DEFAULT_DAYS[:n_days]) + [""] * max(0, n_days - 7)
    if "day_name" in df:
        for d, name in df.groupby("day")["day_name"].first().items():
            if isinstance(name, str) and name:
                day_names[int(d)] = name[:3]
    slot_names = [f"P{p + 1}" for p in range(n_ppd)]
    if "period_label" in df:
        for p, lab in df.groupby("period")["period_label"].first().items():
            if isinstance(lab, str) and lab:
                slot_names[int(p)] = lab

    # A lecture shared by several groups appears once per group: keep one event.
    lec = df.drop_duplicates(["course", "day", "period", "room", "teacher"]).sort_values(["course", "day", "period"])
    lec = lec.reset_index(drop=True)
    key = lambda r: (r["course"], r["day"], r["period"], r["room"], r["teacher"])
    groups_of = df.groupby(["course", "day", "period", "room", "teacher"])["group"].apply(lambda s: set(s)).to_dict()
    lec_groups = [groups_of[key(r)] for _, r in lec.iterrows()]
    lec_teachers = [_teachers(t) for t in lec["teacher"]]
    rooms = sorted({r for r in lec["room"] if r})
    names, seen = [], {}
    for c in lec["course"]:
        seen[c] = seen.get(c, 0) + 1
        names.append(f"{c}#{seen[c]}")

    E = len(lec)
    edges, reason = [], []
    for i in range(E):
        for j in range(i + 1, E):
            shared_t = lec_teachers[i] & lec_teachers[j]
            shared_g = lec_groups[i] & lec_groups[j]
            if shared_t:
                edges.append((i, j)); reason.append(f"teacher {sorted(shared_t)[0].title()}")
            elif shared_g:
                edges.append((i, j)); reason.append(f"group {sorted(shared_g)[0]}")

    room_idx = np.array([rooms.index(r) if r else -1 for r in lec["room"]], dtype=int)
    inst = Instance(
        name="imported", dataset="ITC-2007", n_days=n_days, slots_per_day=n_ppd, n_weeks=1,
        t_weeks=np.ones(P, dtype=np.int64), t_days=np.array([1 << (p // n_ppd) for p in range(P)], dtype=np.int64),
        t_start=np.array([p % n_ppd for p in range(P)]), t_length=np.ones(P, dtype=int),
        event_names=names, event_size=np.array([course_students.get(c, default_students) for c in lec["course"]]),
        event_times=[np.arange(P) for _ in range(E)],
        event_rooms=[np.arange(len(rooms)) if room_idx[e] >= 0 else np.zeros(0, dtype=int) for e in range(E)],
        room_names=rooms, room_capacity=np.array([room_capacity.get(r, default_capacity) for r in rooms]),
        room_unavailable=np.zeros((len(rooms), P), dtype=bool),
        edges=np.array(edges, dtype=int).reshape(-1, 2), edge_weight=np.ones(len(edges)),
        meta={"edge_reason": np.array(reason, dtype=object), "groups_of": {names[e]: sorted(lec_groups[e]) for e in range(E)},
              "lecture_course": lec["course"].tolist(), "label": "imported timetable",
              "day_names": day_names, "slot_names": slot_names,
              "teacher_of": dict(zip(names, lec["teacher"]))},
    )
    time = (lec["day"].values * n_ppd + lec["period"].values).astype(int)
    return inst, time, room_idx
