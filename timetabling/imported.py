"""Turn records read from a PDF / screenshot (see timetable_import.py) into an Instance + timetable."""
import numpy as np

from .core import Instance


def records_to_generic(df, course_students=None, room_capacity=None, default_students=30, default_capacity=60):
    """df columns: group, day, period, course, teacher, room. Returns (Instance, time, room)."""
    course_students = course_students or {}
    room_capacity = room_capacity or {}
    n_days = max(5, int(df["day"].max()) + 1)
    n_ppd = int(df["period"].max()) + 1
    P = n_days * n_ppd

    lec = df.drop_duplicates(["course", "day", "period", "room"]).sort_values(["course", "day", "period"])
    lec = lec.reset_index(drop=True)
    groups_of = df.groupby("course")["group"].apply(lambda s: sorted(set(s))).to_dict()
    rooms = sorted(set(lec["room"]))
    names, seen = [], {}
    for c in lec["course"]:
        seen[c] = seen.get(c, 0) + 1
        names.append(f"{c}#{seen[c]}")

    E = len(lec)
    edges, reason = [], []
    for i in range(E):
        for j in range(i + 1, E):
            a, b = lec.iloc[i], lec.iloc[j]
            why = None
            if a["course"] == b["course"]:
                why = "same course"
            elif a["teacher"] and a["teacher"] == b["teacher"]:
                why = f"teacher {a['teacher']}"
            else:
                shared = set(groups_of[a["course"]]) & set(groups_of[b["course"]])
                if shared:
                    why = f"group {sorted(shared)[0]}"
            if why:
                edges.append((i, j)); reason.append(why)

    inst = Instance(
        name="imported", dataset="ITC-2007", n_days=n_days, slots_per_day=n_ppd, n_weeks=1,
        t_weeks=np.ones(P, dtype=np.int64), t_days=np.array([1 << (p // n_ppd) for p in range(P)], dtype=np.int64),
        t_start=np.array([p % n_ppd for p in range(P)]), t_length=np.ones(P, dtype=int),
        event_names=names, event_size=np.array([course_students.get(c, default_students) for c in lec["course"]]),
        event_times=[np.arange(P) for _ in range(E)], event_rooms=[np.arange(len(rooms)) for _ in range(E)],
        room_names=rooms, room_capacity=np.array([room_capacity.get(r, default_capacity) for r in rooms]),
        room_unavailable=np.zeros((len(rooms), P), dtype=bool),
        edges=np.array(edges, dtype=int).reshape(-1, 2), edge_weight=np.ones(len(edges)),
        meta={"edge_reason": np.array(reason, dtype=object), "groups_of": groups_of,
              "lecture_course": lec["course"].tolist(), "label": "imported timetable"},
    )
    time = (lec["day"].values * n_ppd + lec["period"].values).astype(int)
    room = lec["room"].map(rooms.index).values.astype(int)
    return inst, time, room
