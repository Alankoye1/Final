"""Loaders for the four datasets. Each returns an `Instance` (see core.py).

* ITC-2007 Track 3 (.ctt) and Udine / DDS / Test (.ectt): curriculum-based course timetabling
* ITC-2019 (.xml) + published solutions: real university course timetabling
* Toronto (.crs + .stu): real exam timetabling (Carter et al.)
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .core import Instance


# ====================================================================== CB-CTT (.ctt / .ectt)
def load_cbctt(path, dataset=None):
    path = Path(path)
    lines = [l.strip() for l in path.read_text(encoding="utf-8", errors="ignore").splitlines()]
    head = {}
    for l in lines[: lines.index("COURSES:")]:
        if ":" in l:
            k, v = l.split(":", 1)
            head[k.strip()] = v.strip()

    def block(tag, n):
        if tag not in lines:
            return []
        s = lines.index(tag) + 1
        return [lines[s + i].split() for i in range(n)]

    n_unav = int(head.get("Constraints", head.get("UnavailabilityConstraints", 0)))
    courses = block("COURSES:", int(head["Courses"]))
    rooms = block("ROOMS:", int(head["Rooms"]))
    curricula = block("CURRICULA:", int(head["Curricula"]))
    unav = block("UNAVAILABILITY_CONSTRAINTS:", n_unav)
    room_cons = block("ROOM_CONSTRAINTS:", int(head.get("RoomConstraints", 0)))

    n_days, n_ppd = int(head["Days"]), int(head["Periods_per_day"])
    P = n_days * n_ppd
    cid = {r[0]: i for i, r in enumerate(courses)}
    rid = {r[0]: i for i, r in enumerate(rooms)}
    teachers = sorted({r[1] for r in courses})
    c_teacher = np.array([teachers.index(r[1]) for r in courses])
    c_lect = np.array([int(r[2]) for r in courses])
    c_students = np.array([int(r[4]) for r in courses])

    c_allowed = np.ones((len(courses), P), dtype=bool)
    for c, d, p in unav:
        c_allowed[cid[c], int(d) * n_ppd + int(p)] = False
    c_rooms = np.ones((len(courses), len(rooms)), dtype=bool)
    for c, r in room_cons:                      # ECTT: room not suitable for course
        c_rooms[cid[c], rid[r]] = False

    # course-level conflict reasons
    C = len(courses)
    reason = np.full((C, C), "", dtype=object)
    for qi, row in enumerate(curricula):
        members = [cid[c] for c in row[2:]]
        for a in members:
            for b in members:
                reason[a, b] = f"curriculum {row[0]}"
    same_t = c_teacher[:, None] == c_teacher[None, :]
    reason[same_t] = np.array([f"teacher {teachers[t]}" for t in c_teacher], dtype=object)[:, None].repeat(C, 1)[same_t]
    np.fill_diagonal(reason, "same course")

    lec_course = np.repeat(np.arange(C), c_lect)
    L = len(lec_course)
    ii, jj = np.triu_indices(L, 1)
    rc = reason[lec_course[ii], lec_course[jj]]
    keep = rc != ""
    edges = np.stack([ii[keep], jj[keep]], 1)

    names = []
    seen = {}
    for c in lec_course:
        seen[c] = seen.get(c, 0) + 1
        names.append(f"{courses[c][0]}#{seen[c]}")

    return Instance(
        name=path.stem, dataset=dataset or ("ITC-2007" if path.suffix == ".ctt" else "Udine"),
        n_days=n_days, slots_per_day=n_ppd, n_weeks=1,
        t_weeks=np.ones(P, dtype=np.int64), t_days=np.array([1 << (p // n_ppd) for p in range(P)], dtype=np.int64),
        t_start=np.array([p % n_ppd for p in range(P)]), t_length=np.ones(P, dtype=int),
        event_names=names, event_size=c_students[lec_course],
        event_times=[np.where(c_allowed[c])[0] for c in lec_course],
        event_rooms=[np.where(c_rooms[c])[0] for c in lec_course],
        room_names=[r[0] for r in rooms], room_capacity=np.array([int(r[1]) for r in rooms]),
        room_unavailable=np.zeros((len(rooms), P), dtype=bool),
        edges=edges, edge_weight=np.ones(len(edges)),
        meta={"edge_reason": rc[keep], "lecture_course": lec_course, "course_names": [r[0] for r in courses],
              "teacher": c_teacher[lec_course], "label": head.get("Name", path.stem)},
    )


# ====================================================================== Toronto exams
TORONTO_SLOTS = {"car-f-92": 32, "car-s-91": 35, "ear-f-83": 24, "hec-s-92": 18, "kfu-s-93": 20,
                 "lse-f-91": 18, "pur-s-93": 42, "rye-s-93": 23, "sta-f-83": 13, "tre-s-92": 23,
                 "uta-s-92": 35, "ute-s-92": 10, "yor-f-83": 21}
EXAM_SLOTS_PER_DAY, EXAM_DAYS_PER_WEEK = 3, 5


def load_toronto(crs_path):
    crs_path = Path(crs_path)
    stem = crs_path.stem
    exams = [l.split() for l in crs_path.read_text().splitlines() if l.strip()]
    eid = {int(r[0]): i for i, r in enumerate(exams)}
    E = len(exams)
    pairs = {}
    for line in crs_path.with_suffix(".stu").read_text().splitlines():
        ex = sorted({eid[int(x)] for x in line.split() if int(x) in eid})
        for i in range(len(ex)):
            for j in range(i + 1, len(ex)):
                k = (ex[i], ex[j])
                pairs[k] = pairs.get(k, 0) + 1
    edges = np.array(list(pairs.keys()), dtype=int).reshape(-1, 2)
    weight = np.array(list(pairs.values()), dtype=float)

    S = TORONTO_SLOTS[stem]
    s = np.arange(S)
    per_week = EXAM_SLOTS_PER_DAY * EXAM_DAYS_PER_WEEK
    return Instance(
        name=stem, dataset="Toronto", n_days=EXAM_DAYS_PER_WEEK, slots_per_day=EXAM_SLOTS_PER_DAY,
        n_weeks=int(np.ceil(S / per_week)),
        t_weeks=(1 << (s // per_week)).astype(np.int64), t_days=(1 << ((s % per_week) // EXAM_SLOTS_PER_DAY)).astype(np.int64),
        t_start=s % EXAM_SLOTS_PER_DAY, t_length=np.ones(S, dtype=int),
        event_names=[f"exam {r[0]}" for r in exams], event_size=np.array([int(r[1]) for r in exams]),
        event_times=[s.copy() for _ in range(E)], event_rooms=[np.zeros(0, int) for _ in range(E)],
        room_names=[], room_capacity=np.zeros(0, int), room_unavailable=np.zeros((0, S), dtype=bool),
        edges=edges, edge_weight=weight,
        meta={"edge_reason": np.array([f"{int(w)} shared students" for w in weight], dtype=object), "label": stem},
    )


# ====================================================================== ITC-2019
HARD_PAIR_TYPES = {"SameAttendees", "NotOverlap"}   # required pairwise no-overlap rules we enforce


def _bits(s):
    return int(s[::-1], 2)          # bit i = character i (day 0 / week 0 first)


def load_itc2019(path):
    path = Path(path)
    root = ET.parse(path).getroot()
    n_days, spd, n_weeks = int(root.get("nrDays")), int(root.get("slotsPerDay")), int(root.get("nrWeeks"))

    time_id, times = {}, []

    def tid(weeks, days, start, length):
        key = (_bits(weeks), _bits(days), int(start), int(length))
        if key not in time_id:
            time_id[key] = len(times)
            times.append(key)
        return time_id[key]

    room_ids, room_cap, room_unav_pat = [], [], []
    for r in root.find("rooms"):
        room_ids.append(r.get("id"))
        room_cap.append(int(r.get("capacity")))
        room_unav_pat.append([(_bits(u.get("weeks")), _bits(u.get("days")), int(u.get("start")), int(u.get("length")))
                              for u in r.findall("unavailable")])
    rix = {r: i for i, r in enumerate(room_ids)}

    names, sizes, ev_times, ev_rooms, class_ix = [], [], [], [], {}
    for cls in root.find("courses").iter("class"):     # (distributions also contain <class> references)
        class_ix[cls.get("id")] = len(names)
        names.append(f"class {cls.get('id')}")
        sizes.append(int(cls.get("limit", 0)))
        ev_rooms.append(np.array([rix[r.get("id")] for r in cls.findall("room")], dtype=int))
        ev_times.append(np.array([tid(t.get("weeks"), t.get("days"), t.get("start"), t.get("length"))
                                  for t in cls.findall("time")], dtype=int))

    edge_set, ignored = {}, {}
    for d in root.iter("distribution"):
        typ = d.get("type").split("(")[0]
        if d.get("required") != "true":
            continue
        if typ not in HARD_PAIR_TYPES:
            ignored[typ] = ignored.get(typ, 0) + 1
            continue
        cl = [class_ix[c.get("id")] for c in d.findall("class")]
        for i in range(len(cl)):
            for j in range(i + 1, len(cl)):
                a, b = min(cl[i], cl[j]), max(cl[i], cl[j])
                edge_set[(a, b)] = typ

    T = np.array(times, dtype=np.int64).reshape(-1, 4)
    tw, td, ts, tl = T[:, 0], T[:, 1], T[:, 2], T[:, 3]
    R = len(room_ids)
    room_unav = np.zeros((R, len(T)), dtype=bool)
    for r, pats in enumerate(room_unav_pat):
        for w, dd, s, l in pats:
            room_unav[r] |= ((tw & w) != 0) & ((td & dd) != 0) & (ts < s + l) & (s < ts + tl)

    edges = np.array(list(edge_set.keys()), dtype=int).reshape(-1, 2)
    return Instance(
        name=path.stem, dataset="ITC-2019", n_days=n_days, slots_per_day=spd, n_weeks=n_weeks,
        t_weeks=tw, t_days=td, t_start=ts, t_length=tl,
        event_names=names, event_size=np.array(sizes), event_times=ev_times, event_rooms=ev_rooms,
        room_names=[f"room {r}" for r in room_ids], room_capacity=np.array(room_cap), room_unavailable=room_unav,
        edges=edges, edge_weight=np.ones(len(edges)),
        meta={"edge_reason": np.array(list(edge_set.values()), dtype=object), "ignored_required": ignored,
              "class_ix": class_ix, "room_ix": rix, "time_id": time_id, "label": path.stem},
    )


def load_itc2019_solution(inst, path):
    """Read a published ITC-2019 solution into (time, room) arrays."""
    root = ET.parse(path).getroot()
    time = np.full(inst.n_events, -1)
    room = np.full(inst.n_events, -1)
    starts = {}
    for t, (w, d, s, l) in enumerate(zip(inst.t_weeks, inst.t_days, inst.t_start, inst.t_length)):
        starts.setdefault((int(w), int(d), int(s)), []).append(t)
    for c in root.iter("class"):
        e = inst.meta["class_ix"][c.get("id")]
        key = (_bits(c.get("weeks")), _bits(c.get("days")), int(c.get("start")))
        allowed = set(inst.event_times[e].tolist())
        cands = [t for t in starts.get(key, []) if t in allowed]
        if not cands:
            raise ValueError(f"{path}: class {c.get('id')} uses a time that is not one of its options")
        time[e] = cands[0]
        if c.get("room") is not None:
            room[e] = inst.meta["room_ix"][c.get("room")]
    return time, room


# ====================================================================== everything
def load_all(data_dir, max_events=None, verbose=True):
    """Load every instance of the four datasets. Returns (instances, known_solutions)."""
    data_dir = Path(data_dir)
    insts, sols = [], {}
    for p in sorted((data_dir / "itc2007").glob("*.ctt")):
        insts.append(load_cbctt(p, "ITC-2007"))
    for p in sorted((data_dir / "udine").glob("*.ectt")):
        insts.append(load_cbctt(p, "Udine"))
    for p in sorted((data_dir / "toronto").glob("*.crs")):
        insts.append(load_toronto(p))
    for p in sorted((data_dir / "itc2019" / "instances").glob("*.xml")):
        inst = load_itc2019(p)
        insts.append(inst)
        sol = data_dir / "itc2019" / "solutions" / p.name
        if sol.exists():
            sols[inst.name] = load_itc2019_solution(inst, sol)
    if max_events:
        insts = [i for i in insts if i.n_events <= max_events]
    if verbose:
        print(f"Loaded {len(insts)} instances, {sum(i.n_events for i in insts):,} events in total")
    return insts, sols
