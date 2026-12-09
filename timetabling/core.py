"""Common problem format for every dataset, and the exact hard-constraint checker.

Every timetabling problem (ITC-2007 lectures, Udine lectures, ITC-2019 classes, Toronto exams)
is described with the same building blocks:

* events: the things to schedule (one lecture, one class meeting pattern, one exam)
* times:  time patterns, each one = (weeks bitmask, days bitmask, start slot, length)
* rooms:  rooms with a capacity (Toronto exams have no rooms)
* edges:  pairs of events that must NOT overlap in time (same teacher, same curriculum,
          shared students, NotOverlap/SameAttendees rules ...)

A timetable is two integer arrays: `time[e]` (time id) and `room[e]` (room id, or -1 = no room).

Hard constraints (all must be 0 for a valid timetable):
* conflict         two events joined by an edge overlap in time
* room             two events in the same room overlap in time
* unavailable      an event is at a time it is not allowed to use
* room_unavailable a room is used while it is unavailable (ITC-2019 only)
"""
from dataclasses import dataclass, field

import numpy as np

CONFLICT_TYPES = ["conflict", "room", "unavailable", "room_unavailable"]


@dataclass
class Instance:
    name: str
    dataset: str
    n_days: int
    slots_per_day: int
    n_weeks: int
    # times (arrays of length T)
    t_weeks: np.ndarray            # int64 bitmask
    t_days: np.ndarray             # int bitmask, bit d = day d
    t_start: np.ndarray            # first slot within the day
    t_length: np.ndarray           # number of slots
    # events (length E)
    event_names: list
    event_size: np.ndarray         # students / attendees
    event_times: list              # list of int arrays: allowed time ids
    event_rooms: list              # list of int arrays: allowed room ids (empty = no room)
    # rooms (length R)
    room_names: list
    room_capacity: np.ndarray
    room_unavailable: np.ndarray   # (R, T) bool: room cannot be used at this time
    # conflict edges
    edges: np.ndarray              # (M, 2) int, i < j
    edge_weight: np.ndarray        # (M,) float, e.g. shared students
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------- derived data
    def __post_init__(self):
        self.n_events = len(self.event_names)
        self.n_times = len(self.t_start)
        self.n_rooms = len(self.room_names)
        self.overlap = time_overlap(self)
        T, R = self.n_times, max(self.n_rooms, 1)
        self._allowed_time_keys = np.unique(np.concatenate(
            [e * T + np.asarray(ts, dtype=np.int64) for e, ts in enumerate(self.event_times)]))
        self._allowed_room_keys = np.unique(np.concatenate(
            [e * R + np.asarray(rs, dtype=np.int64) for e, rs in enumerate(self.event_rooms)] + [np.zeros(0, np.int64)]))
        self.needs_room = np.array([len(rs) > 0 for rs in self.event_rooms])
        deg = np.zeros(self.n_events)
        if len(self.edges):
            np.add.at(deg, self.edges[:, 0], 1)
            np.add.at(deg, self.edges[:, 1], 1)
        self.degree = deg

    def time_allowed(self, events, times):
        keys = np.asarray(events, dtype=np.int64) * self.n_times + np.asarray(times, dtype=np.int64)
        return np.isin(keys, self._allowed_time_keys)

    def room_allowed(self, events, rooms):
        keys = np.asarray(events, dtype=np.int64) * max(self.n_rooms, 1) + np.asarray(rooms, dtype=np.int64)
        return np.isin(keys, self._allowed_room_keys)

    def describe_time(self, t):
        days = [d for d in range(self.n_days) if self.t_days[t] >> d & 1]
        names = self.meta.get("day_names") or ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        day_txt = "".join(names[d][:2] for d in days) if len(days) > 1 else names[days[0] % 7]
        if self.slots_per_day == 288:                     # ITC-2019: 5-minute slots
            s = self.t_start[t] * 5
            return f"{day_txt} {s // 60:02d}:{s % 60:02d} ({self.t_length[t] * 5} min)"
        week = f"W{int(np.log2(self.t_weeks[t])) + 1} " if self.n_weeks > 1 else ""
        slot_names = self.meta.get("slot_names")
        slot = slot_names[self.t_start[t]] if slot_names else f"P{self.t_start[t] + 1}"
        return f"{week}{day_txt} {slot}"

    def summary(self):
        return {"instance": self.name, "dataset": self.dataset, "events": self.n_events,
                "times": self.n_times, "rooms": self.n_rooms, "conflict edges": len(self.edges),
                "density": round(2 * len(self.edges) / max(self.n_events * (self.n_events - 1), 1), 4),
                "days x slots": f"{self.n_days} x {self.slots_per_day}", "weeks": self.n_weeks}


def bits_overlap(a, b):
    return (a[:, None] & b[None, :]) != 0


def time_overlap(inst):
    """(T, T) bool matrix: do two time patterns share a week, a day and a moment?"""
    w = bits_overlap(inst.t_weeks, inst.t_weeks)
    d = bits_overlap(inst.t_days, inst.t_days)
    s, e = inst.t_start, inst.t_start + inst.t_length
    return w & d & (s[:, None] < e[None, :]) & (s[None, :] < e[:, None])


# ------------------------------------------------------------------ checker
def check(inst, time, room, per_event=False):
    """Exact hard-constraint check.

    Returns a dict of counts per type plus 'total'. With per_event=True also returns a bool
    array marking every event involved in at least one violation (used as GNN node labels).
    """
    time, room = np.asarray(time), np.asarray(room)
    E = inst.n_events
    bad = np.zeros(E, dtype=bool)

    # 1) conflict edges
    n_conf = 0
    if len(inst.edges):
        a, b = inst.edges[:, 0], inst.edges[:, 1]
        clash = inst.overlap[time[a], time[b]]
        n_conf = int(clash.sum())
        bad[a[clash]] = True
        bad[b[clash]] = True

    # 2) room double booking: events sharing a room whose times overlap
    n_room = 0
    has_room = room >= 0
    if has_room.any():
        ev = np.where(has_room)[0]
        order = ev[np.argsort(room[ev], kind="stable")]
        rr = room[order]
        cuts = np.flatnonzero(np.diff(rr)) + 1
        for grp in np.split(order, cuts):
            if len(grp) < 2:
                continue
            ov = inst.overlap[np.ix_(time[grp], time[grp])]
            ov = np.triu(ov, 1)
            if ov.any():
                n_room += int(ov.sum())
                i, j = np.nonzero(ov)
                bad[grp[i]] = True
                bad[grp[j]] = True

    # 3) event at a forbidden time
    ok_time = inst.time_allowed(np.arange(E), time)
    n_unav = int((~ok_time).sum())
    bad |= ~ok_time

    # 4) room used while unavailable (and rooms that are not allowed for the event)
    n_room_unav = 0
    if has_room.any():
        ev = np.where(has_room)[0]
        ru = inst.room_unavailable[room[ev], time[ev]] | ~inst.room_allowed(ev, room[ev])
        n_room_unav = int(ru.sum())
        bad[ev[ru]] = True
    # an event that needs a room but has none
    missing = inst.needs_room & ~has_room
    n_room_unav += int(missing.sum())
    bad |= missing

    res = {"conflict": n_conf, "room": n_room, "unavailable": n_unav, "room_unavailable": n_room_unav}
    res["total"] = sum(res.values())
    return (res, bad) if per_event else res


def list_violations(inst, time, room, limit=20):
    """Human-readable violations (for the notebook and the app)."""
    out = []
    name = inst.event_names
    if len(inst.edges):
        a, b = inst.edges[:, 0], inst.edges[:, 1]
        clash = np.where(inst.overlap[time[a], time[b]])[0]
        why = inst.meta.get("edge_reason")
        for k in clash[:limit]:
            reason = f" ({why[k]})" if why is not None else ""
            out.append(f"conflict{reason}: {name[a[k]]} and {name[b[k]]} overlap at {inst.describe_time(time[a[k]])}")
    for r in np.unique(room[room >= 0]):
        grp = np.where(room == r)[0]
        ov = np.triu(inst.overlap[np.ix_(time[grp], time[grp])], 1)
        for i, j in zip(*np.nonzero(ov)):
            out.append(f"room: {inst.room_names[r]} has {name[grp[i]]} and {name[grp[j]]} at {inst.describe_time(time[grp[i]])}")
    ok = inst.time_allowed(np.arange(inst.n_events), time)
    for e in np.where(~ok)[0][:limit]:
        out.append(f"unavailable: {name[e]} is not allowed at {inst.describe_time(time[e])}")
    return out[: 3 * limit]
