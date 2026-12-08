"""Build the labelled dataset: many timetables per instance, labelled by the exact checker.

For each instance:
  1. valid base timetables: the published solution (ITC-2019) and/or solver runs with different seeds
  2. variety: random *safe* moves (the event moves to an option where it clashes with nothing)
  3. k mistakes (k = 0..6, small k more likely): conflict clash, room clash, forbidden time, random move
  4. labels from `check`: counts per type, valid/invalid, and which events are in a violation
"""
from pathlib import Path

import numpy as np

from .core import check
from .solver import State, solve

K_PROBS = np.array([0.40, 0.25, 0.15, 0.08, 0.06, 0.04, 0.02])     # P(k = 0..6), as in the Midterm
MISTAKES = ["conflict", "room", "unavailable", "random"]


def valid_bases(inst, known=None, n_bases=4, seed=0):
    """Valid timetables to start from. Returns (list of (time, room), n_valid)."""
    bases = []
    if known is not None:
        bases.append((np.asarray(known[0]), np.asarray(known[1])))
    s = 0
    while len(bases) < n_bases and s < n_bases + 4:
        t, r, _ = solve(inst, seed=seed * 1000 + s)
        bases.append((t, r))
        s += 1
    scored = sorted(bases, key=lambda b: check(inst, *b)["total"])
    valid = [b for b in scored if check(inst, *b)["total"] == 0]
    return (valid if valid else scored[:1]), len(valid)


def safe_moves(inst, time, room, n_moves, rng):
    st = State(inst, time.copy(), room.copy())
    for _ in range(n_moves):
        e = int(rng.integers(inst.n_events))
        cost, times, rooms = st.option_costs(e)
        ok = np.argwhere(cost < 0.5)
        if len(ok):
            i, j = ok[rng.integers(len(ok))]
            st.assign(e, times[i], rooms[j] if len(rooms) else -1)
    return st.time, st.room


def inject_mistake(inst, time, room, rng):
    """Move one event so that it (most likely) breaks one hard rule. Returns the mistake kind."""
    E, T = inst.n_events, inst.n_times
    kind = MISTAKES[rng.integers(len(MISTAKES))]
    e = int(rng.integers(E))
    allowed = inst.event_times[e]
    if kind == "conflict" and len(inst.edges):
        st_nb = np.concatenate([inst.edges[inst.edges[:, 0] == e, 1], inst.edges[inst.edges[:, 1] == e, 0]])
        if len(st_nb) == 0:                                    # pick an event that has neighbours
            k = rng.integers(len(inst.edges))
            e, n = inst.edges[k]
            allowed = inst.event_times[e]
        else:
            n = st_nb[rng.integers(len(st_nb))]
        cand = allowed[inst.overlap[allowed, time[n]]]
        time[e] = cand[rng.integers(len(cand))] if len(cand) else time[n]
        return kind
    if kind == "room" and inst.n_rooms:
        rooms_e = inst.event_rooms[e]
        others = np.where(np.isin(room, rooms_e) & (np.arange(E) != e))[0]
        if len(rooms_e) and len(others):
            m = others[rng.integers(len(others))]
            cand = allowed[inst.overlap[allowed, time[m]]]
            time[e] = cand[rng.integers(len(cand))] if len(cand) else time[m]
            room[e] = room[m]
            return kind
    if kind == "unavailable":
        forbidden = np.setdiff1d(np.arange(T), allowed)
        if len(forbidden):
            time[e] = forbidden[rng.integers(len(forbidden))]
            return kind
    time[e] = allowed[rng.integers(len(allowed))]
    if len(inst.event_rooms[e]):
        room[e] = inst.event_rooms[e][rng.integers(len(inst.event_rooms[e]))]
    return "random"


def generate_instance(inst, n_samples, seed, known=None, n_bases=4, n_safe=40):
    rng = np.random.default_rng(seed)
    bases, n_valid = valid_bases(inst, known, n_bases, seed)
    E = inst.n_events
    times = np.zeros((n_samples, E), dtype=np.int32)
    rooms = np.zeros((n_samples, E), dtype=np.int32)
    bad = np.zeros((n_samples, E), dtype=bool)
    counts = np.zeros((n_samples, 5), dtype=np.int32)
    ks = np.zeros(n_samples, dtype=np.int8)
    for s in range(n_samples):
        t, r = bases[rng.integers(len(bases))]
        t, r = safe_moves(inst, t, r, n_safe, rng)
        k = rng.choice(len(K_PROBS), p=K_PROBS)
        for _ in range(k):
            inject_mistake(inst, t, r, rng)
        res, b = check(inst, t, r, per_event=True)
        times[s], rooms[s], bad[s], ks[s] = t, r, b, k
        counts[s] = [res["conflict"], res["room"], res["unavailable"], res["room_unavailable"], res["total"]]
    return {"time": times, "room": rooms, "bad": bad, "counts": counts, "k": ks, "n_valid_bases": n_valid}


def _job(args):
    inst, n, seed, known, out = args
    data = generate_instance(inst, n, seed, known)
    np.savez_compressed(out, **data)
    return inst.name, data["n_valid_bases"], float((data["counts"][:, 4] == 0).mean())


def generate_all(instances, solutions, out_dir, n_samples=160, seed=42, n_jobs=-1, verbose=True):
    """Generate (or reuse) one .npz file per instance in out_dir."""
    from joblib import Parallel, delayed
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(inst, n_samples, seed + i, solutions.get(inst.name), out_dir / f"{inst.name}.npz")
            for i, inst in enumerate(instances) if not (out_dir / f"{inst.name}.npz").exists()]
    if jobs:
        jobs.sort(key=lambda j: -j[0].n_events)                       # big ones first
        res = Parallel(n_jobs=n_jobs, verbose=5 if verbose else 0)(delayed(_job)(j) for j in jobs)
        if verbose:
            for name, nv, share in sorted(res):
                print(f"  {name:16s} valid bases: {nv}  valid samples: {share:.0%}")
    return {inst.name: dict(np.load(out_dir / f"{inst.name}.npz")) for inst in instances}
