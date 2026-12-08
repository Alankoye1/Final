"""One constraint solver for every dataset: greedy construction + min-conflicts repair.

`State` keeps two count tables so the cost of any option can be computed with one matrix product:
  * occ[r, t]  = events in room r at time id t
  * the times of an event's conflict neighbours (from the adjacency list)
cost(e, t, r) = neighbours overlapping t + events in room r overlapping t + [room r unavailable at t]
"""
import numpy as np

from .core import check


class State:
    def __init__(self, inst, time=None, room=None):
        self.inst = inst
        E, T, R = inst.n_events, inst.n_times, inst.n_rooms
        # adjacency list (CSR)
        if len(inst.edges):
            src = np.concatenate([inst.edges[:, 0], inst.edges[:, 1]])
            dst = np.concatenate([inst.edges[:, 1], inst.edges[:, 0]])
            order = np.argsort(src, kind="stable")
            self.nb = dst[order]
            self.nb_ptr = np.concatenate([[0], np.cumsum(np.bincount(src, minlength=E))])
        else:
            self.nb, self.nb_ptr = np.zeros(0, int), np.zeros(E + 1, int)
        self.ovf = inst.overlap.astype(np.float32)
        self.unav = inst.room_unavailable.astype(np.float32)
        self.time = np.full(E, -1) if time is None else np.array(time)
        self.room = np.full(E, -1) if room is None else np.array(room)
        self.occ = np.zeros((max(R, 1), T), dtype=np.float32)
        for e in np.where((self.time >= 0) & (self.room >= 0))[0]:
            self.occ[self.room[e], self.time[e]] += 1
        size, cap = inst.event_size, inst.room_capacity
        self.cap_pen = [np.maximum(size[e] - cap[rs], 0) / max(size[e], 1) * 1e-3 if len(rs) else np.zeros(0)
                        for e, rs in enumerate(inst.event_rooms)]

    def neighbours(self, e):
        return self.nb[self.nb_ptr[e]:self.nb_ptr[e + 1]]

    def option_costs(self, e, times=None):
        """(cost matrix [len(times), max(1,len(rooms))], times, rooms) for event e."""
        inst = self.inst
        times = inst.event_times[e] if times is None else times
        rooms = inst.event_rooms[e]
        nbt = self.time[self.neighbours(e)]
        nbt = nbt[nbt >= 0]
        ov = self.ovf[times]                                   # (Topt, T)
        cost = ov[:, nbt].sum(1, keepdims=True) if len(nbt) else np.zeros((len(times), 1), np.float32)
        if len(rooms):
            occ = self.occ[rooms].copy()                       # (Ropt, T)
            if self.time[e] >= 0 and self.room[e] >= 0:        # do not count the event itself
                hit = np.where(rooms == self.room[e])[0]
                occ[hit, self.time[e]] -= 1
            cost = cost + ov @ occ.T + self.unav[rooms][:, times].T + self.cap_pen[e][None, :]
        return cost, times, rooms

    def assign(self, e, t, r):
        if self.time[e] >= 0 and self.room[e] >= 0:
            self.occ[self.room[e], self.time[e]] -= 1
        self.time[e], self.room[e] = t, r
        if r >= 0:
            self.occ[r, t] += 1


def tabucol(inst, time, seed=0, max_iters=200_000, alpha=0.6, base=10):
    """TabuCol (Hertz & de Werra 1987) for instances without rooms (exam graph colouring).

    gamma[e, t] = number of neighbours of e whose time overlaps t. Each step moves the conflicting
    event with the best (lowest) change in conflicts to a new time; the old time is tabu for a while.
    """
    rng = np.random.default_rng(seed)
    E, T = inst.n_events, inst.n_times
    ovf = inst.overlap.astype(np.float32)
    allowed = np.zeros((E, T), dtype=bool)
    for e, ts in enumerate(inst.event_times):
        allowed[e, ts] = True
    st = State(inst)
    nbrs = [st.neighbours(e) for e in range(E)]
    gamma = np.zeros((E, T), dtype=np.float32)
    for e in range(E):
        gamma[nbrs[e]] += ovf[time[e]]
    time = time.copy()
    tabu = np.zeros((E, T), dtype=np.int64)
    idx = np.arange(E)
    cur = gamma[idx, time]
    total = cur.sum() / 2
    best_total, best_time = total, time.copy()
    for it in range(max_iters):
        if total == 0:
            break
        conf = np.where(cur > 0)[0]
        delta = gamma[conf] - cur[conf, None]
        delta[~allowed[conf]] = np.inf
        delta[np.arange(len(conf)), time[conf]] = np.inf
        blocked = (tabu[conf] > it) & (total + delta >= best_total)        # aspiration
        delta[blocked] = np.inf
        if not np.isfinite(delta).any():
            continue
        delta = delta + rng.random(delta.shape) * 1e-3
        k, t_new = np.unravel_index(np.argmin(delta), delta.shape)
        e = conf[k]
        t_old = time[e]
        nb = nbrs[e]
        gamma[nb] += ovf[t_new] - ovf[t_old]
        total += gamma[e, t_new] - cur[e]
        time[e] = t_new
        cur[nb] = gamma[nb, time[nb]]
        cur[e] = gamma[e, t_new]
        tabu[e, t_old] = it + int(alpha * len(conf)) + rng.integers(base)
        if total < best_total:
            best_total, best_time = total, time.copy()
    return best_time, it


def solve(inst, seed=0, max_steps=30_000, start=None):
    """Return (time, room, steps). Hard violations should be 0 unless the step limit is hit."""
    if inst.n_rooms == 0 and start is None:                     # exam colouring: TabuCol with restarts
        no_room = np.full(inst.n_events, -1)
        best, best_v, total_steps = None, np.inf, 0
        for attempt, (alpha, base) in enumerate([(0.6, 50), (1, 30), (0.6, 10), (2, 10)] * 3):
            rng = np.random.default_rng(seed * 100 + attempt)
            st = State(inst)
            n_opts = np.array([len(t) for t in inst.event_times])
            for e in np.lexsort((rng.random(inst.n_events), -inst.degree, n_opts)):
                cost, times, _ = st.option_costs(e)
                st.assign(e, times[np.argmin(cost[:, 0] + rng.random(len(times)) * 1e-4)], -1)
            time, steps = tabucol(inst, st.time, seed * 100 + attempt, 40_000, alpha, base)
            total_steps += steps
            v = check(inst, time, no_room)["total"]
            if v < best_v:
                best, best_v = time, v
            if v == 0:
                break
        return best, no_room, total_steps
    rng = np.random.default_rng(seed)
    st = State(inst) if start is None else State(inst, *start)
    E = inst.n_events
    noise = rng.random(E)

    # 1) greedy construction: few options + many neighbours first
    if start is None:
        n_opts = np.array([len(t) * max(len(r), 1) for t, r in zip(inst.event_times, inst.event_rooms)])
        for e in np.lexsort((noise, -inst.degree, n_opts)):
            cost, times, rooms = st.option_costs(e)
            cost = cost + rng.random(cost.shape) * 1e-4
            i, j = np.unravel_index(np.argmin(cost), cost.shape)
            st.assign(e, times[i], rooms[j] if len(rooms) else -1)

    # 2) min-conflicts repair with a tabu list (an event may not move straight back)
    tabu = {}                                   # event -> list of (time, room, until_step)
    steps = 0
    res, bad = check(inst, st.time, st.room, per_event=True)
    bad_list = list(np.where(bad)[0])
    while bad_list and steps < max_steps:
        if steps % 50 == 0:
            res, bad = check(inst, st.time, st.room, per_event=True)
            bad_list = list(np.where(bad)[0])
            if not bad_list:
                break
        e = bad_list[rng.integers(len(bad_list))]
        cost, times, rooms = st.option_costs(e)
        cur = np.where((times == st.time[e]))[0]
        if len(cur):
            cj = np.where(rooms == st.room[e])[0] if len(rooms) else [0]
            if len(cj) and cost[cur[0], cj[0]] < 0.5:          # this event is fine now
                bad_list.remove(e)
                steps += 1
                continue
            cost[cur[0], cj[0] if len(cj) else 0] = 1e9
        tabu[e] = [x for x in tabu.get(e, []) if x[2] >= steps]
        for t, r, _ in tabu[e]:
            ti = np.where(times == t)[0]
            rj = np.where(rooms == r)[0] if len(rooms) else [0]
            if len(ti) and len(rj):
                cost[ti[0], rj[0]] += 1000
        cost = cost + rng.random(cost.shape) * 1e-4
        i, j = np.unravel_index(np.argmin(cost), cost.shape)
        tabu[e].append((st.time[e], st.room[e], steps + 10))
        st.assign(e, times[i], rooms[j] if len(rooms) else -1)
        steps += 1
    return st.time.copy(), st.room.copy(), steps
