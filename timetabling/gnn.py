"""Graph neural network that reads a whole timetable as a graph.

Graph of one timetable
  * node  = event (lecture / class / exam). Features: its assigned time pattern (weeks, days,
            start, length), size, degree, allowed share, allowed days, room capacity ratio, dataset.
  * edges = (a) conflict edges of the instance  (these two events must not overlap)
            (b) same-room edges of the timetable (these two events were put in the same room)
  The model is NOT told whether two times overlap: it has to learn that from the raw time features.

Outputs
  * node head : probability that the event is involved in a hard violation
  * graph head: probability that the timetable has at least one hard violation (risk)

Pure PyTorch (index_add_ / scatter_reduce), so no extra graph library is needed.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATASETS = ["ITC-2007", "Udine", "Toronto", "ITC-2019"]
MAX_WEEKS, MAX_DAYS = 20, 7


# ====================================================================== features
def time_table(inst):
    """(T, 30) features of every time pattern: week bits, day bits, start, end, length."""
    T = inst.n_times
    w = ((inst.t_weeks[:, None] >> np.arange(MAX_WEEKS)) & 1).astype(np.float32)
    d = ((inst.t_days[:, None] >> np.arange(MAX_DAYS)) & 1).astype(np.float32)
    spd = float(inst.slots_per_day)
    s = inst.t_start / spd
    l = inst.t_length / spd
    return np.concatenate([w, d, np.stack([s, s + l, l], 1)], 1).astype(np.float32)


def static_table(inst):
    """(E, 14) features that do not depend on the timetable."""
    E, T = inst.n_events, inst.n_times
    allowed_days = np.zeros((E, MAX_DAYS), np.float32)
    for e, ts in enumerate(inst.event_times):
        mask = np.bitwise_or.reduce(inst.t_days[ts]) if len(ts) else 0
        allowed_days[e] = (mask >> np.arange(MAX_DAYS)) & 1
    share = np.array([len(ts) / T for ts in inst.event_times], np.float32)
    ds = np.zeros((E, len(DATASETS)), np.float32)
    ds[:, DATASETS.index(inst.dataset)] = 1
    base = np.stack([np.log1p(inst.event_size) / 6, np.log1p(inst.degree) / 6, share,
                     inst.needs_room.astype(np.float32)], 1).astype(np.float32)
    return np.concatenate([base, allowed_days, ds[:, :0]], 1), ds      # dataset one-hot kept separate


class InstanceGraph:
    """Everything about one instance that the GNN needs, pre-computed once."""

    def __init__(self, inst):
        self.inst = inst
        self.tfeat = time_table(inst)
        self.static, self.ds = static_table(inst)
        cap = inst.room_capacity.astype(np.float32)
        self.room_logcap = np.log1p(cap) / 6 if len(cap) else np.zeros(1, np.float32)
        self.room_cap = cap if len(cap) else np.ones(1, np.float32)
        e = inst.edges
        w = np.log1p(inst.edge_weight).astype(np.float32) / 5
        self.cedges = np.concatenate([e, e[:, ::-1]], 0).T.copy() if len(e) else np.zeros((2, 0), int)
        self.cw = np.concatenate([w, w]) if len(e) else np.zeros(0, np.float32)

    def node_features(self, time, room):
        has = room >= 0
        r = np.where(has, room, 0)
        size = self.inst.event_size.astype(np.float32)
        ratio = np.where(has, np.clip(size / np.maximum(self.room_cap[r], 1), 0, 3) / 3, 0)
        roomf = np.stack([has.astype(np.float32), np.where(has, self.room_logcap[r], 0), ratio], 1)
        return np.concatenate([self.tfeat[time], self.static, roomf, self.ds], 1).astype(np.float32)

    def room_edges(self, room):
        """Directed edges between all events that share a room."""
        ev = np.where(room >= 0)[0]
        if len(ev) < 2:
            return np.zeros((2, 0), int)
        order = ev[np.argsort(room[ev], kind="stable")]
        cuts = np.flatnonzero(np.diff(room[order])) + 1
        src, dst = [], []
        for grp in np.split(order, cuts):
            if len(grp) > 1:
                a, b = np.meshgrid(grp, grp, indexing="ij")
                m = a != b
                src.append(a[m]); dst.append(b[m])
        if not src:
            return np.zeros((2, 0), int)
        return np.stack([np.concatenate(src), np.concatenate(dst)])


N_NODE_FEATURES = 30 + 11 + 3 + len(DATASETS)
N_EDGE_FEATURES = 8   # conflict?, same room?, weight, share a day?, share a week?, interval gap, len src, len dst


def make_batch(items, device):
    """items: list of (InstanceGraph, time, room, node_label, graph_label). Returns a dict of tensors."""
    xs, eis, eas, ys, yn, ye, batch = [], [], [], [], [], [], []
    off = 0
    for g, (ig, time, room, bad, label) in enumerate(items):
        n = len(time)
        xs.append(ig.node_features(time, room))
        re = ig.room_edges(room)
        ce = ig.cedges
        ei = np.concatenate([ce, re], 1)
        eis.append(ei + off)
        ea = np.zeros((ei.shape[1], N_EDGE_FEATURES), np.float32)
        ea[: ce.shape[1], 0] = 1
        ea[: ce.shape[1], 2] = ig.cw
        ea[ce.shape[1]:, 1] = 1
        # relative time geometry of the two endpoints (the parts of the overlap rule, not the answer)
        inst = ig.inst
        ts, td = time[ei[0]], time[ei[1]]
        spd = float(inst.slots_per_day)
        ea[:, 3] = (inst.t_days[ts] & inst.t_days[td]) != 0
        ea[:, 4] = (inst.t_weeks[ts] & inst.t_weeks[td]) != 0
        gap = (np.maximum(inst.t_start[ts], inst.t_start[td])
               - np.minimum(inst.t_start[ts] + inst.t_length[ts], inst.t_start[td] + inst.t_length[td]))
        ea[:, 5] = np.clip(gap, -3, 3) / 3          # gap between the two intervals (slots); < 0 means they intersect
        ea[:, 6] = inst.t_length[ts] / spd
        ea[:, 7] = inst.t_length[td] / spd
        eas.append(ea)
        # edge label from the exact checker: this conflict / same-room pair really overlaps in time
        ye.append(inst.overlap[ts, td].astype(np.float32))
        yn.append(bad.astype(np.float32))
        ys.append(label)
        batch.append(np.full(n, g))
        off += n
    t = lambda a, dt=torch.float32: torch.as_tensor(np.concatenate(a), dtype=dt, device=device)
    return {"x": t(xs), "edge_index": torch.as_tensor(np.concatenate(eis, 1), dtype=torch.long, device=device),
            "edge_attr": t(eas), "y_node": t(yn), "y_edge": t(ye), "batch": t(batch, torch.long),
            "y": torch.as_tensor(np.array(ys, np.float32), device=device), "n_graphs": len(items)}


# ====================================================================== model
class MessageLayer(nn.Module):
    def __init__(self, hidden, n_raw):
        super().__init__()
        # message sees both endpoints (hidden state + raw time features) and the edge type
        self.msg = nn.Sequential(nn.Linear(2 * hidden + 2 * n_raw + N_EDGE_FEATURES, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden))
        self.upd = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h, raw, edge_index, edge_attr):
        src, dst = edge_index
        m = self.msg(torch.cat([h[dst], h[src], raw[dst], raw[src], edge_attr], 1)).to(h.dtype)
        agg_sum = torch.zeros_like(h).index_add_(0, dst, m)
        agg_max = torch.full_like(h, -1e4).scatter_reduce(0, dst[:, None].expand(-1, h.shape[1]), m,
                                                          reduce="amax", include_self=True)
        agg_max = torch.where(agg_max <= -1e4 + 1, torch.zeros_like(agg_max), agg_max)
        return self.norm(h + self.upd(torch.cat([h, agg_sum, agg_max], 1)).to(h.dtype))


class TimetableGNN(nn.Module):
    """Message-passing GNN with three heads: edge (pair clashes), node (event in a violation), graph (risk)."""

    def __init__(self, hidden=128, layers=4, dropout=0.1):
        super().__init__()
        self.n_raw = 30                                   # raw time features fed to every message
        self.inp = nn.Sequential(nn.Linear(N_NODE_FEATURES, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.layers = nn.ModuleList([MessageLayer(hidden, self.n_raw) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.node_head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        # edge head: does this pair of events clash? An event's score = max(own score, its edges' scores)
        self.edge_head = nn.Sequential(nn.Linear(2 * hidden + 2 * self.n_raw + N_EDGE_FEATURES, hidden), nn.ReLU(),
                                       nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 1))
        self.graph_head = nn.Sequential(nn.Linear(2 * hidden + 1, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.config = {"hidden": hidden, "layers": layers, "dropout": dropout}

    def forward(self, b):
        x, ei, ea, batch = b["x"], b["edge_index"], b["edge_attr"], b["batch"]
        raw = x[:, : self.n_raw]
        h = self.inp(x)
        for layer in self.layers:
            h = self.drop(layer(h, raw, ei, ea))
        h = h.float()
        src, dst = ei
        edge_logit = self.edge_head(torch.cat([h[dst], h[src], raw[dst], raw[src], ea], 1)).squeeze(1).float()
        own = self.node_head(h).squeeze(1).float()
        node_logit = own.scatter_reduce(0, dst, edge_logit, reduce="amax", include_self=True)
        self.last_edge_logit = edge_logit                 # used by the training loss and for explanations
        G = b["n_graphs"]
        cnt = torch.zeros(G, device=x.device).index_add_(0, batch, torch.ones_like(node_logit)).clamp(min=1)
        mean = torch.zeros(G, h.shape[1], device=x.device).index_add_(0, batch, h) / cnt[:, None]
        hmax = torch.full((G, h.shape[1]), -1e4, device=x.device).scatter_reduce(
            0, batch[:, None].expand(-1, h.shape[1]), h, reduce="amax", include_self=True)
        nmax = torch.full((G,), -1e4, device=x.device).scatter_reduce(0, batch, node_logit, reduce="amax",
                                                                      include_self=True)
        graph_logit = self.graph_head(torch.cat([mean, hmax, nmax[:, None]], 1)).squeeze(1)
        return graph_logit, node_logit


def loss_fn(graph_logit, node_logit, b, node_weight=1.0, pos_weight_node=10.0, edge_logit=None, edge_weight=1.0):
    """Graph loss + node loss (+ edge loss when the edge logits are given)."""
    lg = F.binary_cross_entropy_with_logits(graph_logit, b["y"])
    pw = torch.tensor(pos_weight_node, device=node_logit.device)
    ln = F.binary_cross_entropy_with_logits(node_logit, b["y_node"], pos_weight=pw)
    loss = lg + node_weight * ln
    if edge_logit is not None:
        le = F.binary_cross_entropy_with_logits(edge_logit, b["y_edge"], pos_weight=pw)
        loss = loss + edge_weight * le
    return loss, lg.item(), ln.item()


# ====================================================================== batching helpers
def node_budget_batches(sizes, budget, rng=None):
    """Group sample indices so that each batch has at most `budget` nodes."""
    idx = np.arange(len(sizes))
    if rng is not None:
        rng.shuffle(idx)
    batches, cur, n = [], [], 0
    for i in idx:
        if cur and n + sizes[i] > budget:
            batches.append(cur); cur, n = [], 0
        cur.append(i); n += sizes[i]
    if cur:
        batches.append(cur)
    return batches


def sample_cost(sample):
    """Rough memory cost of one graph: nodes * 8 + conflict edges + same-room edges."""
    ig, time, room = sample[0], sample[1], sample[2]
    has = room[room >= 0]
    room_pairs = int((np.bincount(has) ** 2).sum()) if len(has) else 0
    return len(time) * 8 + ig.cedges.shape[1] + room_pairs


@torch.no_grad()
def predict(model, samples, device, budget=250_000):
    """samples: list of (InstanceGraph, time, room, bad, label). Returns (graph_prob, list of node_prob)."""
    model.eval()
    gp, npb = np.zeros(len(samples)), [None] * len(samples)
    sizes = [sample_cost(s) for s in samples]
    for bidx in node_budget_batches(sizes, budget):
        b = make_batch([samples[i] for i in bidx], device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(str(device) == "cuda")):
            gl, nl = model(b)
        gp[bidx] = torch.sigmoid(gl.float()).cpu().numpy()
        probs = torch.sigmoid(nl.float()).cpu().numpy()
        bt = b["batch"].cpu().numpy()
        for k, i in enumerate(bidx):
            npb[i] = probs[bt == k]
    return gp, npb


def save_model(model, path, extra=None):
    torch.save({"state_dict": model.state_dict(), "config": model.config, "extra": extra or {}}, path)


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = TimetableGNN(**ck["config"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck.get("extra", {})
