"""Timetable Conflict Checker: Streamlit app.

Run from the Final folder:
    python -m streamlit run app.py
(`python app.py` also works: it restarts itself through Streamlit.)
"""
import os
# Anaconda ships its own Intel OpenMP runtime; pip-installed torch/easyocr bring a second copy.
# Without this, loading both crashes with "OMP: Error #15". Widely used workaround.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# 1) Clear message when the wrong Python environment is selected.
_missing = [m for m in ["numpy", "pandas", "sklearn", "torch", "streamlit", "joblib", "altair"]
            if importlib.util.find_spec(m) is None]
if _missing:
    sys.exit(f"\nThis Python ({sys.executable}) is missing: {', '.join(_missing)}.\n"
             f"Use the Python that has the project packages (Anaconda base), or install them:\n"
             f"    {sys.executable} -m pip install -r {ROOT / 'requirements.txt'}\n")

# 2) `python app.py` (e.g. VS Code's Run button): restart the file through Streamlit.
if __name__ == "__main__":
    from streamlit.runtime import exists as _inside_streamlit
    if not _inside_streamlit():
        sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve()),
                                  "--server.showEmailPrompt", "false"], cwd=str(ROOT)))

import altair as alt                                                          # noqa: E402
import numpy as np                                                            # noqa: E402
import pandas as pd                                                           # noqa: E402
import streamlit as st                                                        # noqa: E402

sys.path.insert(0, str(ROOT))

from timetabling.core import CONFLICT_TYPES, check, list_violations          # noqa: E402
from timetabling.features import timetable_features                         # noqa: E402
from timetabling.generate import inject_mistake                              # noqa: E402
from timetabling.gnn import InstanceGraph, load_model, predict              # noqa: E402
from timetabling.loaders import load_all, load_cbctt, load_itc2019, load_toronto  # noqa: E402
from timetabling.solver import solve                                         # noqa: E402

st.set_page_config(page_title="Timetable checker", page_icon="🗓️", layout="wide")

# ====================================================================== look and feel
INK, MUTED, GRID, BLUE, PALE, RED, GREEN = "#1B2A41", "#4A5B73", "#D5DEEA", "#2F5D8A", "#DCE7F3", "#B42318", "#1E7F5C"
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

RULES = {
    "conflict": ("Clashing events", "Two events that share a teacher, a curriculum or students overlap in time."),
    "room": ("Double-booked rooms", "Two events use the same room at the same time."),
    "unavailable": ("Forbidden times", "An event is placed in a period it is not allowed to use."),
    "room_unavailable": ("Closed or unsuitable rooms", "A room is used while closed, or is not allowed for the event."),
}
DATASET_TEXT = {
    "ITC-2007": "curriculum-based course timetabling (ITC-2007, University of Udine)",
    "Udine": "curriculum-based course timetabling (Udine benchmark collection)",
    "Toronto": "exam timetabling (Toronto benchmark)",
    "ITC-2019": "university class timetabling (ITC-2019)",
}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@75..100,500..800&family=Public+Sans:wght@400;500;600;700;800&display=swap');
html, body, .stApp, .stMarkdown, button, input, select, textarea, [data-testid="stSidebar"]
    {{ font-family: 'Public Sans', system-ui, -apple-system, 'Segoe UI', sans-serif; }}
/* keep Streamlit's icon font: icons are ligatures and show as words (keyboard_double_arrow) otherwise */
[data-testid="stIconMaterial"], [class*="material-symbols"], [class*="material-icons"]
    {{ font-family: "Material Symbols Rounded", "Material Symbols Outlined", "Material Icons" !important; }}
.block-container {{ padding-top: 3.6rem; padding-bottom: 3rem; max-width: 1320px; }}
/* display face: Archivo, slightly condensed, like printed timetable boards */
h1, h2, h3, .tt-title, .verdict .big, .verdict .n, .meter .val, .side-status .v, .brand .name, .spec b
    {{ font-family: 'Archivo', 'Public Sans', system-ui, sans-serif !important; font-stretch: 87%; }}
h1, h2, h3 {{ color: {INK}; letter-spacing: -0.01em; }}
h3 {{ font-weight: 700; font-size: 1.3rem; margin: .2rem 0 0; padding: 0; }}
.tt-head {{ display: flex; align-items: flex-end; justify-content: space-between; gap: 2rem; flex-wrap: wrap;
           padding-bottom: 1rem; }}
.tt-title {{ font-size: 2.6rem; font-weight: 800; color: {INK}; line-height: 1; margin: 0; letter-spacing: -0.02em; }}
.tt-sub, .stMarkdown p.tt-sub {{ color: {MUTED}; font-size: .95rem; margin: .5rem 0 0; }}
.spec {{ display: flex; gap: 1.6rem; margin: 0; }}
.spec div {{ color: {MUTED}; font-size: .8rem; line-height: 1.2; }}
.spec b {{ display: block; color: {INK}; font-size: 1.35rem; font-weight: 700; font-variant-numeric: tabular-nums; }}
.sec-head {{ display: flex; align-items: baseline; justify-content: space-between; gap: 1rem; flex-wrap: wrap;
            margin: .6rem 0 .2rem; }}

.verdict {{ display: flex; background: #fff; border: 1px solid {GRID}; border-radius: 8px;
           margin: 1.2rem 0 1.6rem; overflow: hidden; }}
.verdict .band {{ width: 10px; flex: none; }}
.verdict .main {{ padding: 1.05rem 1.4rem; flex: 1.15; }}
.verdict .big {{ font-size: 1.55rem; font-weight: 800; line-height: 1.2; }}
.verdict .small {{ color: {MUTED}; margin-top: .3rem; font-size: .93rem; }}
.verdict .rules {{ display: grid; grid-template-columns: repeat(4, 1fr); flex: 2; border-left: 1px solid {GRID}; }}
.verdict .rule {{ padding: .95rem 1.1rem; border-left: 1px solid #EDF1F6; }}
.verdict .rule:first-child {{ border-left: none; }}
.verdict .n {{ font-size: 1.6rem; font-weight: 700; font-variant-numeric: tabular-nums; color: {INK}; }}
.verdict .rule.hit .n {{ color: {RED}; }}
.verdict .l {{ font-size: .84rem; color: {MUTED}; line-height: 1.3; }}

.panel {{ background: #fff; border: 1px solid {GRID}; border-radius: 8px; padding: 1.05rem 1.25rem; }}
.opinion {{ display: grid; grid-template-columns: 1fr 1fr 1.15fr; gap: 2rem; align-items: start;
           background: #fff; border: 1px solid {GRID}; border-radius: 8px; padding: 1.1rem 1.4rem; margin: .4rem 0 1.6rem; }}
.opinion .note {{ border-top: none; border-left: 1px solid #EDF1F6; padding: 0 0 0 1.4rem; margin: 0; }}
.meter {{ margin: 0; }}
.meter .top {{ display: flex; justify-content: space-between; align-items: baseline; }}
.meter .name {{ font-weight: 600; color: {INK}; }}
.meter .val {{ font-size: 1.45rem; font-weight: 800; font-variant-numeric: tabular-nums; }}
.meter .track {{ height: 8px; background: #EDF1F6; border-radius: 4px; margin-top: .35rem; overflow: hidden; }}
.meter .fill {{ height: 100%; border-radius: 4px; }}
.meter .hint {{ color: {MUTED}; font-size: .83rem; margin-top: .3rem; }}
.note {{ color: {MUTED}; font-size: .86rem; border-top: 1px solid #EDF1F6; padding-top: .7rem; margin-top: .3rem; }}
.legend {{ display: flex; gap: 1.2rem; color: {MUTED}; font-size: .84rem; margin: 0; }}
.legend span::before {{ content: ""; display: inline-block; width: 11px; height: 11px; border-radius: 3px;
                       margin-right: .4rem; vertical-align: -1px; background: var(--c); }}
[data-testid="stSidebar"] {{ background: #fff; border-right: 1px solid {GRID}; }}
@media (min-width: 900px) {{ section[data-testid="stSidebar"] {{ width: 330px !important; min-width: 330px !important; }} }}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{ padding-top: 1.2rem; }}
.brand {{ display: flex; gap: .8rem; align-items: center; margin-bottom: .35rem; }}
.brand .mark {{ display: grid; grid-template-columns: repeat(3, 9px); gap: 3px; flex: none; }}
.brand .mark i {{ width: 9px; height: 9px; border-radius: 2px; background: {PALE}; }}
.brand .mark i.b {{ background: {BLUE}; }}
.brand .mark i.r {{ background: {RED}; }}
.brand .name {{ font-size: 1.2rem; font-weight: 800; color: {INK}; line-height: 1.1; }}
.brand .tag {{ font-size: .8rem; color: {MUTED}; }}
.side-intro {{ color: {MUTED}; font-size: .86rem; line-height: 1.45; margin: .2rem 0 .3rem; }}
.side-head {{ font-size: .95rem; font-weight: 700; color: {INK}; margin: 1.1rem 0 .1rem;
             padding-top: .9rem; border-top: 1px solid #EDF1F6; }}
.side-card {{ background: #F7F9FC; border: 1px solid {GRID}; border-radius: 8px; padding: .7rem .85rem;
             font-size: .84rem; color: {MUTED}; margin: .5rem 0 .2rem; }}
.side-card .row {{ display: flex; justify-content: space-between; padding: .12rem 0; }}
.side-card b {{ color: {INK}; font-weight: 600; font-variant-numeric: tabular-nums; }}
.side-status {{ border-left: 5px solid var(--c); background: #F7F9FC; border-radius: 6px;
               padding: .65rem .85rem; margin-top: .4rem; font-size: .86rem; color: {MUTED}; }}
.side-status .v {{ font-weight: 800; color: var(--c); font-size: 1rem; }}
.side-foot {{ color: {MUTED}; font-size: .78rem; margin-top: 1.4rem; line-height: 1.45; }}
/* source picker: radio options as selectable cards. The direct child of the radio group is the
   option (a <label> in Streamlit 1.58, a wrapper <div> with label + caption in 1.67), so style that. */
[data-testid="stSidebar"] .st-key-source, [data-testid="stSidebar"] .st-key-source .stRadio {{ width: 100% !important; }}
[data-testid="stSidebar"] .st-key-source [role="radiogroup"] {{ gap: .4rem; width: 100%; }}
[data-testid="stSidebar"] .st-key-source [role="radiogroup"] > * {{ width: 100%; margin: 0; box-sizing: border-box;
    border: 1px solid {GRID}; border-radius: 8px; padding: .55rem .7rem; background: #fff; }}
[data-testid="stSidebar"] .st-key-source [role="radiogroup"] > *:hover {{ border-color: {BLUE}; }}
[data-testid="stSidebar"] .st-key-source [role="radiogroup"] > *:has(input:checked) {{
    border-color: {BLUE}; background: #EEF4FA; box-shadow: inset 3px 0 0 {BLUE}; }}
[data-testid="stSidebar"] .st-key-source [role="radiogroup"] > *:has(input:focus-visible) {{
    outline: 2px solid {BLUE}; outline-offset: 2px; }}
[data-testid="stSidebar"] .st-key-source [data-testid="stRadioCaption"] {{ padding-left: 1.75rem; margin-top: -.1rem; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 1.6rem; border-bottom: 1px solid {GRID}; }}
.stTabs [data-baseweb="tab"] {{ padding: .55rem 0; font-weight: 600; }}
@media (max-width: 900px) {{ .opinion {{ grid-template-columns: 1fr; gap: 1rem; }}
    .opinion .note {{ border-left: none; padding: 0; }} .verdict {{ flex-direction: column; }} .verdict .rules {{ border-left: none;
    border-top: 1px solid {GRID}; grid-template-columns: repeat(2, 1fr); }} }}
</style>
""", unsafe_allow_html=True)


# ====================================================================== cached resources
@st.cache_resource(show_spinner="Loading the 67 benchmark instances")
def benchmark():
    insts, sols = load_all(ROOT / "data", verbose=False)
    return {i.name: i for i in insts}, sols


@st.cache_resource(show_spinner="Loading the trained models")
def models():
    gnn = load_model(ROOT / "models" / "gnn.pt", "cpu")[0] if (ROOT / "models" / "gnn.pt").exists() else None
    hgb, path = None, ROOT / "models" / "baseline_histgradientboosting.joblib"
    if path.exists():
        import joblib
        hgb = joblib.load(path)
    return gnn, hgb


@st.cache_data(show_spinner=False, max_entries=8)
def read_uploaded(files, first_day):
    """Read uploaded timetable files once; Streamlit reruns the page on every click."""
    from timetable_import import read_timetable
    tmp = Path(tempfile.mkdtemp())
    paths = []
    for name, data in files:
        (tmp / name).write_bytes(data)
        paths.append(tmp / name)
    return read_timetable(paths, first_day=first_day)


def save_uploads(files):
    tmp = Path(tempfile.mkdtemp())
    paths = []
    for f in files:
        p = tmp / f.name
        p.write_bytes(f.getvalue())
        paths.append(p)
    return paths


def load_uploaded_problem(files):
    paths = save_uploads(files)
    by_ext = {p.suffix.lower(): p for p in paths}
    if ".ctt" in by_ext:
        return load_cbctt(by_ext[".ctt"], "ITC-2007")
    if ".ectt" in by_ext:
        return load_cbctt(by_ext[".ectt"], "Udine")
    if ".xml" in by_ext:
        return load_itc2019(by_ext[".xml"])
    if ".crs" in by_ext and ".stu" in by_ext:
        return load_toronto(by_ext[".crs"])
    st.error("This file type is not supported. Upload a .ctt, .ectt or ITC-2019 .xml file, "
             "or a Toronto .crs file together with its .stu file.")
    st.stop()


# ====================================================================== drawing helpers
def meter(name, value, hint):
    color = RED if value >= 0.5 else BLUE
    return (f'<div class="meter"><div class="top"><span class="name">{name}</span>'
            f'<span class="val" style="color:{color}">{value:.0%}</span></div>'
            f'<div class="track"><div class="fill" style="width:{max(value, 0.01) * 100:.1f}%;background:{color}"></div></div>'
            f'<div class="hint">{hint}</div></div>')


def verdict_html(res, n_events):
    ok = res["total"] == 0
    band = GREEN if ok else RED
    big = "Valid timetable" if ok else f"{res['total']} hard {'violation' if res['total'] == 1 else 'violations'} found"
    small = (f"The exact checker tested all {n_events:,} events against every hard rule."
             if ok else "Checked exactly against every hard rule. Clashing cells are red on the week board.")
    rules = "".join(
        f'<div class="rule{" hit" if res[k] else ""}"><div class="n">{res[k]}</div><div class="l">{RULES[k][0]}</div></div>'
        for k in CONFLICT_TYPES)
    return (f'<div class="verdict"><div class="band" style="background:{band}"></div>'
            f'<div class="main"><div class="big" style="color:{band}">{big}</div><div class="small">{small}</div></div>'
            f'<div class="rules">{rules}</div></div>')


def board_data(inst, time, room, bad, node_p):
    """One row per (column, row) cell of the week board."""
    hourly = inst.slots_per_day > 24                       # ITC-2019: 5-minute slots -> hours
    weekly = inst.n_weeks > 1 and not hourly               # Toronto: several exam weeks
    recs = []
    slot_names = inst.meta.get("slot_names")
    day_names = inst.meta.get("day_names") or DAYS
    for e in range(inst.n_events):
        t = time[e]
        days = [d for d in range(inst.n_days) if inst.t_days[t] >> d & 1]
        if hourly:
            s, en = int(inst.t_start[t]) * 5, int(inst.t_start[t] + inst.t_length[t]) * 5
            rows = list(range(s // 60, max(s // 60 + 1, -(-en // 60))))
            labels = [f"{h:02d}:00" for h in rows]
        else:
            rows = list(range(int(inst.t_start[t]), int(inst.t_start[t] + inst.t_length[t])))
            labels = [slot_names[r] if slot_names else f"P{r + 1}" for r in rows]
        week = int(np.log2(inst.t_weeks[t])) if weekly else 0
        for d in days:
            col = f"W{week + 1} {DAYS[d]}" if weekly else day_names[d]
            for r, lab in zip(rows, labels):
                recs.append({"col": col, "col_key": week * 7 + d, "row": r, "slot": lab,
                             "event": inst.event_names[e], "bad": bool(bad[e]), "p": float(node_p[e])})
    df = pd.DataFrame(recs)
    if df.empty:
        return df, [], []
    agg = df.groupby(["col", "col_key", "row", "slot"]).agg(
        events=("event", "size"), clash=("bad", "any"), risk=("p", "max"),
        names=("event", lambda s: ", ".join(list(s)[:6]) + (f" and {len(s) - 6} more" if len(s) > 6 else ""))
    ).reset_index()
    agg["clashing"] = df[df.bad].groupby(["col", "row"])["event"].apply(lambda s: ", ".join(s)).reindex(
        pd.MultiIndex.from_frame(agg[["col", "row"]])).fillna("").values
    cols = agg.sort_values("col_key")["col"].unique().tolist()
    rows = agg.sort_values("row")["slot"].unique().tolist()
    return agg, cols, rows


def week_board(inst, time, room, bad, node_p, height=None):
    agg, cols, rows = board_data(inst, time, room, bad, node_p)
    if agg.empty:
        st.info("This timetable has no events to show.")
        return
    hi = max(float(agg["events"].quantile(0.95)), 1.0)
    base = alt.Chart(agg).encode(
        x=alt.X("col:N", sort=cols, title=None, axis=alt.Axis(orient="top", labelAngle=0, labelFontSize=14, labelFont="Archivo",
                                                              labelFontWeight=600, labelColor=INK, ticks=False,
                                                              domain=False, labelPadding=8)),
        y=alt.Y("slot:N", sort=rows, title=None, axis=alt.Axis(labelFontSize=11, labelColor=MUTED, ticks=False,
                                                               domain=False, labelPadding=8)),
    )
    tooltip = [alt.Tooltip("col:N", title="Day"), alt.Tooltip("slot:N", title="Slot"),
               alt.Tooltip("events:Q", title="Events"), alt.Tooltip("names:N", title="Events here"),
               alt.Tooltip("clashing:N", title="In a violation"),
               alt.Tooltip("risk:Q", title="Highest GNN score", format=".2f")]
    cells = base.mark_rect(cornerRadius=4, stroke="#F3F6FA", strokeWidth=3).encode(
        color=alt.condition("datum.clash", alt.value(RED),
                            alt.Color("events:Q", legend=None,
                                      scale=alt.Scale(domain=[0, hi], range=[PALE, BLUE], clamp=True))),
        tooltip=tooltip)
    labels = base.mark_text(fontSize=15, fontWeight=700, font="Archivo").encode(
        text="events:Q",
        color=alt.condition(f"datum.clash || datum.events > {hi * 0.55}", alt.value("white"), alt.value(INK)),
        tooltip=tooltip)
    h = height or max(240, (46 if len(rows) <= 12 else 30) * len(rows))
    st.altair_chart((cells + labels).properties(height=h).configure_view(strokeWidth=0)
                    .configure(background="transparent", font="Public Sans"), width="stretch")


def violation_table(inst, time, room):
    rows = []
    for line in list_violations(inst, time, room, limit=25):
        kind, text = line.split(":", 1)
        base_kind = kind.split(" (")[0]
        reason = kind[len(base_kind):].strip(" ()")
        rows.append({"Rule": RULES.get(base_kind, (base_kind,))[0], "Why linked": reason or "",
                     "Details": text.strip()})
    return pd.DataFrame(rows)


# ====================================================================== sidebar: choose a timetable
def side_head(text):
    st.sidebar.markdown(f'<div class="side-head">{text}</div>', unsafe_allow_html=True)


def side_card(rows):
    st.sidebar.markdown('<div class="side-card">' + "".join(
        f'<div class="row"><span>{k}</span><b>{v}</b></div>' for k, v in rows) + "</div>", unsafe_allow_html=True)


mark = "".join(f'<i class="{c}"></i>' for c in ["b", "", "b", "", "b", "r", "b", "", ""])
st.sidebar.markdown(f'<div class="brand"><div class="mark">{mark}</div><div>'
                    f'<div class="name">Timetable checker</div><div class="tag">Final exam project</div></div></div>'
                    '<div class="side-intro">Find broken rules in a university timetable, see which events the '
                    'GNN suspects, and repair it.</div>', unsafe_allow_html=True)

side_head("What do you want to check?")
source = st.sidebar.radio("What do you want to check?", key="source", label_visibility="collapsed",
                          options=["A benchmark timetable", "My problem file", "My timetable (Excel, PDF or image)"],
                          captions=["67 real instances from 4 datasets", ".ctt, .ectt, .xml, or .crs with .stu",
                                    "Excel is read exactly, images with OCR"])

inst = time = room = None
truth_k = None
if source == "A benchmark timetable":
    by_name, sols = benchmark()
    side_head("Instance")
    ds = st.sidebar.selectbox("Dataset", ["ITC-2007", "Udine", "Toronto", "ITC-2019"],
                              help="Four real benchmark families, 67 instances in total.")
    names = [n for n, i in by_name.items() if i.dataset == ds]
    name = st.sidebar.selectbox("Instance", names)
    inst = by_name[name]
    side_head("Timetable")
    mode = st.sidebar.segmented_control("Timetable", ["Stored sample", "Add mistakes"],
                                        default="Stored sample", label_visibility="collapsed") or "Stored sample"
    if mode == "Stored sample":
        d = np.load(ROOT / "data" / "generated" / "graphs" / f"{name}.npz")
        s = st.sidebar.number_input("Sample number", 0, len(d["k"]) - 1, 0,
                                    help="Each instance has 160 timetables with 0 to 6 injected mistakes.")
        time, room = d["time"][s].astype(int), d["room"][s].astype(int)
        truth_k = int(d["k"][s])
    else:
        k = st.sidebar.slider("Mistakes to add", 0, 10, 2)
        seed = st.sidebar.number_input("Random seed", 0, 10_000, 0)
        truth_k = k
        key = ("solved", name, seed)
        if key not in st.session_state:
            with st.spinner("Building a valid timetable"):
                st.session_state[key] = sols[name] if name in sols else solve(inst, seed=seed)[:2]
        time, room = (np.array(a) for a in st.session_state[key])
        rng = np.random.default_rng(seed)
        for _ in range(k):
            inject_mistake(inst, time, room, rng)

elif source == "My problem file":
    side_head("Upload")
    files = st.sidebar.file_uploader("Problem file", accept_multiple_files=True,
                                     help=".ctt, .ectt, ITC-2019 .xml, or Toronto .crs + .stu")
    side_head("Timetable")
    k = st.sidebar.slider("Mistakes to add", 0, 10, 2)
    truth_k = k
    if not files:
        st.markdown('<div class="tt-title">Check your own problem file</div>'
                    '<p class="tt-sub" style="max-width:70ch">Upload a .ctt, .ectt or ITC-2019 .xml file, or a Toronto .crs file with its '
                    '.stu file. The solver builds a valid timetable, adds the mistakes you choose, and the page shows '
                    'whether the checker and the GNN find them.</p>', unsafe_allow_html=True)
        st.stop()
    inst = load_uploaded_problem(files)
    with st.spinner("Building a valid timetable"):
        time, room, _ = solve(inst, seed=0)
    rng = np.random.default_rng(0)
    for _ in range(k):
        inject_mistake(inst, time, room, rng)

else:
    side_head("Upload")
    files = st.sidebar.file_uploader("Timetable file", type=["xlsx", "pdf", "png", "jpg", "jpeg"],
                                     accept_multiple_files=True,
                                     help="An Excel file (.xlsx) is read exactly. Images and scans are read with OCR, which can misread small text.")
    first_day = st.sidebar.selectbox("First day of the week", ["Sunday", "Saturday", "Monday"],
                                     help="Used when the day names are written as rotated text that OCR cannot "
                                          "read: the day blocks are then named in order from this day.")
    st.sidebar.caption("Two layouts are read. A department table with one row per group and hours across the "
                       "top (like the EPU weekly table). Or one grid per group, with days across the top and "
                       "periods down the left, and course, teacher and room in each cell.")
    if not files:
        st.markdown('<div class="tt-title">Check a real timetable</div>'
                    '<p class="tt-sub" style="max-width:70ch">Upload a department weekly table (one row per group, hours '
                    'across the top) or the timetables of single groups. Excel files are read exactly, text PDFs '
                    'directly, and screenshots or scans with OCR. Try the files in the samples folder: they contain '
                    'two planted clashes.</p>', unsafe_allow_html=True)
        st.stop()
    import importlib
    import timetable_import
    if not hasattr(timetable_import, "TimetableReadError"):   # module loaded before an update: reload it
        importlib.reload(timetable_import)
    from timetable_import import TimetableReadError, read_timetable
    from timetabling.imported import records_to_generic
    try:
        with st.spinner("Reading the timetable. OCR of a full department table can take one to two minutes."):
            recs = read_uploaded(tuple((f.name, f.getvalue()) for f in files), first_day)
    except TimetableReadError as err:
        st.markdown('<div class="tt-title">This file could not be read as a timetable</div>', unsafe_allow_html=True)
        st.error("No page has a weekly grid that the reader understands.\n\n"
                 + "\n".join(f"- {p}" for p in err.problems))
        st.markdown("**Layouts the reader understands**\n\n"
                    "- A department table: one row per group (Sem3 GA ...), hours across the top (8.30-9.30 ...), "
                    "days as blocks of rows, and cells such as *Course (Teacher + Teacher) Hall 5*. "
                    "Upload it as Excel (.xlsx) if you can: then every cell is read exactly.\n"
                    "- One grid per group: day names across the top or down the left, period labels (P1) or start "
                    "times (08:30) on the other side, and course, teacher and room in each cell.\n\n"
                    "Day names in other languages are not supported yet.")
        with st.expander("Text the reader found in the file"):
            for i, t in enumerate(err.seen_text, 1):
                st.text(f"Page {i}: {t[:600] or '(no text)'}")
        st.stop()
    if recs.attrs.get("skipped"):
        st.sidebar.warning("Some pages were skipped:\n\n" + "\n".join(f"- {p}" for p in recs.attrs["skipped"]))
    if recs.empty:
        st.error("No lectures were found. Check that the file has day names across the top and period labels on the left.")
        st.stop()
    with st.sidebar.expander(f"{len(recs)} lectures read from the file"):
        st.dataframe(recs[["group", "day_name", "period_label", "course", "teacher", "room"]], hide_index=True)
    st.sidebar.caption("OCR can misread names. Open the list above to see what was read before trusting a clash.")
    inst, time, room = records_to_generic(recs)
    names = ", ".join(f.name for f in files)
    inst.meta["label"] = names if len(names) <= 48 else f"{len(files)} uploaded files"
    inst.dataset_label = (f"timetable read from the uploaded file: {recs['group'].nunique()} groups, "
                          f"{recs['day'].nunique()} days, "
                          f"{len({t for v in recs['teacher'] for t in str(v).split(' + ') if t})} teachers")


# ====================================================================== page
res, bad = check(inst, time, room, per_event=True)
gnn, hgb = models()
ig = InstanceGraph(inst)
if gnn is not None:
    gp, nps = predict(gnn, [(ig, time, room, bad, float(res["total"] > 0))], "cpu")
    gnn_risk, node_p = float(gp[0]), nps[0]
else:
    gnn_risk, node_p = None, np.zeros(inst.n_events)
base_risk = float(hgb.predict_proba(pd.DataFrame([timetable_features(inst, time, room)]))[0, 1]) if hgb else None

# sidebar: result summary, always visible while changing the inputs
side_head("Result")
_c = GREEN if res["total"] == 0 else RED
_v = "Valid" if res["total"] == 0 else f"{res['total']} {'violation' if res['total'] == 1 else 'violations'}"
_lines = [f"Events in a violation: {int(bad.sum()):,}"]
if gnn_risk is not None:
    _lines.append(f"GNN risk: {gnn_risk:.0%}")
if truth_k is not None:
    _lines.append(f"Mistakes injected: {truth_k}")
st.sidebar.markdown(f'<div class="side-status" style="--c:{_c}"><div class="v">{_v}</div>'
                    + "<br>".join(_lines) + "</div>", unsafe_allow_html=True)
st.sidebar.markdown('<div class="side-foot">The verdict comes from the exact checker. '
                    'The GNN was tested on 17 unseen instances (ROC AUC 0.996).</div>', unsafe_allow_html=True)

kind = getattr(inst, "dataset_label", None) or DATASET_TEXT[inst.dataset]
_title = inst.meta.get("label", inst.name) if inst.name == "imported" else inst.name
_spec = "".join(f"<div><b>{v}</b>{k}</div>" for k, v in [
    ("events", f"{inst.n_events:,}"), ("rooms", f"{inst.n_rooms:,}"),
    ("time patterns", f"{inst.n_times:,}"), ("must-not-overlap pairs", f"{len(inst.edges):,}")])
st.markdown(f'<div class="tt-head"><div><div class="tt-title">{_title}</div>'
            f'<div class="tt-sub">{kind[0].upper() + kind[1:]}</div></div><div class="spec">{_spec}</div></div>',
            unsafe_allow_html=True)

tab_check, tab_results, tab_data = st.tabs(["Check timetable", "Model performance", "Datasets"])

with tab_check:
    st.markdown(verdict_html(res, inst.n_events), unsafe_allow_html=True)

    st.markdown(f'<div class="sec-head"><h3>Week board</h3><div class="legend">'
                f'<span style="--c:{PALE}">few events</span><span style="--c:{BLUE}">many events</span>'
                f'<span style="--c:{RED}">contains a violation</span></div></div>', unsafe_allow_html=True)
    week_board(inst, time, room, bad, node_p)

    st.markdown('<div class="sec-head"><h3>Model opinion</h3></div>', unsafe_allow_html=True)
    html = '<div class="opinion">'
    if gnn_risk is not None:
        html += meter("Graph neural network", gnn_risk, "Reads the timetable as a graph of events, conflicts and rooms.")
    if base_risk is not None:
        html += meter("Summary-feature model", base_risk, "HistGradientBoosting on crowding statistics, as in the Midterm.")
    html += ('<div class="note">A risk score is a probability, not a proof. The verdict above comes from the '
             'exact checker. Use the scores to see where to look first.</div></div>')
    st.markdown(html, unsafe_allow_html=True)

    st.markdown("### Where the problems are")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("**Exact checker**")
        if res["total"] == 0:
            st.success("No rule is broken.")
        else:
            st.dataframe(violation_table(inst, time, room), hide_index=True, width="stretch",
                         height=min(35 * (min(res["total"], 25) + 1) + 3, 360),
                         column_config={"Rule": st.column_config.TextColumn(width="small"),
                                        "Why linked": st.column_config.TextColumn(width="small"),
                                        "Details": st.column_config.TextColumn(width="large")})
    with c2:
        st.markdown("**Events the GNN finds most suspicious**")
        order = np.argsort(-node_p)[:12]
        st.dataframe(pd.DataFrame({
            "Event": [inst.event_names[e] for e in order],
            "Time": [inst.describe_time(time[e]) for e in order],
            "Room": [inst.room_names[room[e]] if room[e] >= 0 else "none" for e in order],
            "GNN score": node_p[order],
            "Really in a violation": bad[order],
        }), hide_index=True, width="stretch", height=360, column_config={
            "GNN score": st.column_config.ProgressColumn(format="%.2f", min_value=0.0, max_value=1.0),
            "Really in a violation": st.column_config.CheckboxColumn(),
        })

    st.markdown("### Repair")
    st.caption("The solver starts from this timetable and moves only the events that break a rule.")
    if st.button("Repair timetable", type="primary", disabled=res["total"] == 0):
        with st.spinner("Repairing"):
            t2, r2, steps = solve(inst, seed=0, start=(time, room))
        st.session_state["repair"] = (inst.name, t2, r2, steps)
    rep_state = st.session_state.get("repair")
    if rep_state and rep_state[0] == inst.name and res["total"] > 0:
        _, t2, r2, steps = rep_state
        res2, bad2 = check(inst, t2, r2, per_event=True)
        moved = np.where((t2 != time) | (r2 != room))[0]
        if res2["total"] == 0:
            st.success(f"Repaired. 0 hard violations remain. {len(moved)} of {inst.n_events:,} events moved "
                       f"after {steps} solver steps.")
        else:
            st.warning(f"{res2['total']} violations remain after {steps} solver steps. The solver could not fix every "
                       "rule. Some instances, such as Udine DDS1, are too hard for it.")
        a, b = st.columns([1, 1.3], gap="large")
        with a:
            st.dataframe(pd.DataFrame({
                "Event": [inst.event_names[e] for e in moved[:60]],
                "Before": [f"{inst.describe_time(time[e])}, {inst.room_names[room[e]] if room[e] >= 0 else 'no room'}" for e in moved[:60]],
                "After": [f"{inst.describe_time(t2[e])}, {inst.room_names[r2[e]] if r2[e] >= 0 else 'no room'}" for e in moved[:60]],
            }), hide_index=True, width="stretch")
        with b:
            week_board(inst, t2, r2, bad2, np.zeros(inst.n_events), height=None)

with tab_results:
    rep = ROOT / "reports"
    if not (rep / "test_results.csv").exists():
        st.info("No results yet. Run scripts/train_all.py to train the models.")
    else:
        st.markdown("### Held-out instances")
        st.caption("17 instances from all four datasets were never used for training or model selection.")
        results = pd.read_csv(rep / "test_results.csv")
        st.dataframe(results, hide_index=True, width="stretch", column_config={
            c: st.column_config.NumberColumn(format="%.3f") for c in results.columns if c != "model"})

        pr = pd.read_csv(rep / "test_predictions.csv")
        from sklearn.metrics import roc_auc_score
        rows = []
        for dsn, g in pr.groupby("dataset"):
            for c in [c for c in pr.columns if c.startswith("p_")]:
                rows.append({"dataset": dsn, "model": c[2:], "ROC AUC": roc_auc_score(g["label"], g[c])})
        auc = pd.DataFrame(rows)
        colors = alt.Scale(domain=["Logistic Regression", "Random Forest", "HistGradientBoosting", "GNN"],
                           range=["#AEBBCB", "#8094AE", "#55708F", RED])
        c1, c2 = st.columns([1.4, 1], gap="large")
        with c1:
            st.markdown("**ROC AUC per dataset** (0.5 = guessing, 1.0 = perfect)")
            st.altair_chart(alt.Chart(auc).mark_bar(cornerRadiusEnd=3).encode(
                y=alt.Y("model:N", title=None, sort=list(colors.domain), axis=alt.Axis(labels=False, ticks=False)),
                x=alt.X("ROC AUC:Q", scale=alt.Scale(domain=[0.4, 1.0]), title=None),
                color=alt.Color("model:N", scale=colors, legend=alt.Legend(orient="bottom", title=None)),
                row=alt.Row("dataset:N", title=None, header=alt.Header(labelAngle=0, labelAlign="left",
                                                                       labelFontWeight=600, labelColor=INK)),
                tooltip=["dataset", "model", alt.Tooltip("ROC AUC:Q", format=".3f")],
            ).properties(height=70, width=420).configure_view(strokeWidth=0).configure(background="transparent"))
        with c2:
            if (rep / "gnn_history.csv").exists():
                st.markdown("**GNN training** (validation split)")
                h = pd.read_csv(rep / "gnn_history.csv").melt("epoch", ["val_auc", "val_f1"], "metric", "value")
                h["metric"] = h["metric"].map({"val_auc": "ROC AUC", "val_f1": "F1"})
                st.altair_chart(alt.Chart(h).mark_line(point=True).encode(
                    x=alt.X("epoch:Q", title="epoch"), y=alt.Y("value:Q", scale=alt.Scale(domain=[0.95, 1]), title=None),
                    color=alt.Color("metric:N", scale=alt.Scale(range=[BLUE, "#8094AE"]),
                                    legend=alt.Legend(orient="bottom", title=None)),
                ).properties(height=260).configure(background="transparent"), width="stretch")
            node_file = rep / "gnn_node_metrics.json"
            if node_file.exists():
                import json
                nm = json.loads(node_file.read_text())
                st.markdown(
                    f"**Pointing at the right events.** For "
                    f"{nm['top-1 event is truly in a violation']:.0%} of broken timetables, the GNN's most suspicious "
                    f"event really is in a violation. Event-level ROC AUC: {nm['node ROC AUC']:.3f}.")
        st.markdown("**What the GNN misses.** Every broken timetable it rated safe breaks a forbidden-time rule. "
                    "The model only sees each event's allowed days, not its allowed periods, so the exact checker "
                    "is still needed for the final decision.")

with tab_data:
    by_name, _ = benchmark()
    summ = pd.DataFrame([i.summary() for i in by_name.values()])
    st.markdown("### 67 real instances in one format")
    st.caption("Events are lectures, classes or exams. Pairs that must not overlap come from shared teachers, "
               "curricula, students or explicit rules.")
    dcol = alt.Scale(domain=["ITC-2007", "Udine", "Toronto", "ITC-2019"], range=[BLUE, "#6E8FB3", "#C98A2B", RED])
    st.altair_chart(alt.Chart(summ).mark_circle(size=90, opacity=0.85).encode(
        x=alt.X("events:Q", scale=alt.Scale(type="log"), title="events (log scale)"),
        y=alt.Y("conflict edges:Q", scale=alt.Scale(type="log"), title="pairs that must not overlap (log scale)"),
        color=alt.Color("dataset:N", scale=dcol, legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["instance", "dataset", "events", "rooms", "times", "conflict edges"],
    ).properties(height=330).configure(background="transparent"), width="stretch")
    st.dataframe(summ, hide_index=True, width="stretch")
