"""Import a weekly timetable from a PDF or a screenshot.

Expected layout (one grid per student group, one group per PDF page or image):

    Timetable - Group: CS-Y1          <- title line with "Group:" (optional)
            Mon     Tue     Wed ...   <- day header row
    P1      CS101                     <- period labels (P1, P2 ... or times like 08:30)
            Dr. Ali
            R101
    P2      ...

Each cell holds up to three lines: course, teacher, room. Empty cells are free periods.

Text PDFs are read with pdfplumber (exact word positions). Images and scanned PDFs
(no text layer) are read with EasyOCR. Both produce the same list of positioned words,
which `parse_grid` turns into records: group, day, period, course, teacher, room.
`records_to_instance` converts the records to the instance/timetable format used by
the notebook, so the exact checker and the trained model can be applied directly.
"""
import os
# Anaconda ships its own Intel OpenMP runtime; pip-installed torch/easyocr bring a second copy.
# Without this, loading both crashes with "OMP: Error #15". Widely used workaround.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import re
from pathlib import Path

import numpy as np
import pandas as pd

DAY_WORDS = {
    "mon": 0, "monday": 0, "tue": 1, "tues": 1, "tuesday": 1, "wed": 2, "wednesday": 2,
    "thu": 3, "thur": 3, "thurs": 3, "thursday": 3, "fri": 4, "friday": 4,
    "sat": 5, "saturday": 5, "sun": 6, "sunday": 6,
}
DAY_ORDER = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
PERIOD_RE = re.compile(r"^(P\d+|\d{1,2}[:.]\d{2}.*|period\s*\d+)$", re.I)
GROUP_RE = re.compile(r"(?:group|class|curriculum|stage)\s*[:\-]?\s*(.+)$", re.I)
ROOM_PREFIX_RE = re.compile(r"^(room|rm\.?|hall)\s*[:\-]?\s*", re.I)


def fix_code(text):
    """Fix common OCR mistakes in codes such as CS1O1 -> CS101, R2o1 -> R201, MATHl01 -> MATH101.

    Only touches O/o/I/l that sit next to a digit, so normal words are left alone.
    """
    prev = None
    while prev != text:
        prev = text
        text = re.sub(r"(?<=\d)[Oo]|[Oo](?=\d)", "0", text)
        text = re.sub(r"(?<=\d)[Il|]|[Il|](?=\d)", "1", text)
    return text


# ---------------------------------------------------------------- word extraction
def _pdf_words(path):
    import pdfplumber
    pages = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            words = page.extract_words(keep_blank_chars=False, use_text_flow=False)
            if words:
                pages.append([(w["text"], w["x0"], w["top"], w["x1"], w["bottom"]) for w in words])
            else:  # scanned page: render it and OCR
                img = np.array(page.to_image(resolution=200).original.convert("RGB"))
                pages.append(_ocr_array(img))
    return pages


_READER = None
def _ocr_array(img):
    global _READER
    if _READER is None:
        import easyocr
        _READER = easyocr.Reader(["en"], gpu=False, verbose=False)
    out = []
    for box, text, conf in _READER.readtext(img):
        if conf < 0.2 or not text.strip():
            continue
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        out.append((text.strip(), min(xs), min(ys), max(xs), max(ys)))
    return out


def _image_words(path):
    from PIL import Image
    img = Image.open(path).convert("RGB")
    if img.width < 1400:  # small screenshots: upscale for better OCR
        scale = 1400 / img.width
        img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
    return [_ocr_array(np.array(img))]


def read_words(path):
    """Return one list of (text, x0, y0, x1, y1) per page."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        return _pdf_words(path)
    return _image_words(path)


# ---------------------------------------------------------------- grid parsing
def _lines(tokens, tol):
    """Group tokens (text, x0, y0, x1, y1) into text lines, top to bottom."""
    tokens = sorted(tokens, key=lambda t: ((t[2] + t[4]) / 2, t[1]))
    lines = []
    for t in tokens:
        yc = (t[2] + t[4]) / 2
        if lines and abs(lines[-1]["y"] - yc) <= tol:
            lines[-1]["tokens"].append(t)
        else:
            lines.append({"y": yc, "tokens": [t]})
    return [" ".join(x[0] for x in sorted(l["tokens"], key=lambda t: t[1])) for l in lines]


def parse_grid(words, default_group="G1"):
    """Turn the positioned words of one page into a list of record dicts."""
    if not words:
        return []
    heights = np.median([w[4] - w[2] for w in words])

    # Day header: day-name words, all on (roughly) the same line.
    days = [w for w in words if w[0].lower().strip(".:,") in DAY_WORDS]
    if not days:
        raise ValueError("No day names (Mon, Tue, ...) found on this page.")
    header_y = np.median([(w[2] + w[4]) / 2 for w in days])
    days = [w for w in days if abs((w[2] + w[4]) / 2 - header_y) < 2 * heights]
    days = sorted(days, key=lambda w: w[1])
    day_x = np.array([(w[1] + w[3]) / 2 for w in days])
    day_idx = [DAY_WORDS[w[0].lower().strip(".:,")] for w in days]
    header_bottom = max(w[4] for w in days)

    # Period labels: left of the first day column, below the header.
    left_edge = day_x[0] - (day_x[1] - day_x[0]) / 2 if len(day_x) > 1 else days[0][1]
    periods = [w for w in words if w[3] <= left_edge + 2 and w[2] > header_bottom
               and PERIOD_RE.match(w[0].strip())]
    periods = sorted(periods, key=lambda w: w[2])
    merged = []
    for w in periods:  # one label per row (time ranges may be split into tokens)
        if not merged or w[2] - merged[-1][2] > 1.5 * heights:
            merged.append(w)
    if not merged:
        raise ValueError("No period labels (P1, P2 ... or 08:30) found left of the grid.")
    period_y = np.array([(w[2] + w[4]) / 2 for w in merged])
    period_names = [w[0] for w in merged]

    # Group name from the title (text above the header).
    title = " ".join(_lines([w for w in words if w[4] < header_y - heights], tol=0.6 * heights))
    m = GROUP_RE.search(title)
    group = m.group(1).strip() if m else default_group

    # Assign every remaining word to the nearest (day, period) cell.
    row_bounds = np.concatenate([[header_bottom], (period_y[1:] + period_y[:-1]) / 2, [np.inf]])
    # A cell's text may start above the period label's centre: use the label's top edge.
    row_bounds[1:-1] = [min(b, merged[i + 1][2] - 0.5 * heights) for i, b in enumerate(row_bounds[1:-1])]
    cells = {}
    used = {id(w) for w in days} | {id(w) for w in merged}
    for w in words:
        if id(w) in used or w[2] <= header_bottom - 1 or w[3] <= left_edge:
            continue
        xc, yc = (w[1] + w[3]) / 2, (w[2] + w[4]) / 2
        if PERIOD_RE.match(w[0]) and w[3] <= left_edge + 2:
            continue
        col = int(np.argmin(np.abs(day_x - xc)))
        row = int(np.searchsorted(row_bounds, w[2] + 0.1, side="right") - 1)
        row = min(max(row, 0), len(period_y) - 1)
        cells.setdefault((col, row), []).append(w)

    records = []
    for (col, row), toks in sorted(cells.items()):
        lines = _lines(toks, tol=0.6 * heights)
        course = fix_code(lines[0]) if lines else ""
        teacher = lines[1] if len(lines) > 1 else ""
        room = fix_code(ROOM_PREFIX_RE.sub("", lines[2])) if len(lines) > 2 else ""
        records.append({"group": group, "day": day_idx[col], "period": row,
                        "period_label": period_names[row], "course": course,
                        "teacher": teacher, "room": room})
    return records


def read_timetable(paths):
    """Read one or more PDFs / images (one path or a list) and return a DataFrame
    with one row per lecture per group."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    recs = []
    for path in paths:
        for words in read_words(path):
            recs += parse_grid(words, default_group=f"G{len({r['group'] for r in recs}) + 1}")
    df = pd.DataFrame(recs, columns=["group", "day", "period", "period_label", "course", "teacher", "room"])
    df["day_name"] = df["day"].map(lambda d: DAY_ORDER[d])
    return df


# ---------------------------------------------------------------- conversion
def records_to_instance(df, course_students=None, room_capacity=None,
                        default_students=30, default_capacity=60):
    """Build an instance dict (same keys as load_ctt) and its timetable array.

    course_students / room_capacity: optional dicts name -> number. Timetable images
    rarely show these, so defaults are used where they are missing.
    Returns (instance, timetable) where timetable[l] = [period, room] for lecture l.
    """
    n_days = int(df["day"].max()) + 1
    n_ppd = int(df["period"].max()) + 1
    course_students = course_students or {}
    room_capacity = room_capacity or {}

    # A lecture shared by several groups appears once per group: keep one copy.
    lectures = df.drop_duplicates(["course", "day", "period", "room"]).copy()
    lectures = lectures.sort_values(["course", "day", "period"]).reset_index(drop=True)

    courses = list(dict.fromkeys(lectures["course"]))
    teacher_of = lectures.groupby("course")["teacher"].first()
    teachers = sorted(set(teacher_of))
    rooms = sorted(set(lectures["room"]))
    groups = sorted(set(df["group"]))

    n_lec = lectures.groupby("course").size().reindex(courses).values
    inst = {
        "name": "imported", "label": "imported",
        "n_days": n_days, "n_ppd": n_ppd, "n_periods": n_days * n_ppd,
        "course_names": courses,
        "course_teacher": np.array([teachers.index(teacher_of[c]) for c in courses]),
        "course_lectures": n_lec,
        "course_min_days": np.minimum(n_lec, n_days),
        "course_students": np.array([course_students.get(c, default_students) for c in courses]),
        "n_teachers": len(teachers),
        "room_names": rooms,
        "room_capacity": np.array([room_capacity.get(r, default_capacity) for r in rooms]),
        "curricula": [sorted({courses.index(c) for c in df.loc[df["group"] == g, "course"]}) for g in groups],
        "unavailable": np.zeros((len(courses), n_days * n_ppd), dtype=bool),
        "teacher_names": teachers, "group_names": groups,
    }
    tt = np.stack([lectures["day"].values * n_ppd + lectures["period"].values,
                   lectures["room"].map(rooms.index).values], axis=1).astype(int)
    return inst, tt, lectures
