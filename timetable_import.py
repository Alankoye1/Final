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
_READER = None
def _reader():
    global _READER
    if _READER is None:
        import easyocr
        try:
            import torch
            gpu = torch.cuda.is_available()
        except ImportError:
            gpu = False
        _READER = easyocr.Reader(["en"], gpu=gpu, verbose=False)
    return _READER


def _ocr_array(img, min_conf=0.2, scale=1.0):
    """OCR an RGB array. Boxes are divided by `scale` (to undo an upscale)."""
    out = []
    for box, text, conf in _reader().readtext(img):
        if conf < min_conf or not text.strip():
            continue
        xs, ys = [p[0] / scale for p in box], [p[1] / scale for p in box]
        out.append((text.strip(), min(xs), min(ys), max(xs), max(ys), float(conf)))
    return out


def _read_rotated(crop):
    """Texts read from a crop that holds rotated writing (the day names of a group-row timetable)."""
    from PIL import Image
    im = Image.fromarray(crop)
    im = im.resize((im.width * 2, im.height * 2), Image.LANCZOS)
    texts = []
    for angle in (90, -90, 70, -70, 0):
        r = np.array(im.rotate(angle, expand=True, fillcolor=(255, 255, 255)))
        texts += [t for _, t, c in _reader().readtext(r) if c > 0.1]
    return texts


def _read_cell(crop):
    """OCR one table cell. Dark ink is kept, the grey watermark and the fill colours become white
    (a soft contrast stretch, not a hard threshold, so small letters keep their shape), then enlarged."""
    from PIL import Image
    g = crop.astype(np.float32).mean(2)
    if (g < 115).mean() < 0.005:
        return ""
    g = np.clip((g - 60) * 255 / (175 - 60), 0, 255)
    g = np.pad(g, 6, constant_values=255).astype(np.uint8)
    im = Image.fromarray(g)
    k = max(2.0, 40 / max(crop.shape[0], 1))                # text about 25-30 px high
    im = im.resize((int(im.width * k), int(im.height * k)), Image.BICUBIC)
    res = _reader().readtext(np.array(im.convert("RGB")), width_ths=1.5, ycenter_ths=0.8, height_ths=0.8)
    return " ".join(t for _, t, c in sorted(res, key=lambda r: min(p[0] for p in r[0])) if c > 0.05)


OCR_MIN_WIDTH = 2800    # small text reads much better after an upscale


def _image_page(img):
    """OCR one page image. Returns {'image': array, 'words': [(text, x0, y0, x1, y1, conf)]} in image pixels."""
    from PIL import Image
    pil = Image.fromarray(img)
    scale = max(1.0, OCR_MIN_WIDTH / pil.width)
    big = pil.resize((int(pil.width * scale), int(pil.height * scale)), Image.LANCZOS) if scale > 1 else pil
    return {"image": img, "words": _ocr_array(np.array(big), min_conf=0.05, scale=scale)}


def read_pages(path):
    """One dict per page: 'words' as (text, x0, y0, x1, y1, conf) and the page 'image' in the same pixels."""
    from PIL import Image
    path = Path(path)
    if path.suffix.lower() != ".pdf":
        return [_image_page(np.array(Image.open(path).convert("RGB")))]
    import pdfplumber
    pages, res = [], 150
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            img = np.array(page.to_image(resolution=res).original.convert("RGB"))
            words = page.extract_words(keep_blank_chars=False, use_text_flow=False)
            if words:
                k = res / 72
                pages.append({"image": img, "words": [(w["text"], w["x0"] * k, w["top"] * k, w["x1"] * k,
                                                       w["bottom"] * k, 1.0) for w in words]})
            else:                                  # scanned page: OCR the rendered image
                pages.append(_image_page(img))
    return pages


def read_words(path):
    """Return one list of (text, x0, y0, x1, y1) per page (confident words only)."""
    return [[w[:5] for w in pg["words"] if w[5] >= 0.2] for pg in read_pages(path)]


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


def _split_tokens(words):
    """OCR often returns a whole phrase ("Mon Tue Wed") as one box: split it into words,
    with x positions shared out by character count."""
    out = []
    for t, x0, y0, x1, y1 in words:
        parts = t.split()
        if len(parts) <= 1:
            out.append((t, x0, y0, x1, y1))
            continue
        total = max(len(t), 1)
        pos = 0
        for part in parts:
            i = t.index(part, pos)
            a = x0 + (x1 - x0) * i / total
            b = x0 + (x1 - x0) * (i + len(part)) / total
            out.append((part, a, y0, b, y1))
            pos = i + len(part)
    return out


def _day_of(text):
    return DAY_WORDS.get(text.lower().strip(".:,;|()[]"))


def parse_grid(words, default_group="G1"):
    """Turn the positioned words of one page into a list of record dicts.

    Two layouts are understood: days across the top with periods down the left (the usual one),
    and the rotated one with days down the left and periods or times across the top.
    """
    if not words:
        return []
    words = _split_tokens(words)
    days = [w for w in words if _day_of(w[0]) is not None]
    if not days:
        raise ValueError("No day names (Mon, Tue, ...) found on this page.")
    # Rotated layout: the day names are stacked vertically. Swap x and y, read the grid,
    # and use the original positions only to order the text lines inside each cell.
    xs = [(w[1] + w[3]) / 2 for w in days]
    ys = [(w[2] + w[4]) / 2 for w in days]
    rotated = len(days) >= 2 and np.ptp(ys) > np.ptp(xs)
    grid_words = [(w[0], w[2], w[1], w[4], w[3]) for w in words] if rotated else words
    return _parse_grid(grid_words, words, default_group, rotated)


def _parse_grid(words, original, default_group, rotated):
    heights = np.median([w[4] - w[2] for w in words])
    line_h = np.median([w[4] - w[2] for w in original])   # real text-line height, for the cell text

    # Day header: day-name words, all on (roughly) the same line.
    day_ids = [i for i, w in enumerate(words) if _day_of(w[0]) is not None]
    header_y = np.median([(words[i][2] + words[i][4]) / 2 for i in day_ids])
    day_ids = [i for i in day_ids if abs((words[i][2] + words[i][4]) / 2 - header_y) < 2 * heights]
    day_ids = sorted(day_ids, key=lambda i: words[i][1])
    days = [words[i] for i in day_ids]
    day_x = np.array([(w[1] + w[3]) / 2 for w in days])
    day_idx = [_day_of(w[0]) for w in days]
    header_bottom = max(w[4] for w in days)

    # Period labels: left of the first day column, below the header.
    left_edge = day_x[0] - (day_x[1] - day_x[0]) / 2 if len(day_x) > 1 else days[0][1]
    period_ids = [i for i, w in enumerate(words) if w[3] <= left_edge + 2 and w[2] > header_bottom
                  and PERIOD_RE.match(w[0].strip())]
    period_ids = sorted(period_ids, key=lambda i: words[i][2])
    merged = []
    for i in period_ids:  # one label per row (time ranges may be split into tokens)
        if not merged or words[i][2] - words[merged[-1]][2] > 1.5 * heights:
            merged.append(i)
    if not merged:
        where = "above the grid" if rotated else "left of the grid"
        raise ValueError(f"No period labels (P1, P2 ... or 08:30) found {where}.")
    period_y = np.array([(words[i][2] + words[i][4]) / 2 for i in merged])
    period_names = [words[i][0] for i in merged]

    # Group name from the title: the text above the whole grid, in the original page.
    grid_top = min(min(original[i][2] for i in day_ids), min(original[i][2] for i in merged))
    title = " ".join(_lines([w for w in original if w[4] < grid_top - 0.3 * line_h], tol=0.6 * line_h))
    m = GROUP_RE.search(title)
    group = m.group(1).strip() if m else default_group

    # Assign every remaining word to the nearest (day, period) cell.
    row_bounds = np.concatenate([[header_bottom], (period_y[1:] + period_y[:-1]) / 2, [np.inf]])
    # A cell's text may start above the period label's centre: use the label's top edge.
    row_bounds[1:-1] = [min(b, words[merged[k + 1]][2] - 0.5 * heights) for k, b in enumerate(row_bounds[1:-1])]
    cells = {}
    used = set(day_ids) | set(merged)
    for i, w in enumerate(words):
        if i in used or w[2] <= header_bottom - 1 or w[3] <= left_edge:
            continue
        if PERIOD_RE.match(w[0]) and w[3] <= left_edge + 2:
            continue
        xc = (w[1] + w[3]) / 2
        col = int(np.argmin(np.abs(day_x - xc)))
        row = int(np.searchsorted(row_bounds, w[2] + 0.1, side="right") - 1)
        row = min(max(row, 0), len(period_y) - 1)
        cells.setdefault((col, row), []).append(original[i])

    records = []
    for (col, row), toks in sorted(cells.items()):
        lines = _lines(toks, tol=0.6 * line_h)
        course = fix_code(lines[0]) if lines else ""
        teacher = lines[1] if len(lines) > 1 else ""
        room = fix_code(ROOM_PREFIX_RE.sub("", lines[2])) if len(lines) > 2 else ""
        records.append({"group": group, "day": day_idx[col], "period": row,
                        "period_label": period_names[row], "course": course,
                        "teacher": teacher, "room": room})
    return records


class TimetableReadError(ValueError):
    """No page of the uploaded files could be read as a timetable grid."""

    def __init__(self, problems, seen_text):
        self.problems, self.seen_text = problems, seen_text
        super().__init__("; ".join(problems) or "No text found in the file.")


def read_timetable(paths, first_day="Sunday"):
    """Read one or more PDFs / images (one path or a list) and return a DataFrame
    with one row per lecture per group."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    from timetable_rows import looks_like_group_rows, parse_group_rows, parse_group_rows_xlsx
    recs, problems, seen = [], [], []
    for path in paths:
        if Path(path).suffix.lower() in (".xlsx", ".xlsm"):          # Excel: exact cells, no OCR needed
            try:
                recs += parse_group_rows_xlsx(path, first_day=first_day)
            except ImportError:
                problems.append(f"{Path(path).name}: reading Excel files needs the openpyxl package "
                                "(python -m pip install openpyxl).")
            except ValueError as err:
                problems.append(f"{Path(path).name}: {err}")
            seen.append(f"(Excel file {Path(path).name})")
            continue
        for n, page in enumerate(read_pages(path), 1):
            words = [w[:5] for w in page["words"]]
            seen.append(" ".join(w[0] for w in words[:40]))
            try:
                if looks_like_group_rows(words):    # department table: one row per group, hours across
                    recs += parse_group_rows(page["image"], words, read_day=_read_rotated, first_day=first_day,
                                             read_cell=_read_cell)
                else:                               # one grid per group: days across, periods down
                    sure = [w[:5] for w in page["words"] if w[5] >= 0.2]
                    recs += parse_grid(sure, default_group=f"G{len({r['group'] for r in recs}) + 1}")
            except ValueError as err:      # e.g. a cover page or notes page: skip it, keep the others
                problems.append(f"{Path(path).name}, page {n}: {err}")
    if not recs:
        raise TimetableReadError(problems, seen)
    cols = ["group", "day", "day_name", "period", "period_label", "course", "teacher", "room", "text"]
    df = pd.DataFrame(recs).reindex(columns=cols)
    df["day_name"] = df["day_name"].fillna(df["day"].map(lambda d: DAY_ORDER[int(d)] if pd.notna(d) else ""))
    df["text"] = df["text"].fillna(df["course"])
    df.attrs["skipped"] = problems          # pages that were not a timetable grid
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
