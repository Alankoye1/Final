"""Read a department-wide weekly timetable where every row is one student group.

This is the layout of the Erbil Polytechnic University (EPU) weekly tables, and of many
timetables exported from Excel:

    DAY | Stage      | Type      | Group   | 8.30-9.30 | 9.30-10.30 | 10.30-11.30 | ...
    ----+------------+-----------+---------+-----------+------------+-------------+
     S  | Second(s3) | Practical | Sem3 GC | Web Design Lab 1 (Miss.Eman + ...)  | ...
     u  |            |           | Sem3 GA | Design New Media Lab 4 (Mr.Ibrahim) | ...
     n  | Third(s5)  | Theory    | sem5 GA | Data Structure (Mr.Kosrat) Hall 3   | ...
    ----+------------+-----------+---------+-----------+------------+-------------+
     M  | ...                                     (next day block)

- Days are blocks of rows. The day name is often written as rotated text.
- The columns are hours. A lecture cell can span several hours (merged cells).
- A cell holds one line: "Course (Teacher + Teacher) Hall 5" or "Course - Room (Teachers)".

OCR alone cannot tell which hours a merged cell covers, so the grid lines are read from the
image itself: horizontal lines in the group column separate the rows, vertical lines inside a
row separate the cells, and the coloured day column separates the days. OCR only supplies the
text that goes into each cell.
"""
import difflib
import re

import numpy as np

TIME_RANGE_RE = re.compile(r"^\d{1,2}\s*[.:]\s*\d{2}\s*[-–]\s*\d{1,2}\s*[.:]\s*\d{2}$")
DAY_WORDS = {
    "mon": 0, "monday": 0, "tue": 1, "tues": 1, "tuesday": 1, "wed": 2, "wednesday": 2,
    "thu": 3, "thur": 3, "thurs": 3, "thursday": 3, "fri": 4, "friday": 4,
    "sat": 5, "saturday": 5, "sun": 6, "sunday": 6,
}
WEEK_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
STAGE_WORDS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
TITLES = {"mr", "mrs", "miss", "ms", "dr", "prof", "m", "mg", "mc", "mis", "br", "ir", "dy", "d", "mi", "mt", "fr"}


# ---------------------------------------------------------------------------- layout detection
def time_header(words):
    """Time-range tokens (8.30-9.30 ...) that lie on one line. Returns [] when there is no such header."""
    times = [w for w in words if TIME_RANGE_RE.match(w[0].replace(" ", ""))]
    if len(times) < 3:
        return []
    yc = np.median([(w[2] + w[4]) / 2 for w in times])
    h = np.median([w[4] - w[2] for w in times])
    return sorted([w for w in times if abs((w[2] + w[4]) / 2 - yc) < h], key=lambda w: w[1])


def looks_like_group_rows(words):
    return len(time_header(words)) >= 3


# ---------------------------------------------------------------------------- image helpers
def _runs(mask):
    """(start, end) of every run of True values, end exclusive."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _centres(mask):
    return [(a + b - 1) / 2 for a, b in _runs(mask)]


def _cell_bounds(borders, x, lo, hi):
    """Left and right border around position x."""
    left = [b for b in borders if b < x]
    right = [b for b in borders if b > x]
    return (max(left) if left else lo), (min(right) if right else hi)


# ---------------------------------------------------------------------------- cell text
# A teacher title, also as OCR misreads it (Mg, Mc, Mis). Must be followed by '.', a space or a capital,
# so words such as 'Media' or 'Drawing' are not cut.
TITLE_RE = re.compile(r"(?<![A-Za-z])(?:Mrs|Miss|Mr|Ms|Dr|Prof|Mg|Mc|Mis|Mt)(?:\.|\s|(?=[A-Z]))")
ROOM_END_RE = re.compile(r"[)\]}]?\s*\b(H[a-zA-Z|]{2,4}\s*[0-9lIzZ]{0,2}|Lab\s*\d+|Room\s*\w+)\s*$")


def split_cell(text):
    """'Web Design Lab 1 (Miss.Eman + Mr.Ali) Hall 5' -> ('Web Design Lab 1', ['Miss.Eman', 'Mr.Ali'], 'Hall 5').

    Works without brackets too, because OCR often drops them: the first teacher title
    (Mr, Mrs, Miss, Dr ...) starts the teacher list.
    """
    text = re.sub(r"\s+", " ", text).strip()
    room = ""
    m = ROOM_END_RE.search(text)
    if m and TITLE_RE.search(text[:m.start()]):            # a room at the end, after the teachers
        room, text = m.group(1), text[:m.start()]
    b = re.search(r"[(\[{]", text)
    t = TITLE_RE.search(text)
    cut = min([x.start() for x in (b, t) if x] or [len(text)])
    course, inside = text[:cut], text[cut:]
    inside = re.sub(r"^[(\[{]|[)\]}].*$", "", inside.strip())
    if re.search(r"\s-\s?|\s?-\s", course):                 # "Network Design Lab - Cisco-Lab-Campus1"
        course, _, place = re.split(r"(\s-\s?|\s?-\s)", course, maxsplit=1)
        room = room or place.strip()
    marked = TITLE_RE.sub(lambda x: "|" + x.group(0), inside)
    teachers = [x.strip(" .,:;|-()") for x in re.split(r"[|+&,/]|\s-\s", marked)]
    teachers = [x for x in teachers if len(re.sub(r"[^A-Za-z]", "", x)) >= 3]
    return course.strip(" .,:;-|("), teachers, room.strip()


def teacher_key(name):
    """Comparable key for a teacher name: lower case, no title, no punctuation ('Mr.Kosrat' -> 'kosrat')."""
    parts = [p for p in re.split(r"[^a-z]+", name.lower()) if p]
    while len(parts) > 1 and parts[0] in TITLES:
        parts = parts[1:]
    if len(parts) == 1:
        p = parts[0]
        for t in ("miss", "mrs", "mr", "dr", "ms", "mg", "mc"):     # 'mrkosrat' (no dot read by OCR)
            if p.startswith(t) and len(p) - len(t) >= 3:
                p = p[len(t):]
                break
        parts = [p]
    return " ".join(parts)


def room_key(room):
    """'Hall 5', 'HaII5', 'Hall5' -> 'hall 5'. A room without a number ('Hall') returns '' (unknown)."""
    r = room.lower().strip()
    if not r:
        return ""
    m = re.match(r"^h\w{1,3}\s*[il|]?\s*(\d+)$", r.replace(" ", ""))
    if m:
        return f"hall {m.group(1)}"
    if re.fullmatch(r"h\w{0,4}", r):          # 'Hall' with no number: we cannot tell which hall
        return ""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", r)).strip()


def cluster(keys, cutoff=0.82):
    """Map each key to a canonical spelling, so OCR variants of one name count as the same person."""
    canon, out = [], {}
    for k in sorted(set(keys), key=lambda s: (-keys.count(s), s)):     # most frequent spelling first
        if not k:
            out[k] = ""
            continue
        match = difflib.get_close_matches(k, canon, n=1, cutoff=cutoff)
        if match:
            out[k] = match[0]
        else:
            canon.append(k)
            out[k] = k
    return out


# ---------------------------------------------------------------------------- the parser
def parse_group_rows(img, words, read_day=None, first_day="Sunday", read_cell=None):
    """img: RGB array of the page. words: (text, x0, y0, x1, y1) in the same pixel coordinates.

    read_day(crop) -> texts is an optional OCR function used to read rotated day names.
    read_cell(crop) -> text is an optional OCR function for one cell. Reading every cell on its own
    (cleaned and enlarged) is far more accurate than the page-wide OCR, which is then only used to find
    the header, the group labels and the stage labels.
    Returns a list of record dicts (group, day, day_name, period, period_label, course, teacher, room, text).
    """
    gray = img.astype(np.float32).mean(2)
    dark = gray < 130
    H, W = gray.shape
    h_tok = float(np.median([w[4] - w[2] for w in words]))
    words = [w for w in words if (w[4] - w[2]) < 2.5 * h_tok]           # drop watermarks and big titles

    # 1. Header row: the time ranges give the hour columns.
    times = time_header(words)
    if len(times) < 3:
        raise ValueError("No row of times (8.30-9.30, 9.30-10.30 ...) found.")
    head_y = float(np.median([(w[2] + w[4]) / 2 for w in times]))
    full_rules = _centres(dark.mean(1) > 0.5)
    above = [r for r in full_rules if r < head_y]
    below = [r for r in full_rules if r > head_y]
    top = int(above[-1]) if above else int(min(w[2] for w in times) - 2)
    bottom = int(below[0]) if below else int(max(w[4] for w in times) + 2)
    inner = dark[top + 2:max(bottom - 1, top + 3)]
    borders = _centres(inner.mean(0) > 0.65)
    slots = []
    for w in times:
        a, b = _cell_bounds(borders, (w[1] + w[3]) / 2, 0, W - 1)
        slots.append((a, b, w[0].replace(" ", "")))
    grid_x0, grid_x1 = slots[0][0], slots[-1][1]

    def header_word(name):
        hit = [w for w in words if abs((w[2] + w[4]) / 2 - head_y) < h_tok and
               difflib.SequenceMatcher(None, w[0].lower(), name).ratio() > 0.7]
        return hit[0] if hit else None

    def header_col(name, fallback):
        w = header_word(name)
        return _cell_bounds(borders, (w[1] + w[3]) / 2, 0, W - 1) if w else fallback

    left_borders = [b for b in borders if b < grid_x0 - 2]
    group_col = header_col("group", (left_borders[-1] if left_borders else 0, grid_x0))
    day_col = header_col("day", (0, left_borders[0] if left_borders else grid_x0 / 8))
    stage_col = header_col("stage", None)

    # 2. Group rows: horizontal lines inside the group column.
    gx0, gx1 = int(group_col[0]) + 3, int(group_col[1]) - 2
    row_rules = [r for r in _centres(dark[:, gx0:gx1].mean(1) > 0.6) if r > bottom - 1]
    bands = [(int(a) + 1, int(b)) for a, b in zip(row_rules[:-1], row_rules[1:]) if b - a >= 0.8 * h_tok]

    # 3. Day blocks: runs of coloured (not white) pixels in the day column.
    # Sample under the word 'DAY' itself: a header line between two columns can be too faint to find.
    dw = header_word("day")
    dx = int((dw[1] + dw[3]) / 2) if dw else int(day_col[0] + 0.5 * h_tok + 4)
    half = int(max(3, 0.8 * h_tok))
    strip = img[:, max(dx - half, 0):dx + half].astype(np.float32)
    coloured = (strip.max(2) - strip.min(2) > 25).mean(1) > 0.3
    coloured[:bottom + 1] = False
    runs = _runs(coloured)
    merged = []
    for a, b in runs:                       # bridge thin gaps (grid lines, rotated text)
        if merged and a - merged[-1][1] < 0.6 * h_tok:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    blocks = [(a, b) for a, b in merged if b - a > 3 * h_tok]
    day_x0, day_x1 = max(int(day_col[0]), dx - 3 * half), dx + 3 * half
    day_names = []
    for k, (a, b) in enumerate(blocks):
        name = None
        if read_day is not None:
            crop = img[a:b, day_x0:day_x1]
            for txt in read_day(crop):
                key = re.sub(r"[^a-z]", "", txt.lower())
                name = next((WEEK_NAMES[DAY_WORDS[d]] for d in DAY_WORDS if len(d) > 3 and
                             difflib.SequenceMatcher(None, key, d).ratio() > 0.75), None)
                if name:
                    break
        day_names.append(name)
    # Fill days OCR could not read from their neighbours (days are consecutive), else from first_day.
    start = WEEK_NAMES.index(first_day)
    for k, name in enumerate(day_names):
        if name:
            start = (WEEK_NAMES.index(name) - k) % 7
            break
    day_names = [WEEK_NAMES[(start + k) % 7] for k in range(len(blocks))]

    def block_of(y):
        for k, (a, b) in enumerate(blocks):
            if a <= y < b:
                return k
        return None

    # 4. Stage labels ('Second(s3)'): the semester number for the rows near them.
    stages = []
    if stage_col is not None:
        for w in words:
            xc, yc = (w[1] + w[3]) / 2, (w[2] + w[4]) / 2
            if stage_col[0] < xc < stage_col[1] and yc > bottom:
                n = _stage_sem(w[0])
                if n:
                    stages.append((yc, n, block_of(yc)))

    records, used_labels = [], {}
    for y0, y1 in bands:
        yc = (y0 + y1) / 2
        blk = block_of(yc)
        if blk is None:
            continue
        in_band = [w for w in words if y0 - 2 <= (w[2] + w[4]) / 2 <= y1 + 2]
        label = " ".join(w[0] for w in sorted(in_band, key=lambda w: w[1])
                         if group_col[0] < (w[1] + w[3]) / 2 < group_col[1])
        if not label.strip():
            continue
        if read_cell is not None:                         # the label cell, read on its own, is more reliable
            label = read_cell(img[max(y0 - 1, 0):y1 + 1, int(group_col[0]) + 2:int(group_col[1]) - 1]) or label
        near = [s for s in stages if s[2] == blk]
        group = _group_name(label, min(near, key=lambda s: abs(s[0] - yc))[1] if near else None)
        # Every group has one row per day. A repeated label in one day block is an OCR misreading:
        # keep the rows apart, or the checker would report a group clash that is not real.
        taken = used_labels.setdefault(blk, set())
        base, n = group, 2
        while group in taken:
            group, n = f"{base} (row {n})", n + 1
        taken.add(group)

        # 5. Cells of this row: vertical lines across the band.
        # A lecture can only start or end on an hour boundary, so only those x positions are tested.
        # Tall letters can look like a line in a thin row: a boundary crossed by an OCR word is not a line.
        frac = dark[y0 + 1:max(y1 - 1, y0 + 2), :].mean(0)
        cuts = [grid_x0, grid_x1]
        for s0, s1, _ in slots[1:]:
            bx = int(round(s0))
            has_line = frac[max(bx - 2, 0):bx + 3].max() >= 0.8
            crossed = any(w[1] < bx - 3 and w[3] > bx + 3 for w in in_band)
            if has_line and not crossed:
                cuts.append(s0)
        cuts = sorted(set(cuts))
        for a, b in zip(cuts[:-1], cuts[1:]):
            if b - a < 6:
                continue
            toks = sorted([w for w in in_band if a < (w[1] + w[3]) / 2 < b], key=lambda w: w[1])
            text = " ".join(w[0] for w in toks).strip()
            ink = dark[y0 + 1:max(y1 - 1, y0 + 2), int(a) + 3:int(b) - 2].mean() if b - a > 8 else 0
            if read_cell is not None and (text or ink > 0.01):
                text = read_cell(img[max(y0 - 1, 0):y1 + 1, int(a) + 2:int(b) - 1]) or text
            if len(re.sub(r"[^A-Za-z]", "", text)) < 3:
                continue
            covered = [i for i, (s0, s1, _) in enumerate(slots) if min(b, s1) - max(a, s0) > 0.5 * (s1 - s0)]
            if not covered:
                continue
            course, teachers, room = split_cell(text)
            for i in covered:
                records.append({"group": group, "day": blk, "day_name": day_names[blk][:3],
                                "period": i, "period_label": slots[i][2], "course": course,
                                "teachers": teachers, "room_raw": room, "text": text})
    if not records:
        raise ValueError("Found the time header, but no group rows with lectures under it.")

    return _finish(records, name_cutoff=0.82)


def _finish(records, name_cutoff):
    """One spelling per teacher and per room, so OCR variants of a name still count as one person."""
    tmap = cluster([teacher_key(t) for r in records for t in r["teachers"]], cutoff=name_cutoff)
    rmap = cluster([room_key(r["room_raw"]) for r in records], cutoff=max(name_cutoff, 0.9))
    for r in records:
        keys = sorted({tmap[teacher_key(t)] for t in r["teachers"]} - {""})
        r["teacher"] = " + ".join(k.title() for k in keys)
        r["room"] = rmap[room_key(r.pop("room_raw"))].title()
        r.pop("teachers")
    return records


def _group_name(label, sem):
    m = re.search(r"G\s*([A-Za-z])\W*$", label) or re.search(r"([A-Z])\W*$", label)
    letter = m.group(1).upper() if m else label.strip()[-1:].upper()
    if sem is None:
        d = re.search(r"(\d)", label)
        sem = int(d.group(1)) if d else None
    return f"Sem{sem} G{letter}" if sem else label.strip()


def _stage_sem(text):
    m = re.search(r"\(\s*s\s*(\d)", text.lower()) or re.search(r"\bs\s*(\d)\b", text.lower())
    if m:
        return int(m.group(1))
    word = re.sub(r"[^a-z]", "", text.lower().split("(")[0])
    st = difflib.get_close_matches(word, list(STAGE_WORDS), n=1, cutoff=0.7)
    return 2 * STAGE_WORDS[st[0]] - 1 if st else None


def parse_group_rows_xlsx(path, first_day="Sunday"):
    """The same layout read straight from the Excel file: exact text and exact merged cells, no OCR."""
    from openpyxl import load_workbook
    wb = load_workbook(path, data_only=True)
    records = []
    for ws in wb.worksheets:
        span = {}
        for mr in ws.merged_cells.ranges:
            for r in range(mr.min_row, mr.max_row + 1):
                for c in range(mr.min_col, mr.max_col + 1):
                    span[(r, c)] = (mr.min_row, mr.min_col, mr.max_row, mr.max_col)

        def val(r, c):
            r0, c0 = span.get((r, c), (r, c))[:2]
            v = ws.cell(r0, c0).value
            return re.sub(r"\s+", " ", str(v)).strip() if v is not None else ""

        header = None
        for r in range(1, min(ws.max_row, 60) + 1):
            cols = [c for c in range(1, ws.max_column + 1) if TIME_RANGE_RE.match(val(r, c).replace(" ", ""))]
            if len({val(r, c) for c in cols}) >= 3:
                header = r
                break
        if header is None:
            continue
        slot_of, slot_names = {}, []
        for c in range(1, ws.max_column + 1):
            v = val(header, c).replace(" ", "")
            if TIME_RANGE_RE.match(v):
                if not slot_names or slot_names[-1] != v or (header, c - 1) not in span:
                    slot_names.append(v)
                slot_of[c] = len(slot_names) - 1

        def find(name):
            for c in range(1, ws.max_column + 1):
                if difflib.SequenceMatcher(None, val(header, c).lower(), name).ratio() > 0.7:
                    return c
            return None
        gcol, dcol, scol = find("group"), find("day"), find("stage")
        if gcol is None:
            continue
        day_order, day_index, current = [], {}, (None if dcol else first_day)
        for r in range(header + 1, ws.max_row + 1):
            label = val(r, gcol)
            dtext = re.sub(r"[^a-z]", "", val(r, dcol).lower()) if dcol else ""
            dname = next((WEEK_NAMES[DAY_WORDS[d]] for d in DAY_WORDS
                          if len(d) > 3 and difflib.SequenceMatcher(None, dtext, d).ratio() > 0.8), None)
            if dname:
                current = dname
            if not label or current is None and not dname:
                continue
            day = current or first_day
            if day not in day_index:
                day_index[day] = len(day_order)
                day_order.append(day)
            group = _group_name(label, _stage_sem(val(r, scol)) if scol else None)
            done = set()
            for c, i in slot_of.items():
                text = val(r, c)
                rng = span.get((r, c), (r, c, r, c))
                if not text or rng[:2] in done or len(re.sub(r"[^A-Za-z]", "", text)) < 3:
                    continue
                done.add(rng[:2])
                covered = sorted({slot_of[cc] for cc in range(rng[1], rng[3] + 1) if cc in slot_of})
                course, teachers, room = split_cell(text)
                for k in covered:
                    records.append({"group": group, "day": day_index[day], "day_name": day[:3], "period": k,
                                    "period_label": slot_names[k], "course": course, "teachers": teachers,
                                    "room_raw": room, "text": text})
    if not records:
        raise ValueError("No sheet has a row of times (8.30-9.30 ...) with a 'Group' column next to it.")
    return _finish(records, name_cutoff=0.95)
