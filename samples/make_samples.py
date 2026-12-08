"""Create a sample timetable as a PDF (with a text layer) and as a PNG screenshot.

Two conflicts are planted on purpose so the importer + checker can be tested:
  1. Teacher clash: Dr. Ahmed teaches CS101 (Y1) and CS201 (Y2) on Mon P1.
  2. Room clash: R101 holds MATH101 (Y1) and NET201 (Y2) on Tue P2.

Run from the Final folder:  python samples/make_samples.py
"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import landscape, A4
from reportlab.pdfgen import canvas

OUT = Path(__file__).parent
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri"]
PERIODS = ["P1", "P2", "P3", "P4", "P5"]

# group -> {(day, period): (course, teacher, room)}
TIMETABLE = {
    "CS-Y1": {
        (0, 0): ("CS101", "Dr. Ahmed", "R101"),
        (0, 2): ("PHYS101", "Dr. Sara", "LAB1"),
        (1, 1): ("MATH101", "Dr. Karim", "R101"),
        (2, 0): ("CS101", "Dr. Ahmed", "R102"),
        (2, 3): ("ENG101", "Ms. Lana", "R201"),
        (3, 1): ("MATH101", "Dr. Karim", "R102"),
        (4, 2): ("PHYS101", "Dr. Sara", "LAB1"),
    },
    "CS-Y2": {
        (0, 0): ("CS201", "Dr. Ahmed", "R102"),   # teacher clash with CS101
        (1, 1): ("NET201", "Dr. Omar", "R101"),   # room clash with MATH101
        (1, 3): ("DB201", "Dr. Hana", "LAB2"),
        (2, 1): ("CS201", "Dr. Ahmed", "R201"),
        (3, 2): ("DB201", "Dr. Hana", "LAB2"),
        (3, 4): ("NET201", "Dr. Omar", "R102"),
        (4, 0): ("STAT201", "Dr. Karim", "R201"),
    },
}


def make_pdf(path):
    c = canvas.Canvas(str(path), pagesize=landscape(A4))
    W, H = landscape(A4)
    x0, y_top, cw, rh = 90, H - 110, 140, 80
    for group, cells in TIMETABLE.items():
        c.setFont("Helvetica-Bold", 16)
        c.drawString(40, H - 50, f"Timetable - Group: {group}")
        c.setFont("Helvetica-Bold", 11)
        for d, name in enumerate(DAYS):
            c.drawCentredString(x0 + d * cw + cw / 2, y_top + 8, name)
        for p, name in enumerate(PERIODS):
            y = y_top - (p + 1) * rh
            c.drawString(40, y + rh / 2 - 4, name)
            for d in range(len(DAYS)):
                c.rect(x0 + d * cw, y, cw, rh)
        c.setFont("Helvetica", 10)
        for (d, p), lines in cells.items():
            y = y_top - (p + 1) * rh
            for i, text in enumerate(lines):
                c.drawCentredString(x0 + d * cw + cw / 2, y + rh - 22 - i * 16, text)
        c.showPage()
    c.save()


def make_png(path, group):
    cells = TIMETABLE[group]
    cw, rh, x0, y0 = 180, 100, 90, 110
    img = Image.new("RGB", (x0 + cw * len(DAYS) + 30, y0 + rh * len(PERIODS) + 30), "white")
    dr = ImageDraw.Draw(img)
    try:
        font, bold, title = (ImageFont.truetype("arial.ttf", 18), ImageFont.truetype("arialbd.ttf", 20),
                             ImageFont.truetype("arialbd.ttf", 26))
    except OSError:
        font = bold = title = ImageFont.load_default()
    dr.text((30, 25), f"Timetable - Group: {group}", fill="black", font=title)
    for d, name in enumerate(DAYS):
        dr.text((x0 + d * cw + cw / 2, y0 - 22), name, fill="black", font=bold, anchor="mm")
    for p, name in enumerate(PERIODS):
        y = y0 + p * rh
        dr.text((30, y + rh / 2), name, fill="black", font=bold, anchor="lm")
        for d in range(len(DAYS)):
            dr.rectangle([x0 + d * cw, y, x0 + (d + 1) * cw, y + rh], outline="gray", width=2)
    for (d, p), lines in cells.items():
        y = y0 + p * rh
        dr.rectangle([x0 + d * cw + 2, y + 2, x0 + (d + 1) * cw - 2, y + rh - 2], fill="#dbe9f6")
        for i, text in enumerate(lines):
            dr.text((x0 + d * cw + cw / 2, y + 24 + i * 26), text, fill="black", font=font, anchor="mm")
    img.save(path)


if __name__ == "__main__":
    make_pdf(OUT / "sample_timetable.pdf")
    for g in TIMETABLE:
        make_png(OUT / f"sample_screenshot_{g}.png", g)
    print("written to", OUT)
