"""One Excel workbook with the records of both sample weeks, for review.

    python scripts/make_sample_weeks.py      # first: writes the CSVs
    python scripts/export_sample_xlsx.py     # -> outputs/v2/sample_weeks.xlsx

Needs openpyxl. Simulator-only values (probabilities, the uniform draw, the
rule contributions) are kept on their own sheet, apart from the records a
hospital would have.
"""
import argparse
from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from hif.sim.rules import load_rules

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="outputs/v2/sample_weeks")
ap.add_argument("--out", default="outputs/v2/sample_weeks.xlsx")
a = ap.parse_args()
src = Path(a.src)

SHEETS = [  # sheet, csv, Hebrew explanation
    ("violence", "violence", "אירועי אלימות: מתי, איפה, חומרה (1 מילולי, 2 פיזי, 3 פציעה), מי תקף, מול איזה איש צוות"),
    ("admissions", "patient_admission", "רשומת כניסה של מטופל, כולל מי ששהה במחלקה בתחילת השבוע"),
    ("discharges", "patient_discharge", "רשומת שחרור: ייעוצים, זמן המתנה, שביעות רצון (ריק = לא מילא סקר)"),
    ("shift_staffing", "shift_staffing", "כל 8 שעות: כמה רופאים, אחיות, קבלה, צוות טכני ומאבטחים"),
    ("staff_events", "staff_shift_event", "מי מהצוות התחיל או סיים משמרת"),
    ("staff_roster", "staff_roster", "רשימת הצוות: תפקיד, ותק, מגדר (1 = גבר)"),
    ("ward_hour", "ward_hour", "מצב המחלקה בכל שעה: עומס, המתנה, יחס צוות-מטופלים"),
    ("external_hour", "external_hour", "יום בשבוע, חג, חופשה, מצב ביטחוני (0 רגוע, 1 קשה), טמפרטורה"),
    ("decision", "incident_breakdown", "רק בסימולטור: כמה כל חוק הוסיף ללוג-סיכויים של כל אירוע, ההסתברות (p_hour) והמספר שהוגרל (u_draw)"),
]
SIM_ONLY = ["p_hour", "top_factors"]
WEEK = {"normal": "רגיל 16-22.11.2025", "holiday": "פסח 13-19.4.2025"}

frames = {}
for sheet, csv, _ in SHEETS:
    if csv == "staff_roster":
        frames[sheet] = pd.read_csv(src / "normal" / f"{csv}.csv")
        continue
    parts = []
    for wk, label in WEEK.items():
        d = pd.read_csv(src / wk / f"{csv}.csv")
        if csv == "violence":
            d = d.drop(columns=SIM_ONLY)
        d.insert(0, "week", label)
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d["time"] = pd.to_datetime(d["time"])
    frames[sheet] = d

names = {r["id"]: f"{r['id']} {'staff ' if r['level'] == 'staff' and r['variable'] == 'male' else ''}{r['variable']}"
         for r in load_rules()["rules"]}
frames["decision"] = frames["decision"].rename(columns=names)
for d in frames.values():
    for c in d.select_dtypes("float"):
        d[c] = d[c].round(6 if c in ("p_hour", "u_draw", "p_patient", "p_escort") else 3)

effect = pd.read_csv(src / "holiday_effect.csv")
with pd.ExcelWriter(a.out, engine="openpyxl", datetime_format="yyyy-mm-dd hh:mm") as xw:
    readme = pd.DataFrame([(s, len(frames[s]), t) for s, _, t in SHEETS], columns=["גיליון", "שורות", "מה יש בו"])
    readme.to_excel(xw, sheet_name="הסבר", index=False, startrow=3)
    effect.insert(1, "שבוע", ["שבוע רגיל", "שבוע פסח בלי חוק החג (אותם מטופלים והגרלות)", "שבוע פסח"])
    eff = effect[["שבוע", "expected_incidents", "incidents"]].round(1)
    eff.columns = ["שבוע", "אירועים צפויים", "אירועים שהוגרלו"]
    eff.to_excel(xw, sheet_name="הסבר", index=False, startrow=6 + len(readme))
    ws = xw.sheets["הסבר"]
    ws["A1"] = "דוגמת נתונים מהסימולטור: שבוע רגיל ושבוע פסח"
    ws["A1"].font = Font(bold=True, size=14)
    ws["A2"] = "נתונים מדומים. החוקים מהמסמך של 14.12.2026, המספרים הם הנחות זמניות."
    ws.sheet_view.rightToLeft = True
    for col, wd in zip("ABC", (48, 18, 100)):
        ws.column_dimensions[col].width = wd
    for s, d in frames.items():
        d.to_excel(xw, sheet_name=s, index=False)
        ws = xw.sheets[s]
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for i, c in enumerate(d.columns, 1):
            ws.column_dimensions[get_column_letter(i)].width = 22 if c in ("week", "time") else max(11, len(str(c)) + 4)
            cell = ws.cell(1, i)
            cell.fill = PatternFill("solid", fgColor="7A3B12" if s == "decision" else "1F4E4A")
            cell.font = Font(bold=True, color="FFFFFF")
            cell.alignment = Alignment(horizontal="center")
print(f"wrote {a.out}:", {k: len(v) for k, v in frames.items()})
