"""Per-patient date shifting for text sent to the cloud (round 7).

Every date in the payload, question and options moves by one offset per patient (365-1095 days, either
direction, seeded by the patient id), so intervals and order are preserved and the answer letter stays valid.
Full dates move by days; "Month YYYY" by whole months; bare years (only after in/since/from/until/by/of/year/early/
late/mid, so doses like "2000 mg" are untouched) by whole years. Ratios like 3/5 are not dates and are untouched.
"""
import calendar, datetime as dt, hashlib, random, re

MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m} | {m.lower(): i for i, m in enumerate(calendar.month_abbr) if m} | {"sept": 9}
_MON = r"(January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)"
PATTERNS = [
    ("ymd", re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")),
    ("mdy", re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4}|\d{2})\b")),
    ("dmy_dot", re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(\d{4}|\d{2})\b")),
    ("mon_d_y", re.compile(_MON + r"\.? (\d{1,2})(st|nd|rd|th)?,? (\d{4})\b")),
    ("mon_y", re.compile(_MON + r" (\d{4})\b")),
    ("year", re.compile(r"\b(in|since|from|until|by|of|year|early|late|mid)( |-)((?:19|20)\d{2})\b(?![-/.]\d)", re.I)),
]


def offset_days(patient_id):
    r = random.Random(int(hashlib.sha256(f"dateshift:{patient_id}".encode()).hexdigest()[:12], 16))
    return r.choice((-1, 1)) * r.randint(365, 1095)


def _year(y):
    return int(y) + (2000 if int(y) < 50 else 1900) if len(y) == 2 else int(y)


def shift(text, days):
    years, months = round(days / 365.25), round(days / 30.44)
    add_months = lambda y, m: ((y * 12 + m - 1 + months) // 12, (y * 12 + m - 1 + months) % 12 + 1)

    def full(y, m, d):
        try:
            return dt.date(y, m, d) + dt.timedelta(days=days)
        except ValueError:
            return None

    def sub(kind, mt):
        g = mt.groups()
        if kind == "ymd":
            n = full(int(g[0]), int(g[1]), int(g[2]))
            return n.isoformat() if n else mt.group(0)
        if kind in ("mdy", "dmy_dot"):
            m, d = (int(g[0]), int(g[1])) if kind == "mdy" else (int(g[1]), int(g[0]))
            n = full(_year(g[2]), m, d)
            if not n:
                return mt.group(0)
            y = f"{n.year:04d}" if len(g[2]) == 4 else f"{n.year % 100:02d}"
            return f"{n.month:02d}/{n.day:02d}/{y}" if kind == "mdy" else f"{n.day:02d}.{n.month:02d}.{y}"
        if kind == "mon_d_y":
            n = full(int(g[3]), MONTHS[g[0].lower()], int(g[1]))
            return f"{calendar.month_name[n.month]} {n.day}, {n.year}" if n else mt.group(0)
        if kind == "mon_y":
            y, m = add_months(int(g[1]), MONTHS[g[0].lower()])
            return f"{calendar.month_name[m]} {y}"
        return f"{g[0]}{g[1]}{int(g[2]) + years}"

    for kind, pat in PATTERNS:  # most specific first; later patterns cannot re-match shifted output of earlier ones
        text = pat.sub(lambda mt, k=kind: sub(k, mt), text)
    return text


def shift_item(item, payload):
    """(payload, question, options) shifted with the item's patient offset."""
    d = offset_days(item["patient_id"])
    return shift(payload, d), shift(item["question"], d), shift(item["options"], d)


if __name__ == "__main__":  # self-check
    s = shift("Seen 03/15/2016 and 2016-03-15; MRI March 3, 2016; since 2009; in March 2016; dose 2000 mg; strength 3/5; "
              "as of 2016-03-15.", 400)
    assert s == ("Seen 04/19/2017 and 2017-04-19; MRI April 7, 2017; since 2010; in April 2017; dose 2000 mg; strength 3/5; "
                 "as of 2017-04-19."), s
    assert shift("2016-03-15", -400) == "2015-02-09"
    print("ok:", s)
