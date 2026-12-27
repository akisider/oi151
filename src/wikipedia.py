"""Διαβάζει τον κύριο πίνακα δημοσκοπήσεων από την αγγλική Wikipedia.

Αν οι στήλες δεν αναγνωρίζονται με σιγουριά, σταματά αντί να μαντέψει.
Εκτέλεση μόνο του: python src/wikipedia.py   (γράφει data/wikipedia.csv)
"""
import csv
import datetime as dt
import json
import re
import sys
import urllib.request

from bs4 import BeautifulSoup

from data import FIELDS, PARTIES, REQUIRED, ROOT

PAGE = "Opinion_polling_for_the_next_Greek_parliamentary_election"
API = f"https://en.wikipedia.org/w/api.php?action=parse&page={PAGE}&prop=text&redirects=1&format=json&formatversion=2"
SOURCE = f"https://en.wikipedia.org/wiki/{PAGE}"
AGENT = "oi151-forecast/1.0 (GitHub Actions; one request per day)"

# Κείμενο κεφαλίδας (πεζά) -> κόμμα. Αν η Wikipedia αλλάξει συντομογραφία, πρόσθεσέ την εδώ.
HEADERS = {
    "ND": ["nd", "new democracy"],
    "ELAS": ["elas", "el.a.s.", "ελας"],
    "PASOK": ["pasok", "pasok-kinal", "pasok–kinal", "pasok - movement for change"],
    "EL": ["el", "greek solution"],
    "KKE": ["kke", "communist party of greece"],
    "PE": ["pe", "course of freedom"],
    "SYM": ["se", "symmachia ellinon", "alliance of greeks"],
    "ELP": ["elpida", "elpida for democracy", "hope for democracy"],
    "FL": ["fl", "voice of reason"],
    "M25": ["m25", "μ25", "mera25"],
    "SYR": ["syriza", "syriza-ps", "syriza–ps"],
    "NIKI": ["niki", "victory"],
}
FIRMS = {
    "pulse rc": "Pulse", "pulse": "Pulse", "metron analysis": "Metron", "metron": "Metron",
    "palmos analysis": "Palmos", "palmos": "Palmos", "real polls": "Real Polls", "realpolls": "Real Polls",
    "marc": "Marc", "alco": "Alco", "gpo": "GPO", "mrb": "MRB", "interview": "Interview",
    "opinion poll": "Opinion Poll", "prorata": "Prorata",
}
MONTHS = {m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
STOP = re.compile(r"scenario|hypothetical|leadership|prime minister|regional|constituen|approval|preferred", re.I)


class LayoutChanged(RuntimeError):
    pass


def clean(cell):
    cell = BeautifulSoup(str(cell), "html.parser")
    for t in cell.select("sup, style, script"):
        t.decompose()
    return re.sub(r"\s+", " ", cell.get_text(" ")).strip()


def header_names(cell):
    names = [clean(cell)]
    names += [t.get("title", "") for t in cell.select("[title]")]
    names += [t.get("alt", "") for t in cell.select("img[alt]")]
    return [re.sub(r"\s*\((greece|political party|greek political party)\)", "", n, flags=re.I).strip().casefold() for n in names if n]


def grid(table):
    """Απλώνει rowspan/colspan ώστε κάθε γραμμή να έχει όλα τα κελιά της."""
    out, pending = [], {}
    for tr in table.find_all("tr"):
        row, col = [], 0
        cells = iter(tr.find_all(["td", "th"], recursive=False))
        while True:
            if col in pending:
                cell, left = pending[col]
                row.append(cell)
                if left > 1:
                    pending[col] = (cell, left - 1)
                else:
                    del pending[col]
                col += 1
                continue
            cell = next(cells, None)
            if cell is None:
                if any(c > col for c in pending):
                    row.append(None)
                    col += 1
                    continue
                break
            span = lambda a: int(cell.get(a)) if str(cell.get(a, "")).isdigit() and int(cell.get(a)) else 1
            for _ in range(min(span("colspan"), 60)):
                row.append(cell)
                if span("rowspan") > 1:
                    pending[col] = (cell, span("rowspan") - 1)
                col += 1
        out.append(row)
    return out


def columns(rows):
    """Βρίσκει ποια στήλη είναι ποιο κόμμα. Επιστρέφει None αν δεν είναι πίνακας δημοσκοπήσεων."""
    found = {}
    for row in rows[:3]:
        for i, cell in enumerate(row):
            if cell is None or cell.name != "th":
                continue
            names = header_names(cell)
            text = names[0] if names else ""
            if "polling firm" in text:
                found.setdefault("firm", {i})
            elif "fieldwork" in text or text == "date":
                found.setdefault("date", {i})
            elif "sample" in text:
                found.setdefault("sample", {i})
            for party, options in HEADERS.items():
                if any(n in options for n in names):
                    found.setdefault(party, set()).add(i)
    if not {"firm", "date", "sample"} <= found.keys() or "ELAS" not in found:
        return None
    unclear = [k for k, v in found.items() if len(v) != 1]
    missing = [p for p in REQUIRED if p not in found]
    if unclear or missing:
        raise LayoutChanged(f"δεν αναγνωρίζω τις στήλες (λείπουν: {missing}, διπλές: {unclear})")
    return {k: min(v) for k, v in found.items()}


def end_date(text, year, today):
    hits = re.findall(r"(\d{1,2})\s+([A-Za-z]{3})[a-z]*\.?(?:\s+(\d{4}))?", text)
    if not hits or hits[-1][1].lower() not in MONTHS:
        return None
    day, month, own_year = hits[-1]
    y = int(own_year) if own_year else year or today.year
    try:
        d = dt.date(y, MONTHS[month.lower()], int(day))
        return d.replace(year=y - 1) if not own_year and not year and d > today else d
    except ValueError:
        return None


def firm_name(text):
    name = re.split(r"\s*/\s*", text)[0].strip()
    name = re.sub(r"[^\w .&-]", "", name)[:40].strip()
    return FIRMS.get(name.casefold(), name)


def first_number(text):
    m = re.match(r"\s*(\d{1,2}(?:[.,]\d+)?)\s*%?(?:\s|$)", text)
    return m.group(1).replace(",", ".") if m else ""


def parse(html, since, today):
    soup = BeautifulSoup(html, "html.parser")
    polls, matched, year = [], 0, None
    for el in soup.find_all(["h2", "h3", "h4", "table"]):
        if el.name != "table":
            title = el.get_text(" ")
            if STOP.search(title) and matched:
                break
            y = re.search(r"\b(20\d\d)\b", title)
            year = int(y.group(1)) if y else None
            continue
        if "wikitable" not in (el.get("class") or []):
            continue
        rows = grid(el)
        cols = columns(rows)
        if cols is None:
            continue
        matched += 1
        for row in rows[1:]:
            text = lambda k: clean(row[cols[k]]) if k in cols and cols[k] < len(row) and row[cols[k]] is not None else ""
            sample = re.sub(r"[^\d]", "", text("sample"))
            end = end_date(text("date"), year, today)
            if not sample or end is None or end < since or end > today:
                continue
            item = dict(firm=firm_name(text("firm")), end=end.isoformat(), sample=sample, kind="estimate", undecided="", source=SOURCE)
            item.update({p: first_number(text(p)) for p in PARTIES})
            if all(item[p] for p in REQUIRED):
                polls.append(item)
    if not matched:
        raise LayoutChanged("δεν βρήκα τον πίνακα δημοσκοπήσεων")
    if not polls:
        raise LayoutChanged("ο πίνακας βρέθηκε, αλλά χωρίς δημοσκοπήσεις που να διαβάζονται")
    return polls


def fetch():
    req = urllib.request.Request(API, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["parse"]["text"]


def update(today):
    since = dt.date.fromisoformat(json.loads((ROOT / "config.json").read_text(encoding="utf-8"))["first_poll_date"])
    polls = parse(fetch(), since, today)
    path = ROOT / "data" / "wikipedia.csv"
    old = sum(1 for _ in open(path, encoding="utf-8")) - 1 if path.exists() else 0
    if len(polls) < old * 0.8:
        raise LayoutChanged(f"βρήκα μόνο {len(polls)} δημοσκοπήσεις, ενώ πριν ήταν {old}")
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(polls)
    return len(polls)


if __name__ == "__main__":
    print(update(dt.date.today()), "δημοσκοπήσεις")
    sys.exit(0)
