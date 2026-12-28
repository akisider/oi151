"""Ημερολόγιο προβλέψεων: μία γραμμή για κάθε μέρα και κάθε πιθανή ημερομηνία εκλογών.

Οι παλιές γραμμές δεν αλλάζουν ποτέ. Αν το πρόγραμμα τρέξει ξανά την ίδια μέρα, μένει η τελευταία πρόβλεψη της μέρας.
"""
import csv

from data import PARTIES, ROOT

PATH = ROOT / "data" / "forecast_log.csv"
EVENTS = ["maj", "first", "second", "ndpas", "ndright", "left"]
FIELDS = ["date", "election", "model", "last_poll", "polls"] + EVENTS + [f"{p}_{c}" for p in PARTIES for c in ("vote", "low", "high", "in")]


def row(date, election, version, last_poll, polls, s):
    r = dict(date=date.isoformat(), election=election, model=version, last_poll=last_poll.isoformat(), polls=polls)
    r.update({k: s[k] for k in EVENTS})
    for p, v in s["part"].items():
        r.update({f"{p}_vote": v["v"], f"{p}_low": v["x"][0], f"{p}_high": v["x"][1], f"{p}_in": v["inn"]})
    return {k: str(v) for k, v in r.items()}


def read(path=PATH):
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(new, path=PATH):
    today = new[0]["date"]
    old = [r for r in read(path) if r["date"] != today]
    if any(r["date"] > today for r in old):
        raise RuntimeError("το ημερολόγιο έχει γραμμές από το μέλλον")
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(old + new)
