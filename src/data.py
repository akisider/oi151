"""Διάβασμα, έλεγχος και ένωση των δημοσκοπήσεων."""
import csv
import datetime as dt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PARTIES = ["ND", "ELAS", "PASOK", "EL", "KKE", "PE", "SYM", "ELP", "FL", "M25", "SYR", "NIKI"]
REQUIRED = PARTIES[:6]
FIELDS = ["firm", "end", "sample", "kind", "undecided"] + PARTIES + ["source"]


class BadPoll(ValueError):
    pass


def number(text):
    text = (text or "").strip().replace(",", ".")
    return float(text) if text else None


def parse_row(row, today):
    """Μετατρέπει μια γραμμή του CSV σε δημοσκόπηση ή σηκώνει BadPoll με εξήγηση."""
    try:
        firm = (row["firm"] or "").strip()
        end = dt.date.fromisoformat((row["end"] or "").strip())
        sample = int(row["sample"])
        votes = {p: number(row[p]) for p in PARTIES}
        undecided = number(row["undecided"])
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        raise BadPoll(f"λάθος μορφή ({e})")
    kind = (row.get("kind") or "estimate").strip()
    if not firm:
        raise BadPoll("λείπει η εταιρεία")
    if end > today:
        raise BadPoll(f"η ημερομηνία {end} είναι στο μέλλον")
    if not 300 <= sample <= 50000:
        raise BadPoll(f"περίεργο δείγμα: {sample}")
    missing = [p for p in REQUIRED if votes[p] is None]
    if missing:
        raise BadPoll("λείπουν ποσοστά: " + ", ".join(missing))
    if any(v is not None and not 0 <= v <= 60 for v in votes.values()):
        raise BadPoll("ποσοστό εκτός ορίων 0–60")
    if kind == "intention":
        if undecided is None or not 0 < undecided < 50:
            raise BadPoll("στην πρόθεση ψήφου χρειάζεται η στήλη undecided")
        votes = {p: None if v is None else v / (1 - undecided / 100) for p, v in votes.items()}
    elif kind != "estimate":
        raise BadPoll("το kind πρέπει να είναι estimate ή intention")
    total = sum(v for v in votes.values() if v is not None)
    if not 80 <= total <= 101:
        raise BadPoll(f"τα ποσοστά αθροίζουν σε {total:.1f}")
    return dict(firm=firm, end=end, sample=sample, votes=votes, source=(row.get("source") or "").strip())


def load(path, today, strict):
    """strict=True σταματά στο πρώτο λάθος, αλλιώς παραλείπει τη γραμμή και το αναφέρει."""
    polls, problems = [], []
    if not path.exists():
        return polls, problems
    with open(path, encoding="utf-8-sig", newline="") as f:
        for line, row in enumerate(csv.DictReader(f), start=2):
            if not any((str(v) if v else "").strip() for v in row.values()):
                continue
            try:
                polls.append(parse_row(row, today))
            except BadPoll as e:
                msg = f"{path.name}, γραμμή {line} ({row.get('firm')}, {row.get('end')}): {e}"
                if strict:
                    raise BadPoll(msg)
                problems.append(msg)
    return polls, problems


def same_poll(a, b):
    if a["firm"].casefold() != b["firm"].casefold():
        return False
    days = abs((a["end"] - b["end"]).days)
    close = all(abs(a["votes"][p] - b["votes"][p]) <= 0.2 for p in REQUIRED[:3])
    return days <= 1 or (days <= 5 and close)


def load_checked(path):
    """Διαφορές που έχουν ελεγχθεί. Αν αλλάξει το νούμερο της Wikipedia, εμφανίζονται ξανά."""
    if not path.exists():
        return set()
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {(r["firm"].strip().casefold(), r["end"].strip(), r["party"].strip(), f"{number(r['wikipedia']):.1f}") for r in csv.DictReader(f)}


def merge(manual, wiki, checked=frozenset()):
    """Το χειροκίνητο αρχείο υπερισχύει. Επιστρέφει (όλες, νέες από wiki, διαφορές)."""
    merged, added, differences = list(manual), [], []
    for w in wiki:
        match = next((m for m in manual if same_poll(m, w)), None)
        if match is None:
            merged.append(w)
            added.append(w)
            continue
        for p in PARTIES:
            mine, theirs = match["votes"][p], w["votes"][p]
            if mine is None or theirs is None or abs(mine - theirs) <= 0.15:
                continue
            if (match["firm"].casefold(), match["end"].isoformat(), p, f"{theirs:.1f}") not in checked:
                differences.append(f"{match['firm']} {match['end']}, {p}: δικό σου {mine:.1f}, Wikipedia {theirs:.1f}")
    merged.sort(key=lambda p: (p["end"], p["firm"]), reverse=True)
    return merged, added, differences
