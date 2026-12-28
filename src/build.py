"""Ενημερώνει τα δεδομένα, τρέχει το μοντέλο και γράφει public/index.html και report.md.

python src/build.py             κανονικό τρέξιμο
python src/build.py --offline   χωρίς Wikipedia
"""
import argparse
import csv
import datetime as dt
import json

import data
import log
import model
from data import PARTIES, ROOT


def month_key(d):
    return f"{d.year % 100:02d}{d.month:02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--log", action="store_true", help="γράφει τη σημερινή πρόβλεψη στο ημερολόγιο")
    ap.add_argument("--today", type=dt.date.fromisoformat, default=dt.date.today())
    a = ap.parse_args()
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    problems = []

    if not a.offline:
        try:
            import wikipedia
            wikipedia.update(a.today)
        except Exception as e:      # η σελίδα συνεχίζει με το τελευταίο καλό αντίγραφο
            problems.append(f"Η Wikipedia δεν διαβάστηκε: {type(e).__name__}: {e}")

    manual, _ = data.load(ROOT / "data" / "polls.csv", a.today, strict=True)
    wiki, bad = data.load(ROOT / "data" / "wikipedia.csv", a.today, strict=False)
    problems += bad
    polls, added, differences = data.merge(manual, wiki, data.load_checked(ROOT / "data" / "checked.csv"))
    since = dt.date.fromisoformat(cfg["first_poll_date"])
    polls = [p for p in polls if p["end"] >= since]

    P, hl = model.Polls(polls), cfg["half_life_days"]
    last = max(p["end"] for p in polls)
    house = model.house_effects(P)
    avg, w = model.average(P, last.toordinal(), hl, house)
    share = w / w.sum() * 100

    rows = model.past_errors()
    early = model.past_errors("early_polls.csv")
    fit = model.fit_errors(rows)
    final = lambda v: model.final_sd(v, fit)
    periods = model.period_factors(rows, early, fit, cfg)     # c ήρεμη, m μέση, r ταραγμένη
    n, corr = cfg["simulations"], cfg["elas_pasok_correlation"]
    dates = [dict(id="now", label="σήμερα", days=0, date="now")]
    for i, e in enumerate(cfg["elections"]):
        d = dt.date.fromisoformat(e["date"])
        if d >= a.today:
            dates.append(dict(id=f"e{i}", label=e["label"], days=(d - last).days, date=e["date"]))
    gov = model.governing(early, cfg["governing"])
    full_rally = round(float(model.np.mean([r - p for _, _, p, r in gov])), 1)
    rallies = [0, round(full_rally / 2, 1), full_rally]       # ο τελευταίος χαρακτήρας του κλειδιού: 0, 1, 2
    sc = {}
    for d in dates:
        for t in (3, 5):
            for q, k in periods.items():
                for i, points in enumerate(rallies if d["date"] != "now" else [0]):
                    sd = lambda v, days=d["days"], k=k: k * model.total_sd(v, days, fit, cfg)
                    sc[f"{d['id']}{t}{q}{i}"] = model.summary(model.rally(avg, points), sd, t, n, corr, full=True)

    # Ιστορικό: σταθεροί μήνες έως 5/2026, μετά το τέλος κάθε μήνα και η τελευταία μέτρηση
    history = []
    with open(ROOT / "data" / "history_months.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            history.append((r["month"][2:4] + r["month"][5:], model.np.array([float(r[k]) for k in PARTIES])))
    for end in model.month_ends(since, last):
        if any(p["end"].year == end.year and p["end"].month == end.month and p["end"].day > 5 for p in polls):
            history.append((month_key(end), model.average(P, end.toordinal(), hl, house)[0]))
    if history[-1][0] == month_key(last):
        history.pop()
    history.append((month_key(last), avg))
    h = []
    for k, v in history:
        s = model.summary(v, final, 3, n, corr)
        h.append([k, s["maj"], s["ndpas"]])

    if a.log:
        log.write([log.row(a.today, d["date"], cfg["model_version"], last, len(polls), sc[d["id"] + "3m0"]) for d in dates])
    target = dates[min(1, len(dates) - 1)]
    diary = [[r["date"], float(r["maj"]), float(r["ndpas"]), r["model"]] for r in log.read() if r["election"] == target["date"]]

    simple, ours, tested = model.check(P, hl)
    cov, ncov = model.coverage(rows, rows)
    shown = sorted((i for i in range(len(polls)) if share[i] >= 1), key=lambda i: -share[i])
    r1 = lambda v: None if v is None else round(v, 1)
    out = dict(
        updated=last.strftime("%d/%m/%Y"), dates=[dict(id=d["id"], label=d["label"]) for d in dates], sc=sc, h=h,
        p=[[polls[i]["firm"], polls[i]["end"].strftime("%d/%m"), round(float(share[i]))] + [r1(polls[i]["votes"][k]) for k in PARTIES] for i in shown],
        now=[round(float(v), 1) for v in avg], diary=diary, target=target["label"],
        hs=[[f, int((P.firm == f).sum())] + [round(float(v), 1) for v in house[f][:6]] for f in house],
        bt=[[e, round(p, 1), r] for e, party, p, r, _ in rows if party == "ΝΔ"], cov=cov, ncov=ncov, months=model.by_month(rows, early, cfg), gov=gov, rally=rallies,
        test=None if ours is None else [round(simple, 2), round(ours, 2), tested], total=len(polls))
    blob = json.dumps(out, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    page = (ROOT / "site" / "template.html").read_text(encoding="utf-8")
    if page.count("/*DATA*/null") != 1:
        raise RuntimeError("το template δεν έχει τη θέση των δεδομένων")
    (ROOT / "public").mkdir(exist_ok=True)
    (ROOT / "public" / "index.html").write_text(page.replace("/*DATA*/null", blob), encoding="utf-8")

    key = dates[1]["id"] if len(dates) > 1 else "now"
    s = sc[key + "3m0"]
    print(f"{len(polls)} δημοσκοπήσεις έως {last}. ΝΔ {avg[0]:.1f}%, αυτοδυναμία {s['maj']}%, ΝΔ+ΠΑΣΟΚ {s['ndpas']}%")
    report = []
    if problems:
        report += ["## Προβλήματα", *[f"- {x}" for x in problems], ""]
    if differences:
        report += ["## Διαφορές από τη Wikipedia", *[f"- {x}" for x in differences], ""]
    added = [p for p in added if (a.today - p["end"]).days <= 14]     # οι παλιές δεν χρειάζονται ειδοποίηση
    if added:
        report += ["## Ήρθαν μόνο από τη Wikipedia", *[f"- {p['firm']}, έως {p['end']}" for p in added], ""]
    (ROOT / "report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report) or "Τίποτα προς έλεγχο.")


if __name__ == "__main__":
    main()
