"""Σταθμισμένος μέσος όρος και προσομοίωση εκλογών."""
import csv
import datetime as dt
from math import sqrt

import numpy as np

from data import PARTIES, ROOT

ND, ELAS, PASOK, EL, KKE, PE, SYM, ELP, FL, M25, SYR, NIKI = range(12)


# ---------- Μέσος όρος ----------
class Polls:
    def __init__(self, polls):
        self.firm = np.array([p["firm"] for p in polls])
        self.day = np.array([p["end"].toordinal() for p in polls])
        self.sample = np.array([p["sample"] for p in polls], float)
        self.y = np.array([[np.nan if p["votes"][k] is None else p["votes"][k] for k in PARTIES] for p in polls])

    def until(self, day, strictly=False):
        m = self.day < day if strictly else self.day <= day
        new = object.__new__(Polls)
        new.firm, new.day, new.sample, new.y = self.firm[m], self.day[m], self.sample[m], self.y[m]
        return new


def weights(p, at, half_life, one_sided=True):
    w = 0.5 ** (np.abs(at - p.day) / half_life)
    if one_sided:
        w = np.where(p.day <= at, w, 0)
    for f in set(p.firm):          # όποια εταιρεία δημοσιεύει συχνά δεν κυριαρχεί
        m = p.firm == f
        if w[m].sum() > 1:
            w[m] /= np.sqrt(w[m].sum())
    return w * np.sqrt(np.clip(p.sample / 1000, 0.5, 2.25))


def mean(y, w):
    ok = ~np.isnan(y)
    ww = np.where(ok, w[:, None], 0)
    return (np.where(ok, y, 0) * ww).sum(0) / np.maximum(ww.sum(0), 1e-12)


def house_effects(p, half_life=21, shrink=2, rounds=25):
    """Σταθερή απόκλιση κάθε εταιρείας από την κοινή τάση. Λίγες μετρήσεις -> μικρή διόρθωση."""
    h = {f: np.zeros(12) for f in sorted(set(p.firm))}
    ws = [weights(p, d, half_life, False) for d in p.day]
    for _ in range(rounds):
        adj = p.y - np.array([h[f] for f in p.firm])
        r = p.y - np.array([mean(adj, w) for w in ws])
        for f in h:
            m = p.firm == f
            h[f] = np.nansum(r[m], 0) / ((~np.isnan(r[m])).sum(0) + shrink)
        mid = np.mean(list(h.values()), 0)
        h = {f: v - mid for f, v in h.items()}
    return h


def average(p, at, half_life, house):
    p = p.until(at)
    adj = p.y - np.array([house.get(f, np.zeros(12)) for f in p.firm])
    w = weights(p, at, half_life)
    return mean(adj, w), w


def check(p, half_life, days=100):
    """Μαντεύει κάθε πρόσφατη μέτρηση από τις προηγούμενες: απλός μέσος όρος έναντι μοντέλου."""
    simple, ours = [], []
    for i in np.where(p.day >= p.day.max() - days)[0]:
        past = p.until(p.day[i], strictly=True)
        recent = past.y[past.day >= p.day[i] - 30]
        if len(recent) < 5:
            continue
        h = house_effects(past)
        guess = average(past, p.day[i], half_life, h)[0] + h.get(p.firm[i], np.zeros(12))
        simple.append(p.y[i, :6] - np.nanmean(recent[:, :6], 0))
        ours.append(p.y[i, :6] - guess[:6])
    rms = lambda e: float(np.sqrt(np.nanmean(np.square(e)))) if e else None
    return rms(simple), rms(ours), len(ours)


# ---------- Αβεβαιότητα ----------
def shape(v):
    return np.sqrt(v * (100 - v)) / 100


def past_errors():
    with open(ROOT / "data" / "past_elections.csv", encoding="utf-8-sig") as f:
        return [(r["election"], r["party"], float(r["polls"]), float(r["result"])) for r in csv.DictReader(f)]


def error_scale(rows):
    return float(np.sqrt(np.mean([((r - p) / shape(p)) ** 2 for _, _, p, r in rows])))


def coverage(rows):
    """Πόσα αποτελέσματα πέφτουν στο εύρος 80%, όταν κάθε εκλογή λείπει από τη βαθμονόμηση."""
    t = np.random.default_rng(1).standard_t(5, 400_000) / sqrt(5 / 3)
    q = np.quantile(np.abs(t), 0.8)
    hits = [abs(r - p) <= q * error_scale([x for x in rows if x[0] != e]) * shape(p) for e, _, p, r in rows]
    return round(100 * float(np.mean(hits))), len(hits)


def scale_at(base, days, drift):
    months = max(0, days) / 30.44
    return sqrt(base ** 2 + float(np.interp(months, range(len(drift)), drift)) ** 2)


# ---------- Προσομοίωση ----------
def seats(x, threshold):
    """Νόμος 4654/2020: μπόνους 20 έδρες στο 25%, +1 ανά μισή μονάδα, έως 50 στο 40%."""
    e = np.where(x >= threshold, x, 0)
    top, first = e.max(1), e.argmax(1)
    bonus = np.where(top < 25, 0, np.minimum(50, 20 + np.floor((top - 25) * 2))).astype(int)
    quota = e / e.sum(1, keepdims=True) * (300 - bonus)[:, None]
    s = np.floor(quota).astype(int)
    left = 300 - bonus - s.sum(1)
    rank = np.argsort(np.argsort(-(quota - s), 1), 1)
    s += rank < left[:, None]
    s[np.arange(len(s)), first] += bonus
    return s


def simulate(avg, scale, threshold, n, corr, seed=7):
    r = np.random.default_rng(seed)
    m = np.append(avg, max(0, 100 - avg.sum()))
    z = r.standard_normal((n, 13))
    z[:, PASOK] = corr * z[:, ELAS] + sqrt(1 - corr ** 2) * z[:, PASOK]
    tail = np.sqrt(3 / r.chisquare(5, (n, 1)))       # κοινές «παχιές ουρές», t με 5 β.ε.
    x = np.where(m > 0, np.clip(m + z * tail * scale * shape(np.clip(m, 0, 99.9)), 0.05, None), 0)
    x = (x / x.sum(1, keepdims=True) * 100)[:, :12]
    return x, seats(x, threshold)


def summary(avg, scale, threshold, n, corr):
    x, s = simulate(avg, scale, threshold, n, corr)
    pct = lambda c: round(float(np.mean(c)) * 100, 1)
    maj = lambda *i: pct(s[:, list(i)].sum(1) >= 151)
    order = np.argsort(-x, 1)
    hist = np.bincount(np.clip((s[:, ND] - 1) // 5, 0, 40), minlength=41) / n * 100
    part = {}
    for i, k in enumerate(PARTIES):
        part[k] = dict(v=round(float(avg[i]), 1), s=[round(float(q)) for q in np.percentile(s[:, i], [10, 50, 90])], inn=pct(s[:, i] > 0))
    return dict(maj=maj(ND), first=pct(order[:, 0] == ND), second=pct(order[:, 1] == ELAS), psecond=pct(order[:, 1] == PASOK),
                ndpas=maj(ND, PASOK), ndright=maj(ND, EL, FL), left=maj(ELAS, PASOK, KKE, PE, M25), ep=maj(ELAS, PASOK),
                b25=pct(x[:, ND] < 25), hist=[round(float(v), 2) for v in hist],
                n=[int(v) for v in np.percentile((s > 0).sum(1), [10, 50, 90])], part=part)


def month_ends(first, last):
    """Τέλος κάθε μήνα από first έως πριν από last."""
    y, m = first.year, first.month
    while True:
        nxt = dt.date(y + m // 12, m % 12 + 1, 1)
        end = nxt - dt.timedelta(days=1)
        if end >= last:
            return
        yield end
        y, m = nxt.year, nxt.month
