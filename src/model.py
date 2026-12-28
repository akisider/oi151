"""Σταθμισμένος μέσος όρος και προσομοίωση εκλογών."""
import base64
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


T5 = sqrt(3 / 5)        # κλίμακα ώστε η t με 5 β.ε. να έχει διασπορά 1


def past_errors(name="past_elections.csv"):
    with open(ROOT / "data" / name, encoding="utf-8-sig") as f:
        return [(r["election"], r["party"], float(r["polls"]), float(r["result"]), int(r["days"])) for r in csv.DictReader(f)]


def final_sd(v, fit):
    """Τυπικό λάθος τελικών δημοσκοπήσεων για κόμμα με ποσοστό v: a * (v/10)^b."""
    return fit[0] * (np.maximum(v, 0.01) / 10) ** fit[1]


def drift_sd(v, days, cfg):
    """Πόσο αλλάζει ένα ποσοστό μέχρι τις κάλπες."""
    table = cfg["drift_per_month"]
    return cfg["drift_multiplier"] * np.interp(np.maximum(0, days) / 30.44, range(len(table)), table) * shape(v)


def total_sd(v, days, fit, cfg):
    return np.sqrt(final_sd(v, fit) ** 2 + drift_sd(v, days, cfg) ** 2)


def fit_errors(rows):
    """Μέγιστη πιθανοφάνεια με t5, για να μην τα καθορίζει όλα μία εκλογή (ΣΥΡΙΖΑ, Μάιος 2023)."""
    p = np.array([r[2] for r in rows])
    e = np.array([r[3] for r in rows]) - p
    a, b = np.meshgrid(np.arange(0.5, 4, 0.05), np.arange(0, 1.51, 0.05), indexing="ij")
    s = a[..., None] * (p / 10) ** b[..., None] * T5
    ll = (-np.log(s) - 3 * np.log1p((e / s) ** 2 / 5)).sum(-1)
    i = np.unravel_index(ll.argmax(), ll.shape)
    return round(float(a[i]), 2), round(float(b[i]), 2)


def coverage(rows, targets, cfg=None):
    """Πόσα αποτελέσματα πέφτουν στο εύρος 80%, όταν κάθε εκλογή λείπει από τη βαθμονόμηση."""
    q = np.quantile(np.abs(np.random.default_rng(1).standard_t(5, 400_000)) * T5, 0.8)
    hits = []
    for e in dict.fromkeys(r[0] for r in targets):
        fit = fit_errors([r for r in rows if r[0] != e])
        for _, _, p, r, days in (x for x in targets if x[0] == e):
            sd = total_sd(p, days, fit, cfg) if cfg else final_sd(p, fit)
            hits.append(abs(r - p) <= q * sd)
    return round(100 * float(np.mean(hits))), len(hits)


def by_month(rows, early, cfg):
    """[μήνες πριν, % αποτελεσμάτων στο εύρος 80%, πλήθος, εκλογές] για κάθε απόσταση από τις κάλπες."""
    out = []
    for m in range(1, 7):
        part = [r for r in early if round(r[4] / 30.44) == m]
        if part:
            c, n = coverage(rows, part, cfg)
            out.append([m, c, n, len({r[0] for r in part})])
    return out


def governing(early, parties, months=2):
    """[εκλογές, κόμμα που κυβερνούσε, μετρήσεις τόσους μήνες πριν, αποτέλεσμα]."""
    return [[e, p, round(q, 1), r] for e, p, q, r, d in early if parties.get(e) == p and round(d / 30.44) == months]


def rally(avg, points):
    """Προσθέτει μονάδες στη ΝΔ και τις αφαιρεί αναλογικά από όλους τους άλλους."""
    out = avg * (100 - avg[ND] - points) / (100 - avg[ND])
    out[ND] = avg[ND] + points
    return out


def period_factors(rows, early, fit, cfg, rough="Μάι 2012"):
    """Πόσο στενότερο ή φαρδύτερο εύρος χρειάστηκε σε ήρεμες εκλογές και στην ταραγμένη του 2012."""
    data = [(r[0], (r[3] - r[2]) / total_sd(r[2], r[4], fit, cfg)) for r in rows + early]
    rms = lambda keep: float(np.sqrt(np.mean([z * z for e, z in data if keep(e)])))
    return dict(c=round(rms(lambda e: e != rough), 2), m=1.0, r=round(rms(lambda e: e == rough), 2))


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


def simulate(avg, sd, threshold, n, corr, seed=7):
    """sd: συνάρτηση που δίνει το τυπικό λάθος για κάθε ποσοστό."""
    r = np.random.default_rng(seed)
    m = np.append(avg, max(0, 100 - avg.sum()))
    z = r.standard_normal((n, 13))
    z[:, PASOK] = corr * z[:, ELAS] + sqrt(1 - corr ** 2) * z[:, PASOK]
    tail = np.sqrt(3 / r.chisquare(5, (n, 1)))       # κοινές «παχιές ουρές», t με 5 β.ε.
    x = np.where(m > 0, np.clip(m + z * tail * sd(m), 0.05, None), 0)
    x = (x / x.sum(1, keepdims=True) * 100)[:, :12]
    return x, seats(x, threshold)


def coalitions(s, sample=20001):
    """Για κάθε συνδυασμό κομμάτων (4096, ένα bit ανά κόμμα): πιθανότητα για 151 έδρες και μεσαίο άθροισμα.

    Η πιθανότητα γράφεται ως ακέραιος: 0 σημαίνει <1%, 101 σημαίνει >99%. Το μεσαίο άθροισμα δίνεται μόνο για
    συνδυασμούς χωρίς το πρώτο κόμμα. Για τους υπόλοιπους είναι 300 μείον το άθροισμα όσων λείπουν.
    """
    half = lambda cols: np.stack([s[:, [c for b, c in enumerate(cols) if m >> b & 1]].sum(1) for m in range(64)]).astype(np.int16)
    low, high = half(range(6)), half(range(6, 12))
    prob, mid = np.zeros(4096, np.uint8), np.zeros(4096)
    for j in range(64):
        total = low + high[j]
        p = (total >= 151).mean(1)
        prob[j * 64:j * 64 + 64] = np.where(p < 0.01, 0, np.where(p > 0.99, 101, np.clip(np.round(p * 100), 1, 99)))
        mid[j * 64:j * 64 + 64] = np.median(total[:, :sample], axis=1)
    return prob, np.minimum(mid[::2], 255).astype(np.uint8)


def summary(avg, sd, threshold, n, corr, full=False):
    x, s = simulate(avg, sd, threshold, n, corr)
    pct = lambda c: round(float(np.mean(c)) * 100, 1)
    maj = lambda *i: pct(s[:, list(i)].sum(1) >= 151)
    order = np.argsort(-x, 1)
    hist = np.bincount(np.clip((s[:, ND] - 1) // 5, 0, 40), minlength=41) / n * 100
    part = {}
    for i, k in enumerate(PARTIES):
        part[k] = dict(v=round(float(avg[i]), 1), s=[round(float(q)) for q in np.percentile(s[:, i], [10, 50, 90])],
                       x=[round(float(q), 1) for q in np.percentile(x[:, i], [10, 90])], inn=pct(s[:, i] > 0))
    more = {}
    if full:
        prob, mid = coalitions(s)
        more = dict(cp=base64.b64encode(prob.tobytes()).decode(), cm=base64.b64encode(mid.tobytes()).decode())
    return dict(more, maj=maj(ND), first=pct(order[:, 0] == ND), second=pct(order[:, 1] == ELAS), psecond=pct(order[:, 1] == PASOK),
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
