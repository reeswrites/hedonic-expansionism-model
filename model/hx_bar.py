"""Best sets the bar: judging a domain against its best, over time, and the ways out.

Why. proofs/refinement_lemma.md ("Notes on v2") showed that judging against the domain's best
(l' = l - w(max l - l)) breaks the refinement result in a single moment, because refinement raises
the reference; at the default A = 3 the construction does not bite. This script asks the time-extended
question: as depth grows and the best experiences get better, does a bar that rises with them shrink
what you can still enjoy, and what gets the floor back? (The wine case: "if you like good wine, then
you can't enjoy cheap wine.") Everything new is [assumed] unless cited.

Grounding.
  Range-frequency theory (Parducci 1965, Psych Review 72:407-418, verified via secondary summary):
  a judgment is w R + (1 - w) F, R = position between the context's endpoints, F = percentile rank,
  w about 0.5. Smith, Diener & Wedell 1989 (JPSP 56:317-325, verified abstract and text) applied it to
  happiness: extending the subjective range upward makes most experiences look worse, and overall
  happiness is highest when the best experiences are rare (negative skew). Here the bar is the upper
  range endpoint, and it rises with your best experiences.
  Redden 2008 (JCR 34:624-634, verified abstract): satiation is weaker when each episode is labelled
  at a finer category level (jelly beans by flavour), because finer labels draw attention to the
  differences between episodes. Here: labelled sub-categories satiate as separate groups.
  Irony: Sarkhosh & Menninghaus 2016 (Poetics 57:40-54, verified via the institute's release):
  trash films are seen as cheaply made but, under an ironic viewing stance, give amusement. Rozin et
  al. 2013 (benign masochism, already in docs/assumptions.md): negative-seeming experiences enjoyed
  once read as safe. Weingarten, Williams & Bhattacharjee (2023, J Consumer Psychology, "So bad it's
  good: When and why consumers prefer bad options", verified via university release and listing):
  the worst-rated option is chosen over mediocre ones, so the bonus is tested both growing with the
  gap and flat.

World (one domain by default; D domains in the breadth test). N items, each with
  q    formal quality ~ N(0, 1)                         (how well made: acting, balance, finish)
  f    function in 0..F-1                               (the effect it is for: social, comfort, fun, art)
  e    effect strength ~ N(E_MU, E_SD), corr R_QE with q (how well it does that job)
  c    feature sub-category in 0..S-1, independent of q  (grape, genre: finer features)
  availability: each slot each item is on the menu w.p. min(1, P_AV exp(-KAP q)): good things are rare
  (a positively skewed diet, the unhappy case in Parducci's theory).
Depth. Skill in a domain S = 1 - exp(-uses / N_S). Formal liking widens with skill (discrimination):
  phi = Q0 + q (1 + G_POS S) for q > 0, Q0 + q (1 + G_NEG S) for q <= 0
  (experts like the best more and see the flaws in the rest). Effect: eps = e (1 + G_E S); G_E = 0 by
  default: depth refines the formal axis, not "does it do its job" [assumed; the crux of the function
  switch, varied below].
A moment (hx_model_v1's rule, the refinement lemma's setup): features are values; those below -tau
  (tau = TAU0 (1 + 2 e), e = equanimity, as in hx_v1_variant) capture attention, worst first, up to A
  slots; the remaining slots go to the best positive features; value = CAP tanh(pos/CAP) -
  (1 - e) CAP tanh(neg/CAP). An item use has features phi (x freshness if positive), eps (x freshness)
  and, when judging is on, a deficit feature -d. A deficit large enough intrudes (lemma (b)).
Judging. A bar B per judging category rises toward any experience above it at rate U_UP and drifts down
  toward experiences below it at DRIFT per use (slow, per prior-art/adaptation_by_domain.md
  recommendation 2: reference drift 100-1000x slower than satiation; RHO = 0.3, DRIFT = 0.003).
  d = W [WR (B - x) + (1 - WR)(B - lo)(1 - pct)]+, x = the judged value, lo = the lowest of the last MEM
  judged values, pct = x's percentile among them. WR = 1 (range only; the repo's v2 judging form with
  a moving top) by default; WR = 0.5 adds Parducci's frequency principle.
Modes.
  none      no judging (depth and satiation only)
  rank      one bar per domain on phi                   (RANK)
  rank_lab  rank bars, but satiation by sub-category labels (Redden alone, without split bars)
  feat      a bar per feature sub-category on phi; satiation by sub-category (SPLIT by features)
  func      a bar per function on eps; satiation by function (SPLIT by function)
  switch    rank until SW_T, then SW_COST dead slots (the one-time cost of reframing), then func; the old
            rank habit keeps weight LAM0, decaying by SW_HABIT per use
Satiation. Item freshness h *= 1 - A_ITEM per use, recovers RHO_I per slot (RHO = 0.3, repo rate);
  group freshness (the satiation group: whole domain, or the labelled sub-category) *= 1 - A_GRP per use,
  recovers RHO_G per slot.
Irony (per person IRONY in 0..1). The deficit feature becomes -(1 - IRONY) d and an amusement feature
  IRONY b(d) x irony freshness (the joke wears: *= 1 - A_IR per use, recovers RHO_IR). b grows with the
  gap, b = AM d ("spectacular failure"), or is flat, b = AM D_REF for any d > 0.05 (D_REF = the median
  rank deficit at defaults, so the two match at a median gap).
Company (pairing). A share P_SOC of slots are good moments with company: N_C features worth C_V each,
  plus whatever is served (drawn by availability, not chosen). If the item's function is 0 (social),
  its effect is multiplied by 1 + SYN (it does its job here). Marginal = v(company + item) - v(company):
  detracting if < 0, super-additive if > v(item alone).
Choice. Solo slots: the item on the menu with the highest predicted felt value (the person knows their
  own judgments). Acquired-taste candidates (leave rule vs returns test only): N_ACQ items always
  available with phi = Q0 + L0_ACQ + A_K (1 - exp(-n/sig_K)) (1 + G_POS S), the calibrated curve of
  hx_acquired_taste (K = K_ACQ); policy A chooses in the moment; policy B also gives each N_TRY
  committed tries every GAP slots (finding 13).
Out of scope: tolerance and baseline shift (opponent process; the heroin case). Nothing here lowers
  the felt value of the best things through repeated use beyond ordinary satiation.

Measures. liked = items whose rested solo felt value > THETA (0.3, the repo's LIKED threshold) under the
  current bars and skill; floor = mean rested solo felt value of the below-median-q items; both at
  checkpoints. Pleasure = mean felt value per domain slot (dead slots 0), whole run and last third.
  Floor recovered = (floor_escape - floor_rank) / (floor_naive - floor_rank) at the end, floor_naive = the
  rank floor at slot 50, before depth.
"""
import math
import os
import sys
import time
from collections import deque

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hx_acquired_taste as AT  # noqa: E402  (calibrated acquired-taste curve; RHO)
import hx_stats as ST  # noqa: E402

P = dict(
    T=900.0, N=40.0, F=4.0, S=4.0,          # slots, items, functions, feature sub-categories [assumed]
    Q0=0.4, Q_SD=0.5, G_POS=2.0, G_NEG=2.0, G_E=0.0, N_S=200.0,   # formal liking and depth [assumed]
    E_MU=0.6, E_SD=0.4, R_QE=0.2,           # effect strength [assumed]
    P_AV=0.15, KAP=0.8,                     # availability: good things rare [assumed]
    A=3.0, CAP=3.0, TAU0=0.8,               # moment rule (hx_model_v1 / hx_v1_variant)
    A_ITEM=0.3, RHO_I=AT.RHO, A_GRP=0.1, RHO_G=0.1,     # satiation (RHO repo rate; others assumed)
    W=0.25, U_UP=0.5, DRIFT=0.003, WR=1.0, MEM=60.0,     # judging [assumed; w ~ 0.5 as in Parducci]
    P_SOC=0.3, N_C=2.0, C_V=0.8, SYN=0.5,   # company [assumed]
    AM=0.6, A_IR=0.15, RHO_IR=0.05,         # irony [assumed]
    SW_T=300.0, SW_COST=20.0, LAM0=0.5, SW_HABIT=0.02,  # function switch [assumed]
    L0_ACQ=-0.8, K_ACQ=4.0, N_TRY=12.0, GAP=5.0,        # acquired-taste candidates (finding 13 form)
    BAR_CAP=0.0,    # revision (a): 1 = the bar lowers liking but cannot make a non-aversive feature intrude
    TAU_C=0.0,      # revision (b): company raises the capture threshold, tau x (1 + TAU_C) in company moments
)
THETA = 0.3
CHECKS = [50, 150, 300, 600, 900]
ROBUST = ["G_POS", "G_NEG", "N_S", "W", "U_UP", "DRIFT", "P_AV", "KAP", "TAU0", "A_GRP", "E_MU",
          "C_V", "AM", "SW_COST", "A_ITEM"]


def world(seed, D=1, n_acq=0):
    r = np.random.default_rng(9100 + seed)
    N = int(P["N"])
    q = r.normal(size=N)
    z = r.normal(size=N)
    e = P["E_MU"] + P["E_SD"] * (P["R_QE"] * q + math.sqrt(1 - P["R_QE"] ** 2) * z)
    w = dict(q=list(q), e=list(e), f=list(r.integers(0, int(P["F"]), N)),
             c=list(r.integers(0, int(P["S"]), N)), d=list(np.arange(N) % D),
             acq=[False] * N, srv=r.random(10 ** 4), rr=r.random((10 ** 4, N + n_acq)))
    for _ in range(n_acq):                  # acquired-taste candidates (domain 0)
        w["q"].append(0.0); w["e"].append(P["E_MU"] + P["E_SD"] * r.normal())
        w["f"].append(int(r.integers(0, int(P["F"])))); w["c"].append(int(r.integers(0, int(P["S"]))))
        w["d"].append(0); w["acq"].append(True)
    return w


def moment(feats, e, tmul=1.0):
    tau = P["TAU0"] * (1 + 2 * e) * tmul
    A = int(P["A"])
    neg = sorted(x for x in feats if x < -tau)[:A]
    pos = sorted((x for x in feats if x > 0), reverse=True)[:A - len(neg)]
    C = P["CAP"]
    return C * math.tanh(sum(pos) / C) - (1 - e) * C * math.tanh(-sum(neg) / C)


class Bar:
    __slots__ = ("B", "mem")

    def __init__(self):
        self.B, self.mem = None, deque(maxlen=int(P["MEM"]))

    def deficit(self, x):
        if self.B is None:
            return 0.0
        dr = self.B - x
        if P["WR"] < 1 and self.mem:
            lo = min(self.mem)
            pct = sum(m < x for m in self.mem) / len(self.mem)
            dr = P["WR"] * dr + (1 - P["WR"]) * max(self.B - lo, 0) * (1 - pct)
        return max(P["W"] * dr, 0.0)

    def update(self, x):
        if self.B is None:
            self.B = x
        elif x > self.B:
            self.B += P["U_UP"] * (x - self.B)
        else:
            self.B -= P["DRIFT"] * (self.B - x)
        self.mem.append(x)


def run(seed, mode="rank", e=0.0, irony=0.0, bonus="grow", d_ref=0.5, D=1, n_acq=0, policy="A",
        p_soc=None, sw_t=None, trace=False):
    w = world(seed, D, n_acq)
    N = len(w["q"])
    T = int(P["T"])
    q, ef, fn, cc, dm, acq = w["q"], w["e"], w["f"], w["c"], w["d"], w["acq"]
    pav = [0.0 if acq[i] else min(1.0, P["P_AV"] * math.exp(-P["KAP"] * q[i])) for i in range(N)]
    tot = sum(pav)
    cum = np.cumsum([x / tot for x in pav])
    A_K, sig_K = AT.params(P["K_ACQ"])[:2]
    p_soc = P["P_SOC"] if p_soc is None else p_soc
    sw_t = P["SW_T"] if sw_t is None else sw_t
    uses_d = [0] * D
    n_use = [0] * N
    h = [1.0] * N
    grp = {}
    bars = {}
    hir = 1.0
    lam = P["LAM0"]
    cur = "rank" if mode == "switch" else mode
    dead = 0
    tries_due = {i: 0 for i in range(N) if acq[i]} if policy == "B" else {}
    vals, checks, deficits, pair = [], {}, [], []
    soc_rng = np.random.default_rng(777 + seed)

    def skill(i):
        return 1 - math.exp(-uses_d[dm[i]] / P["N_S"])

    def phi(i):
        S = skill(i)
        if acq[i]:
            return P["Q0"] + P["L0_ACQ"] + A_K * (1 - math.exp(-n_use[i] / sig_K)) * (1 + P["G_POS"] * S)
        g = P["G_POS"] if q[i] > 0 else P["G_NEG"]
        return P["Q0"] + P["Q_SD"] * q[i] * (1 + g * S)

    def eps(i):
        return ef[i] * (1 + P["G_E"] * skill(i))

    def gkey(i, m):
        if m in ("none", "rank"):
            return ("d", dm[i])
        if m in ("rank_lab", "feat"):
            return ("c", dm[i], cc[i])
        return ("f", dm[i], fn[i])

    def bkeys(i, m):
        """(key, judged value) pairs and weights for the bars that judge item i in mode m."""
        if m in ("rank", "rank_lab"):
            return [(("r", dm[i]), phi(i), 1.0)]
        if m == "feat":
            return [(("c", dm[i], cc[i]), phi(i), 1.0)]
        if m == "func":
            out = [(("f", dm[i], fn[i]), eps(i), 1.0 - (lam if mode == "switch" else 0.0))]
            if mode == "switch" and lam > 1e-3:
                out.append((("r", dm[i]), phi(i), lam))
            return out
        return []

    def deficit(i, m):
        """(deficit on the formal feature, deficit on the effect feature)."""
        dp = dx = 0.0
        for k, x, wt in bkeys(i, m):
            b = bars.get(k)
            if b is not None:
                if k[0] == "f":
                    dx += wt * b.deficit(x)
                else:
                    dp += wt * b.deficit(x)
        return dp, dx

    def feats(i, m, social, rested):
        hf = 1.0 if rested else h[i] * grp.get(gkey(i, m), 1.0)
        p = phi(i)
        x = eps(i) * ((1 + P["SYN"]) if (social and fn[i] == 0) else 1.0)
        p = p * hf if p > 0 else p
        x = x * hf if x > 0 else x
        dp, dx = deficit(i, m)
        d = dp + dx
        fs = [p - (1 - irony) * dp, x - (1 - irony) * dx]     # v2's judging: l' = l - w (B - l)
        if P["BAR_CAP"]:      # revision (a): a feature that was not aversive (>= -tau) is not pushed past -tau
            lim = -P["TAU0"] * (1 + 2 * e) * (1 - 1e-6)
            fs = [max(j, lim) if o >= lim else j for j, o in zip(fs, (p, x))]
        if irony > 0 and d > 0:
            b = P["AM"] * d if bonus == "grow" else (P["AM"] * d_ref if d > 0.05 else 0.0)
            fs.append(irony * b * (1.0 if rested else hir))
        return fs, d

    def snapshot(m):
        sv = [moment(feats(i, m, False, True)[0], e) for i in range(N)]
        base = [i for i in range(N) if not acq[i]]
        med = np.median([q[i] for i in base])
        low = [sv[i] for i in base if q[i] <= med]
        return dict(liked=sum(sv[i] > THETA for i in base), floor=float(np.mean(low)),
                    top=float(np.mean(sorted(sv[i] for i in base)[-len(base) // 4:])),
                    acq_liked=sum(sv[i] > THETA for i in range(N) if acq[i]))

    t = 0
    while t < T:
        if mode == "switch" and cur == "rank" and t >= sw_t:
            cur, dead = "func", int(P["SW_COST"])
        if dead > 0:
            dead -= 1
            vals.append(0.0)
            i_used = None
        else:
            social = soc_rng.random() < p_soc
            if social:
                i_used = int(np.searchsorted(cum, w["srv"][t % len(w["srv"])]))
                i_used = min(i_used, N - 1)
                fs, d = feats(i_used, cur, True, False)
                comp = [P["C_V"]] * int(P["N_C"])
                tm = 1 + P["TAU_C"]
                v = moment(comp + fs, e, tm)
                if t >= T // 2:
                    alone = moment(feats(i_used, cur, False, False)[0], e)   # same item, no company
                    pair.append((v - moment(comp, e, tm), alone, q[i_used] <= 0))
            else:
                due = [i for i, n in tries_due.items() if n < P["N_TRY"] and t >= n * P["GAP"] + i % 5]
                if due:
                    i_used = due[0]
                    tries_due[i_used] += 1
                else:
                    rr = w["rr"][t % len(w["rr"])]
                    menu = [i for i in range(N) if acq[i] or rr[i] < pav[i]]
                    if not menu:
                        menu = [min(int(np.searchsorted(cum, rr[0])), N - 1)]
                    best, i_used = -1e9, menu[0]
                    for i in menu:
                        vi = moment(feats(i, cur, False, False)[0], e)
                        if vi > best:
                            best, i_used = vi, i
                fs, d = feats(i_used, cur, False, False)
                v = moment(fs, e)
            vals.append(v)
            if cur == "rank" and not acq[i_used]:
                deficits.append(d)
            # updates after the use
            for k, x, _ in bkeys(i_used, cur):
                bars.setdefault(k, Bar()).update(x)
            if mode == "switch" and cur == "func":
                lam *= 1 - P["SW_HABIT"]
            h[i_used] *= 1 - P["A_ITEM"]
            g = gkey(i_used, cur)
            grp[g] = grp.get(g, 1.0) * (1 - P["A_GRP"])
            if irony > 0 and d > 0:
                hir *= 1 - P["A_IR"]
            uses_d[dm[i_used]] += 1
            n_use[i_used] += 1
        for i in range(N):
            if i != i_used:
                h[i] += P["RHO_I"] * (1 - h[i])
        for g in grp:
            grp[g] += P["RHO_G"] * (1 - grp[g])
        hir += P["RHO_IR"] * (1 - hir)
        t += 1
        if t in CHECKS:
            checks[t] = snapshot(cur)
    v = np.array(vals)
    pr = np.array([p[0] for p in pair]) if pair else np.zeros(1)
    al = np.array([p[1] for p in pair]) if pair else np.zeros(1)
    lowp = np.array([p[2] for p in pair]) if pair else np.zeros(1, bool)
    return dict(pleasure=v.mean(), late=v[-T // 3:].mean(), checks=checks,
                liked=checks[T]["liked"], floor=checks[T]["floor"], floor0=checks[50]["floor"],
                liked0=checks[50]["liked"], top=checks[T]["top"], acq_liked=checks[T]["acq_liked"],
                med_def=float(np.median(deficits)) if deficits else 0.0,
                pair_marg=pr.mean(), pair_detract=(pr < -0.01).mean(), pair_super=(pr > al + 0.01).mean(),
                pair_marg_low=pr[lowp].mean() if lowp.any() else 0.0,
                pair_detract_low=(pr[lowp] < -0.01).mean() if lowp.any() else 0.0)


def avg(seeds, **kw):
    rs = [run(s, **kw) for s in seeds]
    return {k: float(np.mean([r[k] for r in rs])) for k in rs[0] if k != "checks"}, rs


def curve(rs, key):
    return [float(np.mean([r["checks"][c][key] for r in rs])) for c in CHECKS]


MODES = [("none", "no judging"), ("rank", "RANK: one bar per domain"),
         ("rank_lab", "RANK + finer labels (Redden only)"), ("feat", "SPLIT by features"),
         ("func", "SPLIT by function"), ("switch", "RANK -> function switch at T/3")]


def core(seeds, d_ref):
    """Main comparisons in one world. Returns dict of scalars used by the robustness sweep."""
    out = {}
    res = {}
    for g in (0.0, P["G_POS"]):
        old = P["G_POS"], P["G_NEG"]
        P["G_POS"] = P["G_NEG"] = g
        for m in ("rank", "feat", "func", "none"):
            res[(m, g)] = avg(seeds, mode=m)[0]
        P["G_POS"], P["G_NEG"] = old
    g = P["G_POS"]
    for m in ("rank", "feat", "func", "none"):
        out["depth_liked_" + m] = res[(m, g)]["liked"] - res[(m, 0.0)]["liked"]
    base = res[("rank", g)]
    f_lost = base["floor0"] - base["floor"]
    esc = dict(switch=dict(mode="switch"), equanimity=dict(mode="rank", e=0.5),
               irony_grow=dict(mode="rank", irony=0.5, bonus="grow", d_ref=d_ref),
               irony_flat=dict(mode="rank", irony=0.5, bonus="flat", d_ref=d_ref))
    for k, kw in esc.items():
        r = avg(seeds, **kw)[0]
        out["rec_" + k] = (r["floor"] - base["floor"]) / f_lost if abs(f_lost) > 1e-9 else 0.0
        out["dpl_" + k] = r["pleasure"] - base["pleasure"]
    old = P["G_NEG"]
    for m in ("rank", "feat", "func"):
        P["G_NEG"] = 0.0
        hi = avg(seeds, mode=m)[0]["liked"]
        P["G_NEG"] = old
        out["top_only_depth_liked_" + m] = hi - res[(m, 0.0)]["liked"]
    lab = avg(seeds, mode="rank_lab")[0]
    out["redden_pl"] = lab["pleasure"] - base["pleasure"]
    out["func_vs_ranklab_pl"] = res[("func", g)]["pleasure"] - lab["pleasure"]
    for m in ("none", "rank", "func"):
        a = avg(seeds, mode=m, n_acq=4, policy="A")[0]
        b = avg(seeds, mode=m, n_acq=4, policy="B")[0]
        out["returns_edge_liked_" + m] = b["acq_liked"] - a["acq_liked"]
        out["returns_edge_pl_" + m] = b["pleasure"] - a["pleasure"]
    for m in ("rank", "func"):
        out["broad_minus_deep_" + m] = avg(seeds, mode=m, D=4)[0]["pleasure"] - res[(m, g)]["pleasure"]
    out["pair_detract_rank"] = base["pair_detract_low"]
    out["pair_marg_rank"] = base["pair_marg_low"]
    out["floor_lost"] = f_lost
    out["func_vs_rank_pl"] = res[("func", g)]["pleasure"] - base["pleasure"]
    out["feat_vs_rank_pl"] = res[("feat", g)]["pleasure"] - base["pleasure"]
    return out


def fmt(x):
    return "%+.3f" % x


def main():
    t0 = time.time()
    SEEDS = range(int(os.environ.get("HX_SEEDS", 16)))
    NW = int(os.environ.get("HX_WORLDS", 20))
    print("Best sets the bar: judging a domain against its best, over time, and the ways out.")
    print("Invented parameters: " + ", ".join("%s=%g" % kv for kv in P.items()) + " THETA=%g" % THETA)
    print("Seeds per cell: %d. A_K, sig_K for K_ACQ from hx_acquired_taste: %.3f, %.3f\n"
          % (len(SEEDS), *AT.params(P["K_ACQ"])[:2]))

    r_rank, rs_rank = avg(SEEDS, mode="rank")
    d_ref = r_rank["med_def"]
    print("Median rank deficit d at defaults (D_REF for the flat irony bonus): %.3f\n" % d_ref)

    print("1-3. MODES (depth G_POS = G_NEG = %g). liked = items (of %d) with rested solo felt value > %.1f;"
          % (P["G_POS"], int(P["N"]), THETA))
    print("     floor = mean rested solo value of the below-median-quality half; checkpoints at slots %s." % CHECKS)
    print("     %-36s %-34s %-40s %8s %8s %7s" % ("mode", "liked over time", "floor over time", "pleasure",
                                                     "late", "top"))
    allr = {}
    for m, name in MODES:
        r, rs = (r_rank, rs_rank) if m == "rank" else avg(SEEDS, mode=m)
        allr[m] = (r, rs)
        print("     %-36s %-34s %-40s %8.3f %8.3f %7.3f" % (
            name, " ".join("%5.1f" % x for x in curve(rs, "liked")),
            " ".join("%+6.2f" % x for x in curve(rs, "floor")), r["pleasure"], r["late"], r["top"]))
    print("\n   Depth's effect on the liked set at the end (G = %g minus G = 0, same mode), and decomposition:" % P["G_POS"])
    for label, gp, gn, ge in [("depth widens both sides (default)", P["G_POS"], P["G_NEG"], 0.0),
                              ("depth only raises the top (G_NEG = 0)", P["G_POS"], 0.0, 0.0),
                              ("depth only shows flaws (G_POS = 0)", 0.0, P["G_NEG"], 0.0),
                              ("depth also refines function (G_E = G)", P["G_POS"], P["G_NEG"], P["G_POS"])]:
        cells = []
        for m in ("none", "rank", "rank_lab", "feat", "func"):
            old = P["G_POS"], P["G_NEG"], P["G_E"]
            P["G_POS"], P["G_NEG"], P["G_E"] = gp, gn, ge
            hi = avg(SEEDS, mode=m)[0]
            P["G_POS"], P["G_NEG"], P["G_E"] = 0.0, 0.0, 0.0
            lo = avg(SEEDS, mode=m)[0]
            P["G_POS"], P["G_NEG"], P["G_E"] = old
            cells.append("%s %+5.1f liked / %+.3f pl" % (m, hi["liked"] - lo["liked"], hi["pleasure"] - lo["pleasure"]))
        print("     %-40s %s" % (label, " | ".join(cells)))

    print("\n   Frequency principle on (WR = 0.5): liked at end / pleasure")
    old = P["WR"]; P["WR"] = 0.5
    print("     " + " | ".join("%s %.1f / %.3f" % (m, *[avg(SEEDS, mode=m)[0][k] for k in ("liked", "pleasure")])
                             for m in ("rank", "feat", "func")))
    P["WR"] = old

    print("\n3. RANK -> FUNCTION SWITCH. Cost = SW_COST dead slots + old rank habit (LAM0 %.1f, decays %.2f/use)."
          % (P["LAM0"], P["SW_HABIT"]))
    rr = allr["rank"][0]
    for c in (0, 20, 60, 150):
        for lam0 in (0.0, 0.5):
            oc, ol = P["SW_COST"], P["LAM0"]
            P["SW_COST"], P["LAM0"] = c, lam0
            r = avg(SEEDS, mode="switch")[0]
            P["SW_COST"], P["LAM0"] = oc, ol
            print("     cost %3d slots, habit %.1f: liked %5.1f (rank %5.1f)  floor %+.2f (rank %+.2f)  "
                  "pleasure %+.3f vs rank  late %+.3f vs rank" % (c, lam0, r["liked"], rr["liked"], r["floor"],
                                                                   rr["floor"], r["pleasure"] - rr["pleasure"],
                                                                   r["late"] - rr["late"]))
    for swt in (100, 300, 600):
        r = avg(SEEDS, mode="switch", sw_t=swt)[0]
        print("     switch at slot %3d (cost %d): pleasure %+.3f vs rank, liked %.1f" % (
            swt, P["SW_COST"], r["pleasure"] - rr["pleasure"], r["liked"]))

    print("\n4. PAIRING. Company moments (share %.1f, %d features of %.1f). Below-median-quality items served:"
          % (P["P_SOC"], int(P["N_C"]), P["C_V"]))
    print("     marginal = v(company + item) - v(company); detract = share with marginal < 0;")
    print("     super-additive = share (all served items) with marginal > v(item alone).")
    for m in ("none", "rank", "func"):
        for e in (0.0, 0.5, 0.8):
            r = avg(SEEDS, mode=m, e=e)[0]
            print("     %-5s e=%.1f: low-item marginal %+.3f, detract %5.1f%%  | all items: marginal %+.3f, "
                  "detract %5.1f%%, super-additive %5.1f%%" % (m, e, r["pair_marg_low"], 100 * r["pair_detract_low"],
                                                             r["pair_marg"], 100 * r["pair_detract"],
                                                             100 * r["pair_super"]))
    print("     Lemma (c) check: an item detracts only if one of its features intrudes (value < -tau(e));")
    print("     tau = %.2f at e=0, %.2f at e=0.5, %.2f at e=0.8." % tuple(P["TAU0"] * (1 + 2 * e) for e in (0, .5, .8)))

    print("\n5. ESCAPES under RANK, at default strengths. floor recovered = share of the floor lost to depth"
          " (slot 50 -> end) that comes back.")
    f0, fe = rr["floor0"], rr["floor"]
    print("     rank: floor %.3f at slot 50 -> %.3f at end (lost %.3f); liked %.1f -> %.1f; pleasure %.3f"
          % (f0, fe, f0 - fe, rr["liked0"], rr["liked"], rr["pleasure"]))
    escapes = [("function switch at T/3 (cost 20 slots, habit 0.5)", dict(mode="switch")),
               ("split by function from the start", dict(mode="func")),
               ("equanimity e = 0.5", dict(mode="rank", e=0.5)),
               ("equanimity e = 0.8", dict(mode="rank", e=0.8)),
               ("irony 0.5, bonus grows with the gap", dict(mode="rank", irony=0.5, bonus="grow", d_ref=d_ref)),
               ("irony 0.5, flat bonus", dict(mode="rank", irony=0.5, bonus="flat", d_ref=d_ref)),
               ("irony 1.0, bonus grows", dict(mode="rank", irony=1.0, bonus="grow", d_ref=d_ref)),
               ("irony 1.0, flat bonus", dict(mode="rank", irony=1.0, bonus="flat", d_ref=d_ref)),
               ("pairing: company share 0.6 (was 0.3)", dict(mode="rank", p_soc=0.6)),
               ("switch + equanimity 0.5", dict(mode="switch", e=0.5)),
               ("rank + equanimity 0.5 + irony 0.5 grows", dict(mode="rank", e=0.5, irony=0.5, bonus="grow",
                                                                d_ref=d_ref))]
    for name, kw in escapes:
        r = avg(SEEDS, **kw)[0]
        print("     %-46s floor %+.3f (recovered %4.0f%%)  liked %5.1f  pleasure %+.3f vs rank  late %+.3f"
              % (name, r["floor"], 100 * (r["floor"] - fe) / (f0 - fe), r["liked"], r["pleasure"] - rr["pleasure"],
                 r["late"] - rr["late"]))
    print("     (pairing changes no solo floor by construction; its effect is in section 4 and in pleasure.)")
    lab = allr["rank_lab"][0]
    print("     Redden's labels alone (rank_lab - rank): pleasure %+.3f. Function split's bars net of labels "
          "(func - rank_lab): pleasure %+.3f; switch - rank_lab: %+.3f (late %+.3f)." % (
              lab["pleasure"] - rr["pleasure"], allr["func"][0]["pleasure"] - lab["pleasure"],
              allr["switch"][0]["pleasure"] - lab["pleasure"], allr["switch"][0]["late"] - lab["late"]))
    print("     Irony strength sweep (per-person parameter), RANK: floor / pleasure vs rank")
    for bn in ("grow", "flat"):
        cells = []
        for io in (0.25, 0.5, 0.75, 1.0):
            r = avg(SEEDS, mode="rank", irony=io, bonus=bn, d_ref=d_ref)[0]
            cells.append("%.2f: %+.2f / %+.3f" % (io, r["floor"], r["pleasure"] - rr["pleasure"]))
        print("       %-5s %s" % (bn, " | ".join(cells)))
    print("     Irony with no bar (mode none) has nothing to work on: the deficit is 0.")

    print("\n6. DEPTH vs BREADTH (findings 14, 19). Same %d items in 1 domain (deep) or 4 domains (broad);"
          " skill per domain;\n     each domain is its own satiation group in every mode." % int(P["N"]))
    for m in ("none", "rank", "feat", "func", "none:top", "rank:top", "func:top"):
        top = m.endswith(":top")
        m = m.split(":")[0]
        old = P["G_NEG"]
        if top:
            P["G_NEG"] = 0.0
        a = avg(SEEDS, mode=m, D=1)[0]
        b = avg(SEEDS, mode=m, D=4)[0]
        P["G_NEG"] = old
        if top:
            m += " (depth only raises the top)"
        print("     %-5s deep: pleasure %.3f liked %5.1f | broad: pleasure %.3f liked %5.1f | broad - deep: "
              "%+.3f pleasure, %+5.1f liked" % (m, a["pleasure"], a["liked"], b["pleasure"], b["liked"],
                                                b["pleasure"] - a["pleasure"], b["liked"] - a["liked"]))

    print("\n7. LEAVE RULE vs RETURNS (finding 13). %d acquired-taste candidates (K = %g, l0 = %g) always on the"
          " menu." % (4, P["K_ACQ"], P["L0_ACQ"]))
    print("     A = choose in the moment; B = also %d committed tries every %d slots. Candidates liked at end"
          " (of 4) / pleasure." % (P["N_TRY"], P["GAP"]))
    for m in ("none", "rank", "feat", "func"):
        a = avg(SEEDS, mode=m, n_acq=4, policy="A")[0]
        b = avg(SEEDS, mode=m, n_acq=4, policy="B")[0]
        print("     %-5s A: %.2f / %.3f   B: %.2f / %.3f   B - A: %+.2f liked, %+.3f pleasure"
              % (m, a["acq_liked"], a["pleasure"], b["acq_liked"], b["pleasure"], b["acq_liked"] - a["acq_liked"],
                 b["pleasure"] - a["pleasure"]))

    print("\n8. ROBUSTNESS: %d worlds, parameters %s redrawn log-uniformly within 3x; %d seeds per world."
          % (NW, ", ".join(ROBUST), max(4, len(SEEDS) // 3)))
    rng = np.random.default_rng(42)
    rows = []
    for k in range(NW):
        with ST.perturbed(P, rng, ROBUST):
            sd = range(100 + 10 * k, 100 + 10 * k + max(4, len(SEEDS) // 3))
            dr = avg(sd, mode="rank")[0]["med_def"]
            rows.append(core(sd, dr))
    keys = rows[0].keys()
    for k in keys:
        v = np.array([r[k] for r in rows])
        print("     %-22s median %+.3f  middle half [%+.3f, %+.3f]  >0 in %3.0f%%  <0 in %3.0f%%"
              % (k, np.median(v), np.percentile(v, 25), np.percentile(v, 75), 100 * (v > 1e-9).mean(),
                 100 * (v < -1e-9).mean()))
    best = {}
    for r in rows:
        ks = ["switch", "equanimity", "irony_grow", "irony_flat"]
        b = max(ks, key=lambda x: r["rec_" + x])
        best[b] = best.get(b, 0) + 1
        b = max(ks, key=lambda x: r["dpl_" + x])
        best["pl:" + b] = best.get("pl:" + b, 0) + 1
    print("     best floor recovery by world: " + ", ".join("%s %d" % (k, v) for k, v in best.items()
                                                            if not k.startswith("pl:")))
    print("     best pleasure gain by world:  " + ", ".join("%s %d" % (k[3:], v) for k, v in best.items()
                                                            if k.startswith("pl:")))
    print("\n(%.0f s)" % (time.time() - t0))


def revision():
    """Revision (reeswrites, PR #6): "i don't think wine would be so bad that it steals your attention from
    the night". (a) BAR_CAP: the bar dulls liking but cannot by itself make a feature intrude (under the v1
    rule a non-intruding negative is not attended, so capping at -tau and dulling positive liking toward 0
    give the same moment value). (b) TAU_C: company absorbs attention, raising tau in company moments."""
    t0 = time.time()
    SEEDS = range(int(os.environ.get("HX_SEEDS", 12)))
    NW = int(os.environ.get("HX_WORLDS", 10))
    print("Revision: can a bar make cheap wine steal attention from a good night? (%d seeds)" % len(SEEDS))
    print("(a) BAR_CAP = 1: the bar lowers liking but a feature that was not aversive stays >= -tau (no intrusion).")
    print("(b) TAU_C = 1: in company moments tau doubles (attention absorbed by the evening).")
    print("Flaws from depth (G_NEG) are unchanged: an item can still be aversive on its own.\n")
    conds = [("shift (original)", 0.0, 0.0), ("(a) capped bar", 1.0, 0.0), ("(b) company raises tau", 0.0, 1.0),
             ("(a) + (b)", 1.0, 1.0)]
    old = P["BAR_CAP"], P["TAU_C"], P["G_NEG"]
    for gneg, glabel in ((old[2], "depth widens both sides (flaws on)"), (0.0, "depth only raises the top (no flaws)")):
        print("== %s" % glabel)
        for name, cap, tc in conds:
            P["BAR_CAP"], P["TAU_C"], P["G_NEG"] = cap, tc, gneg
            cells = []
            for m in ("none", "rank", "func"):
                r = avg(SEEDS, mode=m)[0]
                cells.append("%s: low marg %+.2f detract %3.0f%% floor %+.2f" % (
                    m, r["pair_marg_low"], 100 * r["pair_detract_low"], r["floor"]))
            rk = avg(SEEDS, mode="rank")[0]
            soc = avg(SEEDS, mode="rank", p_soc=0.6)[0]
            P["G_POS"], gp = 0.0, P["G_POS"]
            P["G_NEG"], gn = 0.0, P["G_NEG"]
            dl = {m: avg(SEEDS, mode=m)[0]["liked"] for m in ("none", "rank", "feat", "func")}
            P["G_POS"], P["G_NEG"] = gp, gn
            dh = {m: avg(SEEDS, mode=m)[0]["liked"] for m in ("none", "rank", "feat", "func")}
            print("  %-24s %s" % (name, " | ".join(cells)))
            print("  %-24s company share 0.6 vs 0.3 under rank: pleasure %+.3f; depth effect on liked (G vs 0): %s"
                  % ("", soc["pleasure"] - rk["pleasure"],
                     ", ".join("%s %+.1f" % (m, dh[m] - dl[m]) for m in dh)))
        print()
    P["BAR_CAP"], P["TAU_C"], P["G_NEG"] = old
    print("Robustness (%d worlds, same 15 parameters redrawn within 3x, 4 seeds), (a) + (b), flaws on:" % NW)
    rng = np.random.default_rng(43)
    rows = []
    for k in range(NW):
        with ST.perturbed(P, rng, ROBUST):
            P["BAR_CAP"], P["TAU_C"] = 1.0, 1.0
            sd = range(300 + 10 * k, 304 + 10 * k)
            r = avg(sd, mode="rank")[0]
            row = dict(detract_low=r["pair_detract_low"], marg_low=r["pair_marg_low"])
            gp, gn = P["G_POS"], P["G_NEG"]
            for m in ("none", "rank", "func"):
                hi = avg(sd, mode=m)[0]["liked"]
                P["G_NEG"] = 0.0
                top = avg(sd, mode=m)[0]["liked"]
                P["G_POS"] = 0.0
                lo = avg(sd, mode=m)[0]["liked"]
                P["G_POS"], P["G_NEG"] = gp, gn
                row["depth_liked_" + m] = hi - lo
                row["top_only_liked_" + m] = top - lo
            P["BAR_CAP"], P["TAU_C"] = 0.0, 0.0
            rows.append(row)
    for k in rows[0]:
        v = np.array([r[k] for r in rows])
        print("  %-22s median %+.3f  >0 in %3.0f%%  <0 in %3.0f%%" % (k, np.median(v), 100 * (v > 1e-9).mean(),
                                                                     100 * (v < -1e-9).mean()))
    print("\n(%.0f s)" % (time.time() - t0))


if __name__ == "__main__" and sys.argv[1:] == ["revision"]:
    revision()
elif __name__ == "__main__":
    main()
