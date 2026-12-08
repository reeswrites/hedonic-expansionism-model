"""Co-foragers: what other people's feed use does to someone who does not use the feed.

Question. AI feeds change the environment even for people who never choose them, because
they change other people's environments. Ecology suggests two opposite effects on a person
who stays out of the feed:
  crowding relief  (ideal free distribution, Fretwell and Lucas 1969, Acta Biotheoretica 19):
                   on RIVAL patches, where each person's take falls with the number of
                   others there, others leaving for the feed leaves more per person for
                   whoever stays.
  co-forager loss  (Allee effect, Courchamp, Berec and Gascoigne 2008; social foraging,
                   Giraldeau and Caraco 2000): on SHARED patches, where the other people are
                   part of the yield (a choir, a pickup game, a reading group, a scene), the
                   patch degrades when partners leave, and below a threshold it collapses.
Which dominates, and when? And does tending shared patches (committing to show up, so the
patch stays worth coming to for others) offset the loss?

The focal forager is hx_foraging.py's, reused: sources that deplete with use and regrow with
rest (freshness h, slow novelty m), a learning capital S per source with the calibrated
acquired-taste curve of hx_acquired_taste.py, FAM familiar sources and CAND complex
candidates, a switch cost, and its policies A (MVT leave rule) and B (return N_TRY times every
GAP slots, then judge). The focal person never uses the feed. New here:

Patch types. Each source is RIVAL or SHARED; a mix w sets the share of shared sources
(round(w*4) of the familiar and of the candidates). A use is worth
    v = min(l0, 0) + q * (max(l0, 0) + A_K (1 - exp(-S/sig_K)) h m)     (minus SW on a switch)
q scales the patch's good part; a candidate's initial dislike (l0 < 0) is the person's own
and is not scaled.
  rival   q_r = (1 + CROWD) / (1 + CROWD (1 - p))          (intake shared among those present; mean field)
          others spend a share p of their free time on the feed, so the competitors present
          fall to CROWD (1 - p); q_r = 1 at p = 0.
  shared  q_s(n) = (1 + (THR/N0)^HILL) / (1 + (THR/n)^HILL)  (Allee-like; q_s(N0) = 1, q_s(0) = 0)
          n = N_PART a_j + FW reg_j: partners present (N_PART partners, share a_j attending)
          plus the focal person weighted by their regularity reg_j (1 = shows up every
          TEND_GAP slots). N0 = N_PART BASE_ATT is the partners' turnout at p = 0, which is a
          stable equilibrium for the partners alone.
          Partners attend for their own reasons: each slot
              a_j += ADJ (min(1, (1 - p) BASE_ATT q_s(n_j)) - a_j)
          i.e. feed time takes a share p of them, and the rest come back in proportion to how
          good the patch is. Below a threshold turnout this feedback runs down to zero (collapse).
          Co-participants also teach: a use adds (1 - TEACH) + TEACH min(n/N0, 2) to the
          learning capital instead of 1 (taste transmission, hx_social.py part 3).
Others' feed use p is fixed for the whole horizon, starting at t = 0 from p = 0 turnout.

Policies (focal).  A, B as in hx_foraging.  T "tend": B, plus a commitment to TEND_N shared
patches (familiar first): each is visited at least every TEND_GAP slots for the whole horizon,
whatever it yields; it is never dropped.  H "host": T, and the focal person counts ANCHOR
times in turnout on tended patches (an organiser or host makes a session happen; others can
count on it, so it is "hard to escape").

Measures. Long-run pleasure = mean experienced value over the last third; acquired = candidates
liked at the end and still in the diet (hx_foraging's definition); turnout = mean a_j over
shared patches at the end; turn2 = the same over the TEND_N patches T and H would tend (the
first shared ones), whatever the policy, so policies can be compared on the same patches.

Every new parameter in P is invented ([assumed]); the hx_foraging parameters are reused, and
the acquired-taste fit is held fixed.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hx_acquired_taste as AT  # noqa: E402
import hx_foraging as FO  # noqa: E402
import hx_stats as ST  # noqa: E402

P = dict(FO.P)   # forager, habitat and policy parameters reused from hx_foraging
for k in ("A_FEED", "PI", "SAL", "SENS", "ETA", "WDECAY", "P0", "C0"):
    P.pop(k)     # the focal person has no feed and no continue-probability policy here
P.update(
    CROWD=1.0,       # rival patch: others' competition at p = 0, in units of the focal person [assumed]
    N_PART=8.0,      # shared patch: partners who might come [assumed]
    BASE_ATT=0.6,    # share of partners who come at p = 0 [assumed]
    THR=2.0,         # Allee threshold: turnout at which the patch is half as good as at saturation [assumed]
    HILL=4.0,        # steepness of the threshold [assumed]
    ADJ=0.02,        # how fast partners' turnout follows the patch's quality, per slot [assumed]
    TEACH=0.5,       # share of learning per use that comes from co-participants [assumed]
    TEND_N=2.0,      # tending: number of shared patches committed to [assumed; finding 8's 2-4 close ties]
    TEND_GAP=6.0,    # tending: visit at least every TEND_GAP slots [assumed]
    ANCHOR=3.0,      # hosting: the host counts as ANCHOR participants [assumed]
    REG_W=24.0,      # window over which partners judge the focal person's regularity, slots [assumed]
)
FAM, CAND = 4, 4     # [assumed] 4 + 4 (hx_foraging: 3 + 4) so mixes w = 0, .25, ..., 1 are whole numbers
WS = [0.0, 0.25, 0.5, 0.75, 1.0]
PS = [0.0, 0.2, 0.4, 0.6, 0.8]
POLS = [("A", "A leave rule"), ("B", "B return rule"), ("T", "T B + tend 2"), ("H", "H B + host 2")]
SEEDS = 20


def habitat(seed):
    """As hx_foraging.habitat, with FAM + CAND = 4 + 4."""
    r = np.random.default_rng(1000 + seed)
    K = np.r_[P["FAM_K"] * np.exp(r.uniform(-0.5, 0.5, FAM)),
              P["CAND_K"] * np.exp(r.uniform(-0.7, 0.7, CAND))]
    l0 = np.r_[P["FAM_L0"] * r.uniform(0.5, 1.5, FAM),
               -P["CAND_L0"] * r.uniform(0.25, 1.75, CAND)]
    S0 = np.r_[np.full(FAM, 30.0), np.zeros(CAND)]
    return K, l0, S0


def n0():
    return P["N_PART"] * P["BASE_ATT"]


def q_shared(n):
    N0 = n0()
    n = np.maximum(n, 1e-9)
    return (1 + (P["THR"] / N0) ** P["HILL"]) / (1 + (P["THR"] / n) ** P["HILL"])


def q_rival(p):
    return (1 + P["CROWD"]) / (1 + P["CROWD"] * (1 - p))


def turnout_eq(p, focal=1.0, a=None, iters=4000):
    """Mean-field partner turnout a* on one shared patch with a steady focal weight."""
    a = P["BASE_ATT"] if a is None else a
    for _ in range(iters):
        n = P["N_PART"] * a + focal
        a += P["ADJ"] * (min(1.0, (1 - p) * P["BASE_ATT"] * q_shared(n)) - a)
    return a


_CACHE = {}


# LIKED metric (as hx_choice_mix): a candidate counts if it had at least LIKED_N uses and the mean
# experienced value of its last LIKED_N uses is above 0 and more than LIKED_MARGIN above its l0
# [assumed measurement choice]. Reported by --liked; the main run reports the old metric.
LIKED_N, LIKED_MARGIN = 10, 0.5


def run(policy, p=0.0, w=0.5, seed=0, full=False):
    key = (policy, p, w, seed, tuple(sorted(P.items())))
    if not full and key in _CACHE:
        return _CACHE[key]
    out = _run(policy, p, w, seed, full)
    if not full:
        _CACHE[key] = out
    return out


def _run(policy, p, w, seed, full):
    K, l0, S = habitat(seed)
    S = S.copy()
    n = len(K)
    A, sig, a, d = np.array([AT.params(k) for k in K]).T
    A = A * (1 - P["SG"] * 0.0)          # calm forager (s = 0)
    ks = int(round(w * FAM))
    shared = np.zeros(n, bool)
    shared[:ks] = True
    shared[FAM:FAM + ks] = True
    cand = np.zeros(n, bool)
    cand[FAM:] = True
    tended = np.zeros(n, bool)
    if policy in "TH":
        tended[np.where(shared)[0][:int(round(P["TEND_N"]))]] = True
    fw = np.where(tended & (policy == "H"), P["ANCHOR"], 1.0)   # focal weight in turnout
    att = np.where(shared, P["BASE_ATT"], 0.0)                 # partners' turnout a_j
    ema = np.where(shared, 1.0 / P["TEND_GAP"], 0.0)            # focal visit rate, for regularity
    qr = q_rival(p)
    lpos, lneg = np.maximum(l0, 0), np.minimum(l0, 0)

    h, m = np.ones(n), np.ones(n)
    H = int(P["H"])
    ntry, gap = max(1, int(round(P["N_TRY"]))), max(1, int(round(P["GAP"])))
    tgap = max(1, int(round(P["TEND_GAP"])))
    rh, rm = np.exp(-P["RHO"]), np.exp(-P["EPS"])
    tries = np.zeros(n, int)
    last = np.full(n, -10 ** 6)
    trial_open = cand.copy() if policy in "BTH" else np.zeros(n, bool)
    late_use = np.zeros(n, int)
    vals = np.empty(H)
    hist = [[] for _ in range(n)]          # experienced values per source (LIKED metric)
    N0 = n0()

    def turn():
        reg = np.minimum(1.0, ema * P["TEND_GAP"])
        return P["N_PART"] * att + fw * reg

    def quality():
        return np.where(shared, q_shared(turn()), qr)

    def predict(q):
        Sn = S + 1
        return lneg + q * (lpos + A * (1 - np.exp(-Sn / sig)) * h * (1 - a) * m * (1 - d))

    cur, E = -1, None
    order = list(range(n))
    for t in range(H):
        q = quality()
        if t < len(order):
            i = order[t]
        else:
            pred = predict(q)
            due = np.where((trial_open & (t - last >= gap)) | (tended & (t - last >= tgap)))[0]
            if len(due):
                i = due[np.argmin(last[due])]
            else:
                if pred[cur] >= E:
                    i = cur
                else:
                    good = pred >= E
                    pool = good if good.any() else np.ones(n, bool)
                    i = int(np.argmax(np.where(pool, pred, -np.inf)))
        if shared[i]:
            S[i] += (1 - P["TEACH"]) + P["TEACH"] * min(turn()[i] / N0, 2.0)
        else:
            S[i] += 1
        h[i] *= 1 - a[i]
        m[i] *= 1 - d[i]
        v = lneg[i] + q[i] * (lpos[i] + A[i] * (1 - np.exp(-S[i] / sig[i])) * h[i] * m[i])
        hist[i].append(v)
        if i != cur:
            v -= P["SW"]
        vals[t] = v
        E = v if E is None else (E + (v - E) / (t + 1) if t < len(order) else E + P["EMA"] * (v - E))
        tries[i] += cand[i]
        last[i] = t
        if trial_open[i] and tries[i] >= ntry:
            trial_open[i] = False
        if t >= 0.75 * H:
            late_use[i] += 1
        cur = i
        rec = np.ones(n, bool)
        rec[i] = False
        h[rec] = 1 - (1 - h[rec]) * rh
        m[rec] = 1 - (1 - m[rec]) * rm
        # partners and the focal person's regularity
        vis = np.zeros(n)
        vis[i] = 1.0
        ema += (vis - ema) / P["REG_W"]
        if shared.any():
            tgt = np.minimum(1.0, (1 - p) * P["BASE_ATT"] * q_shared(turn()))
            att = np.where(shared, att + P["ADJ"] * (tgt - att), 0.0)
    lik = lneg + lpos + A * (1 - np.exp(-S / sig))
    acq = int((cand & (lik > 0) & (late_use > 0)).sum())
    likedx = sum(int(cand[c] and len(hist[c]) >= LIKED_N and np.mean(hist[c][-LIKED_N:]) > max(0.0, l0[c] + LIKED_MARGIN))
                 for c in range(n))
    out = dict(acq=acq, likedx=likedx, late=vals[-H // 3:].mean(), pl=vals.mean(),
               turnout=att[shared].mean() if shared.any() else np.nan,
               shared_use=late_use[shared].sum() / late_use.sum(),
               turn2=att[np.where(shared)[0][:int(round(P["TEND_N"]))]].mean() if shared.any() else np.nan)
    if full:
        out.update(att=att, late_use=late_use, shared=shared)
    return out


def avg(policy, seeds=SEEDS, **kw):
    rs = [run(policy, seed=sd, **kw) for sd in range(seeds)]
    return {k: (np.mean([r[k] for r in rs]) if not np.isnan(rs[0][k]) else np.nan) for k in rs[0]}


def dp(policy, key, w, p1, p0=0.0, seeds=SEEDS):
    """Paired effect of others' feed use p0 -> p1 on the focal person's `key`."""
    return ST.paired(lambda sd: run(policy, p=p0, w=w, seed=sd)[key],
                     lambda sd: run(policy, p=p1, w=w, seed=sd)[key], seeds)


def crossover(vals_by_w):
    """Mix w at which the effect changes sign (linear interpolation); nan if it never does."""
    v = np.asarray(vals_by_w)
    if v[0] <= 0:
        return 0.0
    for k in range(1, len(v)):
        if v[k] <= 0:
            return WS[k - 1] + (WS[k] - WS[k - 1]) * v[k - 1] / (v[k - 1] - v[k])
    return np.nan


KEYS = ["CROWD", "N_PART", "BASE_ATT", "THR", "HILL", "ADJ", "TEACH", "TEND_GAP", "ANCHOR", "REG_W",
        "EMA", "SW", "N_TRY", "GAP", "FAM_L0", "FAM_K", "CAND_K", "CAND_L0", "RHO", "EPS"]

def liked_report():
    """--liked: the LIKED metric next to the old one, at defaults (no robustness sweep)."""
    print(__doc__.split("\n")[0])
    print(f"LIKED (>= {LIKED_N} uses; mean experienced value of the last {LIKED_N} > max(0, l0 + {LIKED_MARGIN})) "
          f"vs old 'acquired' (liked at end and used in the last quarter); {SEEDS} seeds, of {CAND} candidates")
    for w in (0.0, 0.5, 1.0):
        for pol in ("A", "B", "T", "H"):
            cells = []
            for p in (0.0, 0.4, 0.6):
                r = avg(pol, p=p, w=w)
                cells.append(f"p={p:.1f}: {r['likedx']:.2f} (old {r['acq']:.2f})")
            print(f"  w={w:.1f} {pol}  " + " | ".join(cells))
    for w in (0.5, 1.0):
        print(f"  B, w={w:.1f}, p 0 -> 0.6, change in LIKED: " + ST.fmt_paired(dp("B", "likedx", w, 0.6))
              + "; old: " + ST.fmt_paired(dp("B", "acq", w, 0.6)))


if __name__ == "__main__" and "--liked" in sys.argv:
    liked_report()
    sys.exit()

if __name__ == "__main__":
    print(__doc__.split("\n")[0])
    print(f"Acquired-taste fit reused: A1={AT.A1:.2f} s1={AT.S1:.2f} a0={AT.A0:.3f}")
    print("Parameters:", ", ".join(f"{k}={v:g}" for k, v in P.items()))
    print(f"Habitat: {FAM} familiar + {CAND} complex candidates; mix w = share of each that is shared; "
          f"{SEEDS} seeds. The focal person never uses the feed; others use it a share p of their time.")

    print("\n0. The two mechanisms on their own (mean field, no forager)")
    print("   p      rival q_r | shared turnout a* and patch quality q_s: casual visitor (weight 1) | host (weight %g)"
          % P["ANCHOR"])
    for p in PS + [0.9]:
        ac, ah = turnout_eq(p, 1.0), turnout_eq(p, P["ANCHOR"])
        print(f"   {p:.1f}    {q_rival(p):.2f}      |   a*={ac:.2f}  q_s={q_shared(P['N_PART'] * ac + 1):.2f}"
              f"            |   a*={ah:.2f}  q_s={q_shared(P['N_PART'] * ah + P['ANCHOR']):.2f}")

    print("\n1. Focal long-run pleasure (last third) by others' feed use p, mix w and policy; means over seeds")
    print("   [acquired candidates /4 in brackets; turnout = partners' mean share attending at the end]")
    table = {}
    for pol, name in POLS:
        print(f"  {name}")
        for w in WS:
            row = []
            for p in PS:
                r = avg(pol, w=w, p=p)
                table[pol, w, p] = r
                row.append(f"{r['late']:+.3f} [{r['acq']:.2f}]")
            tn = "" if w == 0 else f"  turnout p=0 {table[pol, w, 0.0]['turnout']:.2f} -> p=.8 {table[pol, w, 0.8]['turnout']:.2f}"
            print(f"   w={w:.2f}  " + "  ".join(row) + tn)
    print("   columns: p = " + ", ".join(f"{p:.1f}" for p in PS))

    print("\n2. Effect of others' feed use (p = 0 -> 0.6) on the focal person, paired over seeds")
    for pol, name in POLS:
        for w in [0.0, 0.5, 1.0]:
            print(f"  {name:14s} w={w:.2f}  long-run pleasure " + ST.fmt_paired(dp(pol, "late", w, 0.6),
                  base=table[pol, w, 0.0]["late"]) + "; acquired " + ST.fmt_paired(dp(pol, "acq", w, 0.6)))

    print("\n3. Which dominates: the mix w* at which the effect of p on the focal person's long-run pleasure")
    print("   changes sign (positive below w*: crowding relief wins; negative above: co-forager loss wins)")
    for pol, name in POLS:
        row = []
        for p in PS[1:]:
            eff = [table[pol, w, p]["late"] - table[pol, w, 0.0]["late"] for w in WS]
            c = crossover(eff)
            row.append(f"p={p:.1f}: w*={'none' if np.isnan(c) else f'{c:.2f}'}")
        print(f"  {name:14s} " + "  ".join(row))

    print("\n4. Does tending offset the loss? All-shared (w=1) and half-shared (w=0.5) habitats")
    for w in [1.0, 0.5]:
        b0 = table["B", w, 0.0]["late"]
        for p in [0.4, 0.6, 0.8]:
            b, t_, h_ = (table[x, w, p]["late"] for x in "BTH")
            lossb, losst, lossh = b0 - b, table["T", w, 0.0]["late"] - t_, table["H", w, 0.0]["late"] - h_
            print(f"  w={w:.2f} p={p:.1f}: loss from p  B {lossb:+.3f}  T {losst:+.3f}  H {lossh:+.3f} | "
                  f"level vs B at p=0: T {t_ - b0:+.3f}  H {h_ - b0:+.3f} | turnout on the 2 tendable patches B {table['B', w, p]['turn2']:.2f} "
                  f"T {table['T', w, p]['turn2']:.2f} H {table['H', w, p]['turn2']:.2f}")
        for pol in "TH":
            print(f"  w={w:.2f} p=0.6: {pol} - B long-run pleasure " + ST.fmt_paired(
                ST.paired(lambda sd: run("B", p=0.6, w=w, seed=sd)["late"],
                          lambda sd: run(pol, p=0.6, w=w, seed=sd)["late"], SEEDS)))

    print("\n5. Robustness: new and reused invented parameters redrawn log-uniformly within 3x (hx_stats.sweep);")
    print("   40 worlds; effect per world = mean over 3 seeds; policy B unless named; p = 0 -> 0.6")
    print("   Redrawn:", ", ".join(KEYS), "(the acquired-taste fit held fixed; H held at 3000 for run time)")
    SW_SEEDS = 3

    _CACHE.clear()

    def m1(pol, key, **kw):
        return np.mean([run(pol, seed=sd, **kw)[key] for sd in range(SW_SEEDS)])

    def eff(pol, key, w, p=0.6):
        return lambda: m1(pol, key, w=w, p=p) - m1(pol, key, w=w, p=0.0)

    def neg(f):
        return lambda: -f()

    def wstar():
        e = [m1("B", "late", w=w, p=0.6) - m1("B", "late", w=w, p=0.0) for w in WS]
        c = crossover(e)
        return 1.5 if np.isnan(c) else c   # 1.5 marks "relief wins at every mix"

    tests = [
        ("all rival: others' feed use raises focal pleasure", eff("B", "late", 0.0)),
        ("all shared: others' feed use lowers focal pleasure", neg(eff("B", "late", 1.0))),
        ("all shared: others' feed use cuts acquired tastes", neg(eff("B", "acq", 1.0))),
        ("half shared: net effect positive (relief dominates)", eff("B", "late", 0.5)),
        ("half shared: net effect positive at p = 0.8", eff("B", "late", 0.5, p=0.8)),
        ("all shared: tending (T) shrinks the loss", lambda: eff("T", "late", 1.0)() - eff("B", "late", 1.0)()),
        ("all shared: hosting (H) shrinks the loss", lambda: eff("H", "late", 1.0)() - eff("B", "late", 1.0)()),
        ("all shared: hosting shrinks the loss more than tending", lambda: eff("H", "late", 1.0)() - eff("T", "late", 1.0)()),
        ("all shared: host at p=.6 >= B at p=0 (full offset)",
         lambda: m1("H", "late", w=1.0, p=0.6) - m1("B", "late", w=1.0, p=0.0)),
        ("all shared: hosting keeps tended patches' turnout higher",
         lambda: m1("H", "turn2", w=1.0, p=0.6) - m1("B", "turn2", w=1.0, p=0.6)),
        ("all shared: tending alone keeps their turnout higher",
         lambda: m1("T", "turn2", w=1.0, p=0.6) - m1("B", "turn2", w=1.0, p=0.6)),
    ]
    for i, (name, f) in enumerate(tests):
        r = ST.sweep(P, f, KEYS, draws=40, seed=i)
        v = r["vals"]
        print(f"   {name:58s} median {r['median']:+.3f}, middle half {r['q1']:+.3f} to {r['q3']:+.3f}, "
              f"holds (>0) in {100 * r['pos']:.0f}% of {r['n']} worlds, ties (=0) {100 * np.mean(v == 0):.0f}%")
    r = ST.sweep(P, wstar, KEYS, draws=40, seed=99)
    v = r["vals"]
    print(f"   crossover mix w* (p=.6, B): median {r['median']:.2f}, middle half {r['q1']:.2f} to {r['q3']:.2f}; "
          f"relief wins at every mix in {100 * np.mean(v > 1):.0f}% of worlds, loss wins at every mix "
          f"in {100 * np.mean(v == 0):.0f}%")
