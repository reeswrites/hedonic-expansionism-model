"""Bridges into acquired tastes, and the limits on them.

hx_foraging.py showed that the leave rule (the marginal value theorem: leave anything that falls
below the habitat average) almost never acquires a taste that starts disliked. hx_variation.py
added two toy bridges (a liked foothold item; a constant secondary reward). This script models
bridges as the research describes them, and the limits that stop them:

  drug     dependence-based. Caffeine raises liking for a paired flavour mainly by relieving
           withdrawal (negative reinforcement), so it works in habitual or deprived users only
           (Yeomans, Spetch & Rogers 1998; review: Learning & Behavior 2021). Modelled with a
           dependence level D and a drug level c. A dose relieves withdrawal D (1 - c); that relief
           is felt as reward and also conditions liking for the vehicle's flavour (C, learned
           toward the relief, Rescorla-Wagner style, and extinguished when the flavour comes without
           relief). The conditioned liking is expressed in proportion to current dependence
           (state-dependent: it shows when you need the drug) [assumed]. Between doses, withdrawal
           costs OMEGA D (1 - c) per slot [assumed].
  social   on trying and returning, not on liking. Being told a food was popular doubled children's
           intake (DeJesus, Shutts & Kinzler 2018), but tastes rarely spread between friends in
           observational data (Lewis, Gonzalez & Kaufman 2012: strong selection, weak influence).
           Modelled as a bonus to the PREDICTED value of a candidate (you expect it to be good,
           others like it), fading as exp(-uses/N_SOC) as your own experience replaces it, with
           no effect on experienced value or on liking.
  pair     evaluative conditioning: pairing with something already liked shifts liking itself, a
           medium effect (d = 0.52, Hofmann et al. 2010, 214 studies; as cited). Modelled as the
           partner's value added to each paired use (wearing out with the pair's h m) plus a
           conditioned liking E learned toward
           EC_MAX, which is slow to extinguish once the pairing stops (EC is reported to resist
           extinction; Walther, Weil & Langer 2011, secondary).

All three are set to the same first-use push BPUSH (anticipated relief at habitual dependence with
the drug fully cleared, the social bonus, the partner's value), so they differ only in what they act
on. Bridges are active for the first STOP slots, then removed (the drug stops: candidates become
"decaf"; the friend or the popularity signal goes; the pairing ends).

Limits:
  prejudice   a style-level aversion (Hargreaves 1984: avant-garde jazz stayed disliked, put down to
              stereotypes about the style). A penalty PJ on the predicted value of every item in a
              style (blocks trying), worn down by PJ_DEC per use in the style. Compared with item-level
              dislike of the same size on one item or on every item of the style. (A prejudice that
              also colours experience and resists exposure is, in this model, the same as a dislike
              of every item in the style.)
  sickness    a sickness-paired item's liking is capped at SICK_CAP whatever is learned (taste
              aversion; near-permanent, so the cap does not relax within the horizon) [assumed].
  ceiling     strong initial dislike limits the rise (Swap 1977, as reported: exposure to people
              first disliked made dislike worse). The total rise (learned + conditioned) is scaled by
              g(l0) = 1 for l0 >= L_CEIL0, falling linearly to 0 at L_CEIL0 - CEIL_W [assumed form].
  innate      innately negative tastes (bitter, chili burn) can reverse when experienced as safe and
              kept below the pain point (Rozin et al. 2013, "benign masochism"; people prefer a level
              just below what they find unpleasant). Threat T starts at 1 and falls by SAFE per use
              at a dose q <= QP; the innate part is INN q (1 - 2T); a dose above the pain point
              hurts (PAIN (q - QP)) and sensitizes (lowers the base liking by SENS_P (q - QP)).
Anxiety s acts through two channels: search (novel items, used fewer than N_NOVEL times, are
predicted ANX_N s worse, so fewer are tried; Jaeger et al. 2021: induced fear cut novel-food choice)
and learning (the learned gain is scaled by 1 - SG s, as in hx_foraging).

Habitat (hx_foraging shapes, extended to styles): FAM familiar sources (K ~ 0.5, liking ~ 0.3,
capital 30) and NREG styles of NPER candidates each (complexity ~ CAND_K per style, initial
liking ~ -CAND_L0 per style plus item noise L_SD). A use adds 1 to the item's capital and TRANS
to the other items in its style (liking generalizes within a style: Gordon & Holyoak 1983)
[assumed amount]. Policies as in hx_foraging: A, the leave rule (oracle on the next value, with the
bridges' and limits' effects on prediction); B, committed returns (N_TRY tries every GAP slots for
each candidate whose predicted first value clears TRY_FLOOR, then judged by A). Unlike hx_foraging
there is no forced first sampling of candidates: being tried at all is part of what bridges and
limits change.

Measures (as hx_discovery):
  LIKED   candidates whose rested liking (the taste itself, no bridge reward: l0 + g (G_K(S) m + C_eff
          + E), capped) stays >= THETA at every
          checkpoint (every 50 slots) in the last third of the horizon. "Durable" = LIKED after the
          bridge has been removed for most of the run.
  old     hx_foraging's metric: fresh liking > 0 at the end and used in the last quarter.
  pleasure  mean experienced value per slot, withdrawal costs included.

Every parameter in P is invented ([assumed]) unless a source is named; the acquired-taste fit is
hx_acquired_taste's calibration, held fixed.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hx_acquired_taste as AT  # noqa: E402  (calibrated Berlyne two-factor fit, reused)
import hx_stats as ST  # noqa: E402

P = dict(
    RHO=AT.RHO, EPS=AT.EPS,      # freshness / novelty recovery per slot (hx_acquired_taste)
    H=3000.0, STOP=1000.0,       # horizon; bridges removed at STOP [assumed]
    EMA=0.02, SW=0.10,           # habitat-average rate, switch cost (hx_foraging) [assumed]
    N_TRY=12.0, GAP=4.0,         # policy B tries and spacing (hx_foraging) [assumed]
    FAM_L0=0.3, FAM_K=0.5,       # familiar sources (hx_foraging) [assumed]
    CAND_K=6.0, CAND_L0=0.6,     # candidates' median complexity and mean initial dislike (hx_foraging) [assumed]
    L_SD=0.15,                   # item-level noise in initial liking within a style [assumed]
    TRANS=0.3,                   # capital transfer to the other items of a style per use [assumed]
    TRY_FLOOR=-1.0,              # B: willing to commit to a candidate predicted at least this good [assumed]
    BPUSH=1.0,                   # every bridge's first-use push (equalized) [assumed]
    N_SOC=8.0,                   # social bonus fades as exp(-uses/N_SOC): own experience replaces it [assumed]
    # drug bridge
    D0=0.8,                      # habitual user's starting dependence (0..1) [assumed]
    KAPPA=0.15,                  # dependence gained per dose: D += KAPPA (1 - D) [assumed]
    DDEC=0.01,                   # dependence lost per slot [assumed]
    LAM=0.35,                    # drug cleared per slot: c *= exp(-LAM) [assumed]
    OMEGA=0.05,                  # withdrawal discomfort per slot, OMEGA D (1 - c) [assumed]
    ALPHA_C=0.15,                # drug-conditioning learning / extinction rate per use [assumed]
    # pairing bridge
    ALPHA_E=0.15,                # EC learning rate per paired use [assumed]
    EC_MAX=0.52,                 # EC asymptote: d = 0.52 (Hofmann 2010) x one liking unit per SD [assumed conversion]
    EC_EXT=0.01,                 # EC lost per unpaired use (resists extinction) [assumed]
    # prejudice
    PJ=0.6,                      # style prejudice on predicted value [assumed]
    PJ_DEC=0.1,                  # share of prejudice lost per use in the style [assumed]
    # anxiety
    ANX=0.5,                     # anxiety level when "anxious" (0..1) [assumed]
    ANX_N=1.0,                   # novelty penalty on prediction per unit anxiety [assumed]
    N_NOVEL=3.0,                 # uses before an item stops counting as novel [assumed]
    SG=0.5,                      # learning channel: gain scaled by 1 - SG s (hx_foraging) [assumed]
    # limits
    SICK_CAP=-0.3,               # sickness-paired item's liking cap [assumed]
    L_CEIL0=-1.0, CEIL_W=1.0,    # strong-dislike ceiling: g falls from 1 at L_CEIL0 to 0 at L_CEIL0 - CEIL_W [assumed]
    INN=0.8,                     # innate negativity per unit dose [assumed]
    QP=1.0,                      # pain point (dose) [assumed]
    SAFE=0.1,                    # threat lost per safe use [assumed]
    PAIN=1.0,                    # pain per unit dose above QP [assumed]
    SENS_P=0.1,                  # base liking lost per unit dose above QP per use (sensitization) [assumed]
    INN_BASE=0.2,                # innate item's liking apart from the innately negative part [assumed]
)
THETA = 0.3                      # LIKED threshold, a measurement choice (hx_discovery) [assumed]
FAM, NREG, NPER = 3, 3, 3
NC = NREG * NPER
BRIDGES = ["none", "social", "pair", "drug"]


def habitat(seed):
    r = np.random.default_rng(1000 + seed)
    reg = np.repeat(np.arange(NREG), NPER)
    Kf = P["FAM_K"] * np.exp(r.uniform(-0.5, 0.5, FAM))
    l0f = P["FAM_L0"] * r.uniform(0.5, 1.5, FAM)
    Kr = P["CAND_K"] * np.exp(r.uniform(-0.7, 0.7, NREG))
    Kc = Kr[reg] * np.exp(r.uniform(-0.3, 0.3, NC))
    l0r = -P["CAND_L0"] * r.uniform(0.25, 1.75, NREG)
    l0c = l0r[reg] + r.normal(0, P["L_SD"], NC)
    return np.r_[Kf, Kc], np.r_[l0f, l0c], np.r_[np.full(FAM, -1), reg]


def ceil_g(l0):
    return np.clip(1 - (P["L_CEIL0"] - l0) / P["CEIL_W"], 0, 1)


def run(policy="A", bridge="none", seed=0, stop=True, s=0.0, anx_search=True, anx_learn=True,
        naive=False, state_dep=True, pj=0.0, dis_one=0.0, dis_all=0.0, sick=False,
        ceiling=True, forget=0.0, l0_set=None, full=False):
    """One forager over H slots. bridge applies to every candidate until STOP (if stop) or forever.
    pj: prejudice on style 0 (on prediction only).
    dis_one / dis_all: item-level dislike added to one / every item of style 0 (true initial liking).
    sick: the first candidate of style 0 is sickness-paired. l0_set: override candidates' l0."""
    K, l0, reg = habitat(seed)
    l0 = l0.copy()
    if l0_set is not None:
        l0[FAM:] = l0_set
    st0 = np.where(reg == 0)[0]
    l0[st0[0]] -= dis_one
    l0[st0] -= dis_all
    n = len(K)
    cand = reg >= 0
    par = np.array([AT.params(k) for k in K])
    A, sig, a, d = par.T
    if anx_learn:
        A = A * (1 - P["SG"] * s)
    g = ceil_g(l0) if ceiling else np.ones(n)
    g[~cand] = 1.0
    cap = np.full(n, np.inf)
    if sick:
        cap[st0[0]] = P["SICK_CAP"]
    S = np.r_[np.full(FAM, 30.0), np.zeros(NC)]
    h, m = np.ones(n), np.ones(n)
    C, E = np.zeros(n), np.zeros(n)
    uses = np.zeros(n, int)
    pjv = pj
    instyle = reg == 0
    D = 0.0 if naive else P["D0"]
    c = 0.0
    rgain = P["BPUSH"] / P["D0"]
    H = int(P["H"])
    STOP = int(P["STOP"]) if stop else H + 1
    ntry, gap = max(1, int(round(P["N_TRY"]))), max(1, int(round(P["GAP"])))
    nnov = max(1, int(round(P["N_NOVEL"])))
    rh, rm = np.exp(-P["RHO"]), np.exp(-P["EPS"])
    lf = 1 - forget
    trial_open = np.zeros(n, bool)
    eligible_checked = np.zeros(n, bool)
    tries = np.zeros(n, int)
    last = np.full(n, -10 ** 6)
    late_use = np.zeros(n, int)
    vals = np.zeros(H)
    chk = []
    t0chk = H - H // 3
    cur, Eh = -1, None

    def rise(Sx, hm):
        Ceff = C * (min(1.0, D / P["D0"]) if state_dep else 1.0)
        return g * (A * (1 - np.exp(-Sx / sig)) * hm + Ceff + E)

    def taste(Sx, hm):
        return np.minimum(l0 + rise(Sx, hm), cap)

    for t in range(H):
        on = t < STOP
        relief_now = D * (1 - c) if (bridge == "drug" and on) else 0.0
        # prediction of the next use of each source (oracle, plus bridge/limit distortions)
        pred = taste(S + 1, h * (1 - a) * m * (1 - d))
        if on and bridge == "social":     # others' enthusiasm, replaced by own experience as uses accrue
            pred = pred + cand * P["BPUSH"] * np.exp(-uses / P["N_SOC"])
        elif on and bridge == "pair":     # the liked partner, wearing out along with the pair
            pred = pred + cand * P["BPUSH"] * h * (1 - a) * m * (1 - d)
        elif on and bridge == "drug":     # anticipated withdrawal relief
            pred = pred + cand * rgain * relief_now
        pred = pred - pjv * instyle
        if anx_search and s > 0:
            pred = pred - P["ANX_N"] * s * (cand & (uses < nnov))
        if policy == "B":
            newly = cand & ~eligible_checked & (pred >= P["TRY_FLOOR"])
            trial_open |= newly
            eligible_checked |= newly
        if t < FAM:
            i = t
        else:
            due = np.where(trial_open & (t - last >= gap))[0]
            if len(due):
                i = due[np.argmin(last[due])]
            elif cur >= 0 and pred[cur] >= Eh:
                i = cur
            else:
                good = pred >= Eh
                i = int(np.argmax(np.where(good, pred, -np.inf))) if good.any() else int(np.argmax(pred))
        # use i
        S[i] += 1
        if cand[i] and P["TRANS"] > 0:
            same = (reg == reg[i])
            same[i] = False
            S[same] += P["TRANS"]
        h[i] *= 1 - a[i]
        m[i] *= 1 - d[i]
        v = taste(S, h * m)[i]
        if cand[i] and on and bridge == "pair":
            v += P["BPUSH"] * h[i] * m[i]
        if cand[i] and bridge == "drug":
            rel = D * (1 - c) if on else 0.0
            v += rgain * rel
            C[i] += P["ALPHA_C"] * (P["EC_MAX"] * rel / P["D0"] - C[i])
            if on:
                c = 1.0
                D += P["KAPPA"] * (1 - D)
        if cand[i] and bridge == "pair":
            if on:
                E[i] += P["ALPHA_E"] * (P["EC_MAX"] - E[i])
            else:
                E[i] *= 1 - P["EC_EXT"]
        if instyle[i]:
            pjv *= 1 - P["PJ_DEC"]
        if i != cur:
            v -= P["SW"]
        v -= P["OMEGA"] * D * (1 - c)
        vals[t] = v
        Eh = v if Eh is None else (Eh + (v - Eh) / (t + 1) if t < FAM else Eh + P["EMA"] * (v - Eh))
        uses[i] += 1
        tries[i] += 1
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
        S[rec] *= lf
        c *= np.exp(-P["LAM"])
        D *= 1 - P["DDEC"]
        if t >= t0chk and (t - t0chk) % 50 == 0:
            chk.append(taste(S, m))
    rested = np.array(chk).min(0)
    fresh = taste(S, np.ones(n))
    liked = cand & (rested >= THETA)
    old = cand & (l0 < 0) & (fresh > 0) & (late_use > 0)
    out = dict(liked=int(liked.sum()), old=int(old.sum()), tried=int((cand & (uses > 0)).sum()),
               novel=int(np.minimum(uses[cand], nnov).sum()), pl=float(vals.mean()),
               late=float(vals[-H // 3:].mean()),
               s0=int((liked & instyle).sum()), s0_tried=int((instyle & (uses > 0)).sum()),
               s0_old=int((old & instyle).sum()), sick_liked=int(liked[st0[0]]),
               Ceff=float((C * min(1.0, D / P["D0"]))[cand].mean()), E=float(E[cand].mean()), D=D)
    if full:
        out.update(rested=rested, l0=l0, uses=uses, late_use=late_use)
    return out


KO = ("liked", "old", "tried", "novel", "pl", "late", "s0", "s0_tried", "s0_old", "sick_liked", "Ceff", "E", "D")


def avg(seeds, **kw):
    rs = [run(seed=sd, **kw) for sd in range(seeds)]
    return {k: float(np.mean([r[k] for r in rs])) for k in KO}


def innate_stream(q, N=40):
    """Committed exposures at dose q to an innately negative item (no forager): rested liking after
    each exposure. Threat T falls by SAFE per safe use (q <= QP); above QP pain sensitizes."""
    T, base, out = 1.0, P["INN_BASE"], []
    for _ in range(N):
        if q <= P["QP"]:
            T *= 1 - P["SAFE"]
        else:
            base -= P["SENS_P"] * (q - P["QP"])
        out.append(base + P["INN"] * q * (1 - 2 * T) - P["PAIN"] * max(0.0, q - P["QP"]))
    return np.array(out)


KEYS = [k for k in P if k not in ("H", "STOP")]


def intfix():
    for k in ("N_TRY", "GAP", "N_NOVEL"):
        P[k] = max(1.0, float(round(P[k])))


if __name__ == "__main__":
    SEEDS = 16
    print(__doc__.split("\n")[0])
    print("Invented parameters:", ", ".join(f"{k}={v:g}" for k, v in P.items()))
    print(f"THETA={THETA}; {FAM} familiar sources, {NREG} styles x {NPER} candidates; {SEEDS} seeds per cell;"
          f" bridges on for slots 0..{int(P['STOP'])} of {int(P['H'])}")
    print(f"Calibrated acquired-taste fit: A1={AT.A1:.2f} s1={AT.S1:.2f} a0={AT.A0:.3f}")
    f = lambda r: (f"LIKED {r['liked']:4.2f}/{NC}  old {r['old']:4.2f}  tried {r['tried']:4.1f}  "
                   f"pleasure {r['pl']:+.3f}")

    # ------------------------------------------------------------ 1. which bridge, and how durable
    print("\n1. Bridges compared at equal first-use push BPUSH=%.1f. 'on' = bridge kept all run;"
          " 'stopped' = removed at slot %d (LIKED measured in the last third, long after)." % (P["BPUSH"], P["STOP"]))
    res1 = {}
    for pol in ("A", "B"):
        print(f"  policy {pol} ({'leave rule' if pol == 'A' else 'committed returns'})")
        for br, kw in [("none", {}), ("social", {}), ("pair", {}), ("drug", {}), ("drug naive", dict(naive=True))]:
            b = br.split()[0]
            on = avg(SEEDS, policy=pol, bridge=b, stop=False, **kw)
            off = avg(SEEDS, policy=pol, bridge=b, stop=True, **kw)
            res1[(pol, br)] = (on, off)
            surv = off["liked"] / on["liked"] if on["liked"] > 0 else float("nan")
            print(f"    {br:10s} on: {f(on)} | stopped: {f(off)} | kept {surv:4.0%}")
    print("  (drug = habitual user, dependence D0=%.1f at the start; drug naive = D starts at 0)" % P["D0"])

    print("\n 1b. Push size: LIKED after the bridge stopped (A, leave rule)")
    print("    BPUSH | " + "  ".join(f"{b:>7s}" for b in BRIDGES[1:]) + "   (on: " + "  ".join(BRIDGES[1:]) + ")")
    old_b = P["BPUSH"]
    for bp in [0.5, 1.0, 1.5, 2.0, 3.0]:
        P["BPUSH"] = bp
        offs = [avg(SEEDS, bridge=b)["liked"] for b in BRIDGES[1:]]
        ons = [avg(SEEDS, bridge=b, stop=False)["liked"] for b in BRIDGES[1:]]
        print(f"    {bp:5.1f} | " + "  ".join(f"{x:7.2f}" for x in offs) + "   (on: " +
              "  ".join(f"{x:.2f}" for x in ons) + ")")
    P["BPUSH"] = old_b

    # ------------------------------------------------------------ 2. drug durability
    print("\n2. Does dependence-bridged liking survive stopping the drug? (habitual user, BPUSH=%.1f)" % P["BPUSH"])
    print("   Policy B (every taste gets its exposures) unless noted. C_eff = conditioned liking as expressed"
          " (C x D/D0), mean over candidates; D = dependence at the end.")
    print("   'stopped' = drug removed at slot %d (decaf: same flavour, no relief); the item stays available."
          % P["STOP"])
    oc, oa = P["CAND_L0"], P["ALPHA_C"]
    for cl in [0.6, 1.2]:
        P["CAND_L0"] = cl
        print(f"  mean initial dislike CAND_L0={cl}" + ("  (default)" if cl == oc else "  (marginal tastes)"))
        for lab, kw, ac in [("B, default (state-dependent C)", {}, oa),
                            ("B, C not state-dependent", dict(state_dep=False), oa),
                            ("B, no conditioning (ALPHA_C=0)", {}, 0.0),
                            ("B, + forgetting 0.002/slot unused", dict(forget=0.002), oa),
                            ("A (leave rule), default", dict(policy="A"), oa)]:
            P["ALPHA_C"] = ac
            kw = dict(dict(policy="B"), **kw)
            on = avg(SEEDS, bridge="drug", stop=False, **kw)
            off = avg(SEEDS, bridge="drug", **kw)
            pon = avg(SEEDS, bridge="pair", stop=False, **kw)
            poff = avg(SEEDS, bridge="pair", **kw)
            print(f"    {lab:34s} drug on: LIKED {on['liked']:4.2f} C_eff {on['Ceff']:.2f} D {on['D']:.2f} | stopped:"
                  f" LIKED {off['liked']:4.2f} (old {off['old']:4.2f}) D {off['D']:.2f} | pleasure {on['pl']:+.2f} ->"
                  f" {off['pl']:+.2f} || pair: {pon['liked']:4.2f} -> {poff['liked']:4.2f} (E on {pon['E']:.2f})")
        P["ALPHA_C"] = oa
    P["CAND_L0"] = oc
    print(" 2b. Stronger initial dislike (CAND_L0), ceiling off to isolate the bridges; policy B")
    print("    CAND_L0 | none: LIKED | drug: on -> stopped (C_eff on) | pair: on -> stopped (E on)")
    for cl in [0.6, 1.2, 1.8, 2.4, 3.0]:
        P["CAND_L0"] = cl
        r0 = avg(SEEDS, policy="B", ceiling=False)
        don, doff = avg(SEEDS, policy="B", bridge="drug", stop=False, ceiling=False), avg(SEEDS, policy="B", bridge="drug", ceiling=False)
        pon, poff = avg(SEEDS, policy="B", bridge="pair", stop=False, ceiling=False), avg(SEEDS, policy="B", bridge="pair", ceiling=False)
        print(f"    {cl:7.1f} | {r0['liked']:5.2f}       | {don['liked']:5.2f} -> {doff['liked']:5.2f} ({don['Ceff']:.2f})"
              f"         | {pon['liked']:5.2f} -> {poff['liked']:5.2f} ({pon['E']:.2f})")
    P["CAND_L0"] = oc

    # ------------------------------------------------------------ 3. prejudice vs item-level dislike
    print("\n3. Style prejudice vs item-level dislike (style 0 = 3 of the 9 candidates).")
    print("   s0 = style-0 candidates LIKED (old metric in brackets); s0 tried = style-0 candidates tried at all")
    for pol, br in [("B", "none"), ("A", "social")]:
        print(f"  policy {pol}, bridge {br}")
        base = avg(SEEDS, policy=pol, bridge=br)
        for x in [0.3, 0.6, 1.0]:
            rows = [("no limit", {}), (f"prejudice {x} on the style", dict(pj=x)),
                    (f"dislike {x} on one item", dict(dis_one=x)),
                    (f"dislike {x} on every item", dict(dis_all=x))]
            if x != 0.6:
                rows = rows[1:]
            for lab, kw in rows:
                r = base if not kw else avg(SEEDS, policy=pol, bridge=br, **kw)
                print(f"    {lab:30s} s0 LIKED {r['s0']:.2f} ({r['s0_old']:.2f})  s0 tried {r['s0_tried']:.2f}"
                      f"  all LIKED {r['liked']:.2f}")

    # ------------------------------------------------------------ 4. other limits
    print("\n4. Other limits")
    print(" 4a. Sickness-paired item (style 0, first candidate): LIKED share of that item, by bridge (bridge on)")
    for pol in ("A", "B"):
        print(f"    policy {pol}: " + "  ".join(
            f"{b} {avg(SEEDS, policy=pol, bridge=b, stop=False, sick=True)['sick_liked']:.0%}" for b in BRIDGES))
    print("    same item without the sickness pairing: " + "  ".join(
        f"B/{b} {avg(SEEDS, policy='B', bridge=b, stop=False)['sick_liked']:.0%}" for b in BRIDGES))
    print(" 4b. Strong initial dislike: share of candidates LIKED when every candidate starts at l0 (bridge on;"
          " policy B with TRY_FLOOR off, so every candidate gets its committed tries)")
    print("    l0    | none   none, no ceiling | pair   pair, no ceiling | drug   drug, no ceiling")
    of = P["TRY_FLOOR"]
    P["TRY_FLOOR"] = -1e9
    for L in [-0.3, -0.6, -1.0, -1.3, -1.6, -2.0, -2.5]:
        cells = [avg(SEEDS // 2, policy="B", bridge=b, l0_set=L, stop=False, ceiling=c)
                 for b in ("none", "pair", "drug") for c in (True, False)]
        print(f"    {L:+.1f}  | " + "  ".join(f"{c['liked'] / NC:6.0%}" for c in cells))
    P["TRY_FLOOR"] = of
    print(" 4c. Innately negative taste (benign masochism): liking after n committed exposures, by dose q"
          " (pain point QP=%.1f)" % P["QP"])
    print("    q    | n=1    n=5    n=10   n=20   n=40")
    for q in [0.3, 0.6, 0.9, 1.0, 1.2, 1.5]:
        v = innate_stream(q)
        print(f"    {q:.1f}  | " + "  ".join(f"{v[k - 1]:+.2f}" for k in (1, 5, 10, 20, 40)))
    best = max([0.1 * k for k in range(1, 21)], key=lambda q: innate_stream(q)[-1])
    print(f"    dose with the highest liking after 40 exposures: q={best:.1f} (just at or below the pain point)")

    # ------------------------------------------------------------ 5. anxiety
    print("\n5. Anxiety s=%.1f: through search (novel items predicted worse) vs through learning (gain x(1-SG s))"
          % P["ANX"])
    print("   novel = uses of candidates while still novel (first %d uses each); tried = candidates tried" % int(P["N_NOVEL"]))
    for pol, br in [("B", "none"), ("A", "social"), ("A", "pair"), ("A", "drug")]:
        print(f"  policy {pol}, bridge {br} (on)")
        for lab, kw in [("calm", dict(s=0.0)), ("anxious, search only", dict(s=P["ANX"], anx_learn=False)),
                        ("anxious, learning only", dict(s=P["ANX"], anx_search=False)),
                        ("anxious, both", dict(s=P["ANX"]))]:
            r = avg(SEEDS, policy=pol, bridge=br, stop=False, **kw)
            print(f"    {lab:24s} LIKED {r['liked']:.2f}  old {r['old']:.2f}  tried {r['tried']:.1f}"
                  f"  novel {r['novel']:5.1f}  pleasure {r['pl']:+.3f}")

    # ------------------------------------------------------------ robustness
    NW, SW = 20, 4
    print(f"\nRobustness: invented parameters redrawn log-uniformly within 3x (hx_stats.perturbed), {NW} worlds,"
          f" effect per world = mean over {SW} seeds; THETA and the acquired-taste fit held fixed")
    print("   Redrawn:", ", ".join(KEYS))

    cache = {}

    def L(key="liked", cl=1.0, **kw):
        ck = (cl,) + tuple(sorted(kw.items()))
        if ck not in cache:
            o = P["CAND_L0"]
            P["CAND_L0"] = o * cl
            try:
                cache[ck] = [run(seed=sd, **kw) for sd in range(SW)]
            finally:
                P["CAND_L0"] = o
        return np.mean([r[key] for r in cache[ck]])

    tests = {
        "A durable LIKED: social > drug (habitual)": lambda: L(bridge="social") - L(bridge="drug"),
        "A durable LIKED: pair > drug (habitual)": lambda: L(bridge="pair") - L(bridge="drug"),
        "A durable LIKED: pair > social": lambda: L(bridge="pair") - L(bridge="social"),
        "A durable old metric: social > drug": lambda: L("old", bridge="social") - L("old", bridge="drug"),
        "A durable LIKED: drug > none": lambda: L(bridge="drug") - L(bridge="none"),
        "A: pair gives more pleasure than social (whole run)": lambda: L("pl", bridge="pair") - L("pl", bridge="social"),
        "A drug: habitual acquires more than naive (on)": lambda: L(bridge="drug", stop=False) - L(bridge="drug", stop=False, naive=True),
        "A drug: LIKED falls when the drug stops (default dislike)": lambda: L(bridge="drug", stop=False) - L(bridge="drug"),
        "B, dislike x2: drug LIKED falls when the drug stops": lambda: L(policy="B", bridge="drug", stop=False, cl=2.0) - L(policy="B", bridge="drug", cl=2.0),
        "B, dislike x2: drug loses more on stopping than pair": lambda: (
            (L(policy="B", bridge="drug", stop=False, cl=2.0) - L(policy="B", bridge="drug", cl=2.0))
            - (L(policy="B", bridge="pair", stop=False, cl=2.0) - L(policy="B", bridge="pair", cl=2.0))),
        "B, dislike x2: most drug-bridged LIKED survives stopping": lambda: (
            L(policy="B", bridge="drug", cl=2.0) - 0.5 * L(policy="B", bridge="drug", stop=False, cl=2.0)),
        "B (no bridge) > A with best bridge, durable LIKED": lambda: L(policy="B") - max(L(bridge="pair"), L(bridge="social")),
        "B: prejudice blocks more of style than one-item dislike": lambda: L("s0", policy="B", dis_one=P["PJ"]) - L("s0", policy="B", pj=P["PJ"]),
        "B: prejudice blocks more than dislike on every item": lambda: L("s0", policy="B", dis_all=P["PJ"]) - L("s0", policy="B", pj=P["PJ"]),
        "A social: prejudice blocks more than one-item dislike": lambda: L("s0", bridge="social", dis_one=P["PJ"]) - L("s0", bridge="social", pj=P["PJ"]),
        "B anxiety (both channels) lowers LIKED": lambda: L(policy="B") - L(policy="B", s=P["ANX"]),
        "B anxiety: search costs more LIKED than learning": lambda: L(policy="B", s=P["ANX"], anx_search=False) - L(policy="B", s=P["ANX"], anx_learn=False),
        "B anxiety: learning costs more pleasure than search": lambda: L("pl", policy="B", s=P["ANX"], anx_learn=False) - L("pl", policy="B", s=P["ANX"], anx_search=False),
        "A social anxiety: search costs more LIKED than learning": lambda: L(bridge="social", stop=False, s=P["ANX"], anx_search=False) - L(bridge="social", stop=False, s=P["ANX"], anx_learn=False),
        "innate: safe dose (0.6 QP) liked more than 1.3 QP after 40": lambda: innate_stream(0.6 * P["QP"])[-1] - innate_stream(1.3 * P["QP"])[-1],
        "innate: safe dose (0.6 QP) ends liked (>= THETA)": lambda: innate_stream(0.6 * P["QP"])[-1] - THETA,
    }
    rng = np.random.default_rng(2026)
    vals = {k: [] for k in tests}
    for w in range(NW):
        with ST.perturbed(P, rng, KEYS):
            intfix()
            cache.clear()
            for k, fn in tests.items():
                vals[k].append(float(fn()))
    print("   %-62s %6s %6s %8s" % ("effect (positive = claim holds)", "holds", "ties", "median"))
    for k, v in vals.items():
        v = np.array(v)
        print("   %-62s %5.0f%% %5.0f%% %+8.2f" % (k, 100 * (v > 1e-9).mean(), 100 * (np.abs(v) <= 1e-9).mean(), np.median(v)))
