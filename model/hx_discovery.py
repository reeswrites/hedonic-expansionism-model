"""Discovery with costs: search strategies and scent channels for finding acquirable tastes.

hx_foraging.py let the forager know every candidate for free. Here candidates must be found.
The acquired-taste mechanism (hx_acquired_taste.py: calibrated A1, s1, a0, complexity forms) and
hx_foraging's leave and return rules are reused; everything new is [assumed] unless cited.

Habitat [assumed]. Feature space is a plane; current taste sits at the origin, where FAM familiar
sources live (as in hx_foraging: K ~ 0.5, baseline liking ~ 0.3, capital 30). Candidates sit in
NPATCH patches (regions of feature space, e.g. one brewery's beers, one director's films) at
distance R_MIN..R_MAX from current taste, NPER per patch. Each patch has its own complexity level
(median CAND_K, spread x e^{+-1.2}); each candidate's initial liking falls with its distance d
from current taste:  l0 = L_NEAR - SLOPE d + N(0, L_SD).  Its eventual liking is the steady
liking under spaced use (every GAP slots):  U = l0 + A_K phi_K(GAP).  So near candidates are
liked at once ("easy"), far ones start disliked; those with l0 < 0 and U >= THETA are
"acquirable tastes"; some far, shallow ones never become liked.

Discovery. Candidates start undiscovered. A search is a run of looks: each look draws one
undiscovered candidate through a scent channel, costs that channel's time (slots, scaled by
TRAVEL), and gives a cue of the candidate's eventual liking. Every candidate whose cue is
>= ADOPT is adopted; a session (a search) runs its full MAXLOOK looks by default (SESSION =
"full", Dec 2026). The earlier rule, stopping at the first adoption, is SESSION = "first"
(--first-find); it gave noisier channels more looks (cross-module audit). Looked-at candidates
that are not adopted are passed over for good. Search time is dead time: value 0, everything rests, and it counts in the
habitat average E (the marginal value theorem's travel time, Charnov 1976). The next use after
a search pays the switch cost SW, as in hx_foraging.
Scent channels (Pirolli & Card 1999: value judged from proximal cues; patch, scent, diet):
  browse     own browsing. Picks a patch by category scent (patch's mean U + N(0, CAT_SD),
             softmax at CAT_TAU), then a random candidate in it; cue = U + N(0, N_BROWSE).
             Noisy, cost C_BROWSE.
  friend     a friend whose own taste centre sits FR_DIST away recommends the candidate they
             rate highest for you: opinion = U + N(0, N_FRIEND) (fixed per candidate), pulled
             toward their own region (- FR_BIAS * distance to them) and, by default, toward items
             "one step away" from your taste (- FR_STEP_W * |distance from you - FR_STEP|): a friend
             who overlaps with you on reasons and features but is offset on items. The saved
             results/hx_discovery.txt used the earlier far friend (FR_DIST 1.5, no step term);
             results/hx_discovery_friend.txt (--friend) compares the two. cue = opinion. Less noisy,
             costlier (C_FRIEND). Bridge: their enthusiasm adds BRIDGE to the experienced value of
             the first N_BRIDGE uses of anything they recommended (shared enjoyment).
  ai_narrow  AI recommender ranked by (1-BETA) U + BETA l0 + N(0, N_AI): biased toward what you
             already like (l0 is liking from current taste). Cheap (C_AI). cue = its score.
  ai_pop     the same but biased toward the population mean: BETA weight on the mainstream's
             present liking  L_NEAR - SLOPE * distance to a population centre POP_DIST away.
  ai_scout   reference: the same AI with BETA = 0 (unbiased, ranks by eventual liking).
  known      hx_foraging's world: every candidate discovered at t = 0 with an exact cue.
Search strategies (when to search; all stop when nothing is left undiscovered):
  steady     one search every SEARCH_EVERY slots.
  front      four times as often during the first quarter, then never (same number of searches).
  mvt        search whenever no known source's predicted next value reaches E (leave for a new
             patch only when everything known is below the habitat average, travel included).
B also pauses search while MAXTRIAL committed trials are open (a queue, not an overload).
Policies on adopted candidates (hx_foraging): A, the MVT leave rule (sample a new adoption once,
then stay on a source while its true next value >= E, else go to the best known source >= E);
B, committed returns (N_TRY tries every GAP slots regardless of value, then judged by A).
Unused capital can be forgotten at FORGET per slot (default 0 as in hx_foraging; 0.002, the
hx_digestion_budget rate, as a variant), which makes "sustained" require continued use.

Measures.
  LIKED      known candidates whose rested liking  l0 + G_K(S) m  stays >= THETA at every
             checkpoint (every 50 slots) in the last third of the horizon. Use late is not
             required. Split into acquired (l0 < 0: disliked at first) and easy (l0 >= 0).
  old acq    hx_foraging's metric, on candidates with l0 < 0: fresh liking l0 + G_K(S) > 0 at the
             end and used in the last quarter.
  pleasure   mean experienced value per slot (search slots count 0); "late" = last third.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hx_acquired_taste as AT  # noqa: E402  (calibrated Berlyne two-factor fit, reused)
import hx_stats as ST  # noqa: E402

P = dict(
    RHO=AT.RHO, EPS=AT.EPS,      # freshness / novelty recovery per slot (hx_acquired_taste)
    H=3000.0,                    # horizon in slots (hx_foraging) [assumed]
    EMA=0.02, SW=0.10,           # habitat-average rate, switch cost (hx_foraging) [assumed]
    N_TRY=12.0, GAP=4.0,         # policy B tries and spacing (hx_foraging) [assumed]
    FAM_L0=0.3, FAM_K=0.5,       # familiar sources (hx_foraging) [assumed]
    FORGET=0.0,                  # unused capital forgotten per slot: 0 as in hx_foraging (0.002 = hx_digestion_budget, section 6)
    R_MIN=0.3, R_MAX=4.0,        # patch distance from current taste [assumed]
    PATCH_SD=0.3,                # spread of candidates around a patch centre [assumed]
    CAND_K=2.0,                  # median patch complexity, spread x e^{+-1.2} [assumed]
    L_NEAR=0.8, SLOPE=0.7,       # initial liking l0 = L_NEAR - SLOPE * distance [assumed]
    L_SD=0.2,                    # candidate-level noise in l0 [assumed]
    ADOPT=0.3,                   # adopt a found candidate if its cue >= ADOPT [assumed]
    C_BROWSE=3.0, C_FRIEND=6.0, C_AI=0.5,    # time per look, slots [assumed]
    N_BROWSE=0.6, N_FRIEND=0.3, N_AI=0.2,    # cue noise (sd) [assumed]
    CAT_SD=0.4, CAT_TAU=0.3,     # category (patch) scent noise and softmax temperature [assumed]
    FR_DIST=1.0, FR_BIAS=0.3,    # friend's taste centre distance (1.0: partial overlap; was 1.5); pull toward their own region [assumed]
    BRIDGE=0.2, N_BRIDGE=8.0,    # friend's enthusiasm: + to experienced value of first uses [assumed]
    BETA=0.7,                    # AI bias weight (toward current taste or the mainstream) [assumed]
    POP_DIST=1.0,                # mainstream's taste centre distance from yours [assumed]
    SEARCH_EVERY=100.0,          # steady strategy: slots between searches [assumed]
    MAXLOOK=8.0,                 # looks per search before giving up [assumed]
    MAXTRIAL=3.0,                # B: committed trials open at once [assumed]
)
# "One step away" friend [assumed]: the friend overlaps with you on reasons and features (centre
# FR_DIST = 1.0 away) but recommends items offset from yours, about FR_STEP from your current
# taste (just past where present liking turns negative, l0 = 0 at d = 1.14), with weight FR_STEP_W
# on the distance from that step. FR_STEP_W = 0 with FR_DIST = 1.5 is the earlier friend, which
# results/hx_discovery.txt was run with; --friend compares the two. Kept out of P so the robustness
# sweep's draws (over P's keys) are unchanged; held fixed in sweeps.
FR_STEP, FR_STEP_W = 1.5, 0.5
THETA = 0.3                      # LIKED threshold (rested liking), a measurement choice [assumed]
TRAVEL = 1.0                     # multiplies every channel's look cost (experiment variable)
SESSION = "first" if "--first-find" in sys.argv else "full"   # "full": every look of a session; "first": stop at the first adoption
FAM, NPATCH, NPER = 3, 12, 5
CHANNELS = ["browse", "friend", "ai_narrow", "ai_pop", "ai_scout"]


def phi(K, gap):
    """Closed-form steady h*m seen at a use when used every `gap` slots (hx_acquired_taste.steady)."""
    _, _, a, d = AT.params(K)
    er, ee = np.exp(-P["RHO"] * gap), np.exp(-P["EPS"] * gap)
    h = (1 - er) / (1 - (1 - a) * er)
    m = (1 - ee) / (1 - (1 - d) * ee)
    return h * (1 - a) * m * (1 - d)


def world(seed):
    """Draw familiar sources, patches and candidates, and every channel's fixed opinions."""
    r = np.random.default_rng(5000 + seed)
    nc = NPATCH * NPER
    ang = r.uniform(0, 2 * np.pi, NPATCH)
    rad = r.uniform(P["R_MIN"], P["R_MAX"], NPATCH)
    centre = np.c_[rad * np.cos(ang), rad * np.sin(ang)]
    patch = np.repeat(np.arange(NPATCH), NPER)
    pos = centre[patch] + r.normal(0, P["PATCH_SD"], (nc, 2))
    Kp = P["CAND_K"] * np.exp(r.uniform(-1.2, 1.2, NPATCH))
    Kc = Kp[patch] * np.exp(r.uniform(-0.3, 0.3, nc))
    dist = np.hypot(*pos.T)
    l0c = P["L_NEAR"] - P["SLOPE"] * dist + r.normal(0, P["L_SD"], nc)
    U = l0c + np.array([AT.params(k)[0] * phi(k, P["GAP"]) for k in Kc])
    Kf = P["FAM_K"] * np.exp(r.uniform(-0.5, 0.5, FAM))
    l0f = P["FAM_L0"] * r.uniform(0.5, 1.5, FAM)
    fa = r.uniform(0, 2 * np.pi)
    fpos = P["FR_DIST"] * np.array([np.cos(fa), np.sin(fa)])
    pa = r.uniform(0, 2 * np.pi)
    ppos = P["POP_DIST"] * np.array([np.cos(pa), np.sin(pa)])
    pop_like = P["L_NEAR"] - P["SLOPE"] * np.hypot(*(pos - ppos).T)
    return dict(K=np.r_[Kf, Kc], l0=np.r_[l0f, l0c], U=U, patch=patch, dist=dist,
                cat=np.array([U[patch == p].mean() for p in range(NPATCH)]) + r.normal(0, P["CAT_SD"], NPATCH),
                friend=U + r.normal(0, P["N_FRIEND"], nc), fdist=np.hypot(*(pos - fpos).T),
                ai=r.normal(0, P["N_AI"], nc), pop=pop_like)


def look(w, chan, und, rng, beta):
    """One look through a channel among undiscovered candidate indices `und` (candidate-local).
    Returns (candidate, cue)."""
    U, l0c = w["U"], w["l0"][FAM:]
    if chan == "browse":
        ps = np.unique(w["patch"][und])
        z = w["cat"][ps] / P["CAT_TAU"]
        pr = np.exp(z - z.max())
        p = rng.choice(ps, p=pr / pr.sum())
        j = rng.choice(und[w["patch"][und] == p])
        return j, U[j] + rng.normal(0, P["N_BROWSE"])
    if chan == "friend":
        sc = (w["friend"][und] - P["FR_BIAS"] * w["fdist"][und]
              - FR_STEP_W * np.abs(w["dist"][und] - FR_STEP))
        j = und[np.argmax(sc)]
        return j, w["friend"][j]
    if chan in ("ai_narrow", "ai_pop", "ai_scout"):
        b = 0.0 if chan == "ai_scout" else beta
        other = l0c if chan == "ai_narrow" else w["pop"]
        sc = (1 - b) * U[und] + b * other[und] + w["ai"][und]
        k = np.argmax(sc)
        return und[k], sc[k]
    raise ValueError(chan)


def run(policy, chan="browse", strat="steady", seed=0, full=False, beta=None, travel=None):
    beta = P["BETA"] if beta is None else beta
    travel = TRAVEL if travel is None else travel
    w = world(seed)
    K, l0 = w["K"], w["l0"]
    n = len(K)
    nc = n - FAM
    par = np.array([AT.params(k) for k in K])
    A, sig, a, d = par.T
    S = np.r_[np.full(FAM, 30.0), np.zeros(nc)]
    h, m = np.ones(n), np.ones(n)
    rng = np.random.default_rng(seed)
    H = int(P["H"])
    ntry, gap = max(1, int(round(P["N_TRY"]))), max(1, int(round(P["GAP"])))
    maxlook, maxtrial = max(1, int(round(P["MAXLOOK"]))), max(1, int(round(P["MAXTRIAL"])))
    nbridge = int(round(P["N_BRIDGE"]))
    cost = dict(browse=P["C_BROWSE"], friend=P["C_FRIEND"]).get(chan, P["C_AI"]) * travel
    rh, rm = np.exp(-P["RHO"]), np.exp(-P["EPS"])
    lf = 1 - P["FORGET"]

    known = np.r_[np.ones(FAM, bool), np.zeros(nc, bool)]     # discovered and adopted
    seen = np.zeros(nc, bool)                                 # looked at (adopted or passed over)
    bridged = np.zeros(n, bool)
    uses = np.zeros(n, int)
    tries = np.zeros(n, int)
    last = np.full(n, -10 ** 6)
    trial_open = np.zeros(n, bool)
    queue = []                                                # B: adopted, waiting for a trial slot
    sample = list(range(FAM))                                 # A and B: sample each familiar once
    late_use = np.zeros(n, int)
    vals = np.zeros(H)
    looks = adopted_n = 0
    pend = 0                                                  # search slots still to spend
    next_search = 0.0
    every = P["SEARCH_EVERY"]

    def adopt(j):
        nonlocal adopted_n
        i = FAM + j
        known[i] = True
        adopted_n += 1
        bridged[i] = chan == "friend"
        if policy == "B":
            queue.append(i)
        else:
            sample.append(i)

    if chan == "known":
        for j in range(nc):
            seen[j] = True
            if w["U"][j] >= P["ADOPT"]:
                adopt(j)

    def predict():
        v = l0 + A * (1 - np.exp(-(S + 1) / sig)) * h * (1 - a) * m * (1 - d)
        return v + P["BRIDGE"] * (bridged & (uses < nbridge))

    cur, E = -1, None
    chk = []
    t0chk = H - H // 3
    for t in range(H):
        if policy == "B":
            while queue and trial_open.sum() < maxtrial:
                trial_open[queue.pop(0)] = True
        # ---- decide whether to search
        if pend == 0 and chan != "known" and not seen.all() and t >= len(range(FAM)):
            go = False
            if policy == "B" and (trial_open.sum() >= maxtrial or queue):
                go = False
            elif strat == "steady":
                go = t >= next_search
            elif strat == "front":
                go = t < H / 4 and t >= next_search
            elif strat == "mvt":
                pred = predict()
                go = E is not None and not (known & ~trial_open & (pred >= E)).any() and not sample
            if go:
                c = 0.0
                for _ in range(maxlook):
                    und = np.where(~seen)[0]
                    if not len(und):
                        break
                    j, cue = look(w, chan, und, rng, beta)
                    seen[j] = True
                    looks += 1
                    c += cost
                    if cue >= P["ADOPT"]:
                        adopt(j)
                        if SESSION == "first":
                            break
                pend = int(np.floor(c)) + (rng.random() < c - np.floor(c))
                next_search = t + (every / 4 if strat == "front" else every)
        # ---- spend the slot
        if pend > 0:
            pend -= 1
            v, i = 0.0, -1
        else:
            if sample:
                i = sample.pop(0)
            else:
                due = np.where(trial_open & (t - last >= gap))[0]
                if len(due):
                    i = due[np.argmin(last[due])]
                else:
                    pred = predict()
                    ok = known & ~trial_open
                    if cur >= 0 and ok[cur] and pred[cur] >= E:
                        i = cur
                    else:
                        good = ok & (pred >= E)
                        pool = good if good.any() else ok
                        i = int(np.argmax(np.where(pool, pred, -np.inf)))
            S[i] += 1
            h[i] *= 1 - a[i]
            m[i] *= 1 - d[i]
            v = l0[i] + A[i] * (1 - np.exp(-S[i] / sig[i])) * h[i] * m[i]
            if bridged[i] and uses[i] < nbridge:
                v += P["BRIDGE"]
            if i != cur:
                v -= P["SW"]
            uses[i] += 1
            tries[i] += 1
            last[i] = t
            if trial_open[i] and tries[i] >= ntry:
                trial_open[i] = False
            if t >= 0.75 * H:
                late_use[i] += 1
        vals[t] = v
        E = v if E is None else (E + (v - E) / (t + 1) if t < FAM else E + P["EMA"] * (v - E))
        cur = i
        rec = np.ones(n, bool)
        if i >= 0:
            rec[i] = False
        h[rec] = 1 - (1 - h[rec]) * rh
        m[rec] = 1 - (1 - m[rec]) * rm
        S[rec] *= lf
        if t >= t0chk and (t - t0chk) % 50 == 0:
            chk.append(l0 + A * (1 - np.exp(-S / sig)) * m)
    rested = np.array(chk).min(0)
    cand = np.r_[np.zeros(FAM, bool), np.ones(nc, bool)]
    liked = cand & known & (rested >= THETA)
    neg = cand & (l0 < 0)
    fresh = l0 + A * (1 - np.exp(-S / sig))
    U = np.r_[np.full(FAM, np.nan), w["U"]]
    acquirable = neg & (U >= THETA)
    out = dict(liked=liked.sum(), acq=(liked & neg).sum(), easy=(liked & ~neg).sum(),
               old=(neg & (fresh > 0) & (late_use > 0)).sum(),
               adopted=adopted_n, found_acq=(known & acquirable).sum(), n_acq=acquirable.sum(),
               pl=vals.mean(), late=vals[-H // 3:].mean(), search=np.mean(vals == 0) if chan != "known" else 0.0,
               looks=looks, E=E)
    if full:
        out.update(w=w, rested=rested, known=known, U=U, l0=l0)
    return out


KEYS_OUT = ("liked", "acq", "easy", "old", "adopted", "found_acq", "n_acq", "pl", "late", "search", "looks")
_CACHE = {}


def runs(policy, seeds, **kw):
    """Per-seed results, cached (only valid while P, THETA and TRAVEL are unchanged)."""
    key = (policy, seeds, tuple(sorted(kw.items())), tuple(P.values()), THETA, TRAVEL, FR_STEP, FR_STEP_W, SESSION)
    if key not in _CACHE:
        _CACHE[key] = [run(policy, seed=sd, **kw) for sd in range(seeds)]
    return _CACHE[key]


def avg(policy, seeds, **kw):
    rs = runs(policy, seeds, **kw)
    return {k: np.mean([r[k] for r in rs]) for k in KEYS_OUT}


def pair(pa, kwa, pb, kwb, key, seeds):
    """Paired difference (b - a) over common seeds, in hx_stats.paired's format."""
    ra, rb = runs(pa, seeds, **kwa), runs(pb, seeds, **kwb)
    return ST.paired(lambda sd: ra[sd][key], lambda sd: rb[sd][key], seeds)


def fmt(r):
    return (f"liked {r['liked']:5.2f} (acquired {r['acq']:5.2f}, easy {r['easy']:5.2f}) | old acq {r['old']:4.2f} | "
            f"adopted {r['adopted']:5.2f}, acquirable found {r['found_acq']:5.2f}/{r['n_acq']:.2f} | "
            f"pleasure {r['pl']:+.3f} late {r['late']:+.3f} | search {r['search']:4.0%}")


SEEDS = 20
KEYS = [k for k in P if k not in ("RHO", "EPS", "FORGET")] + ["RHO", "EPS"]


def m1(pol, key, n=4, **kw):
    return np.mean([run(pol, seed=sd, **kw)[key] for sd in range(n)])


def lead(key, **kw):
    return m1("B", key, **kw) - m1("A", key, **kw)


def with_p(fn, **over):
    """Evaluate fn() with some entries of P temporarily changed."""
    def g():
        old = {k: P[k] for k in over}
        P.update(over)
        try:
            return fn()
        finally:
            P.update(old)
    return g


def scaled(k, x, fn):
    """Evaluate fn() with P[k] multiplied by x (keeps a redrawn world's scale)."""
    def g():
        old = P[k]
        P[k] = old * x
        try:
            return fn()
        finally:
            P[k] = old
    return g


TESTS = [
    ("B acquires more than A (browse, LIKED)", lambda: lead("acq")),
    ("B acquires more than A (browse, old metric)", lambda: lead("old")),
    ("B long-run pleasure > A (browse)", lambda: lead("late")),
    ("discovery costs (browse vs known) cut B's acquired", lambda: m1("B", "acq", chan="known") - m1("B", "acq")),
    ("discovery costs (browse vs known) shrink B's acq lead", lambda: lead("acq", chan="known") - lead("acq")),
    ("costlier looks (TRAVEL 4 vs 1) narrow B's late lead", lambda: lead("late") - lead("late", travel=4.0)),
    ("B: front-loaded search acquires more than steady", lambda: m1("B", "acq", strat="front") - m1("B", "acq")),
    ("B: MVT-style search acquires fewer than steady", lambda: m1("B", "acq") - m1("B", "acq", strat="mvt")),
    ("B: browse acquires more than friend", lambda: m1("B", "acq") - m1("B", "acq", chan="friend")),
    ("B: browse acquires more than ai_scout", lambda: m1("B", "acq") - m1("B", "acq", chan="ai_scout")),
    ("B: friend acquires more than ai_scout", lambda: m1("B", "acq", chan="friend") - m1("B", "acq", chan="ai_scout")),
    ("B: narrowing AI acquires fewer than ai_scout", lambda: m1("B", "acq", chan="ai_scout") - m1("B", "acq", chan="ai_narrow")),
    ("A: narrowing AI acquires fewer than ai_scout", lambda: m1("A", "acq", chan="ai_scout") - m1("A", "acq", chan="ai_narrow")),
    ("B: narrowing AI acquires fewer than browse", lambda: m1("B", "acq") - m1("B", "acq", chan="ai_narrow")),
    ("B: narrowing AI acquires fewer than mainstream AI", lambda: m1("B", "acq", chan="ai_pop") - m1("B", "acq", chan="ai_narrow")),
    ("B: narrowing AI finds more easy tastes than ai_scout", lambda: m1("B", "easy", chan="ai_narrow") - m1("B", "easy", chan="ai_scout")),
    ("B: narrowing AI raises late pleasure vs ai_scout", lambda: m1("B", "late", chan="ai_narrow") - m1("B", "late", chan="ai_scout")),
    ("A: friend's bridge raises acquired (vs no bridge)", lambda: m1("A", "acq", chan="friend")
     - with_p(lambda: m1("A", "acq", chan="friend"), BRIDGE=0.0)()),
    ("scarce search (x3 gap), B: browse acquires > ai_scout", scaled("SEARCH_EVERY", 3.0, lambda: m1("B", "acq")
                                                                    - m1("B", "acq", chan="ai_scout"))),
    ("forgetting 0.002: B acquires more than A (LIKED)", with_p(lambda: lead("acq"), FORGET=0.002)),
]


def friend_report():
    """--friend: the "one step away" friend against the earlier friend; friend rows only."""
    global FR_STEP_W
    print(__doc__.split("\n")[0])
    print(f"--friend: friend channel only. One-step friend: FR_DIST={P['FR_DIST']:g}, recommends near "
          f"FR_STEP={FR_STEP:g} from your taste (weight FR_STEP_W={FR_STEP_W:g}). Earlier friend: FR_DIST=1.5, "
          f"FR_STEP_W=0. {SEEDS} seeds; steady search, TRAVEL=1.")
    new_w, new_d = FR_STEP_W, P["FR_DIST"]
    for lab, fd, fw in [("earlier friend (far, own region)", 1.5, 0.0), ("one-step friend (new default)", new_d, new_w)]:
        P["FR_DIST"], FR_STEP_W = fd, fw
        print(f"\n  {lab}")
        for pol in "AB":
            r = avg(pol, SEEDS, chan="friend")
            print(f"    friend {pol}  " + fmt(r))
        k = dict(chan="friend")
        print("    B - A acquired: " + ST.fmt_paired(pair("A", k, "B", k, "acq", SEEDS)) +
              "; late pleasure: " + ST.fmt_paired(pair("A", k, "B", k, "late", SEEDS)))
        for pol in "AB":
            print(f"    {pol}: friend - ai_scout acquired: " +
                  ST.fmt_paired(pair(pol, dict(chan="ai_scout"), pol, k, "acq", SEEDS)) +
                  "; friend - browse acquired: " + ST.fmt_paired(pair(pol, dict(chan="browse"), pol, k, "acq", SEEDS)))
        old_b = P["BRIDGE"]
        for br in [0.0, 0.2, 0.8]:
            P["BRIDGE"] = br
            ra, rb = avg("A", SEEDS, chan="friend"), avg("B", SEEDS, chan="friend")
            print(f"    BRIDGE {br:.1f}: A acquired {ra['acq']:.2f} late {ra['late']:+.3f} | "
                  f"B acquired {rb['acq']:.2f} late {rb['late']:+.3f}")
        P["BRIDGE"] = old_b
    P["FR_DIST"], FR_STEP_W = new_d, new_w
    print("\n  Robustness, one-step friend: invented parameters (P) redrawn within 3x, 4 seeds per world; "
          "FR_STEP and FR_STEP_W held fixed")
    tests = [t for t in TESTS if "friend" in t[0]]
    for i, (name, f) in enumerate(tests):
        r = ST.sweep(P, f, KEYS, draws=40, seed=100 + i)
        v = r["vals"]
        print(f"   {name:56s} median {r['median']:+.3f}, middle half {r['q1']:+.3f} to {r['q3']:+.3f}, "
              f"holds (>0) in {100 * r['pos']:.0f}% of {r['n']} worlds, ties (=0) {100 * np.mean(v == 0):.0f}%", flush=True)


def sessions_report(seeds=100):
    """--sessions: full sessions (default) against stopping at the first adoption, at 100 seeds, for finding 18."""
    global SESSION
    print(__doc__.split("\n")[0])
    print(f"--sessions: search sessions of MAXLOOK={P['MAXLOOK']:g} looks, run in full (default since Dec 2026) or "
          f"stopped at the first adoption (the earlier rule). {seeds} seeds; steady search, TRAVEL=1.")
    keep = SESSION
    for ses in ("first", "full"):
        SESSION = ses
        print(f"\n  sessions: {ses}")
        for chan in CHANNELS:
            for pol in "AB":
                r = avg(pol, seeds, chan=chan)
                print(f"    {chan:9s} {pol}  " + fmt(r) + f" | looks {r['looks']:4.1f}")
        for pol in "AB":
            for a, b, lab in [("ai_scout", "browse", "browse - ai_scout"), ("ai_narrow", "ai_scout", "ai_scout - ai_narrow"),
                              ("ai_narrow", "browse", "browse - ai_narrow"), ("ai_scout", "friend", "friend - ai_scout"),
                              ("friend", "browse", "browse - friend")]:
                print(f"    {pol}: {lab:21s} acquired " + ST.fmt_paired(pair(pol, dict(chan=a), pol, dict(chan=b), "acq", seeds))
                      + "; late pleasure " + ST.fmt_paired(pair(pol, dict(chan=a), pol, dict(chan=b), "late", seeds)))
        k = dict(chan="browse")
        print("    B - A (browse) acquired: " + ST.fmt_paired(pair("A", k, "B", k, "acq", seeds)))
        print("    B: steady - mvt (browse) acquired: " + ST.fmt_paired(pair("B", dict(strat="mvt"), "B", {}, "acq", seeds)))
        print("    B: front - steady (browse) acquired: " + ST.fmt_paired(pair("B", {}, "B", dict(strat="front"), "acq", seeds)))
    SESSION = keep
    print("\n  Robustness, full sessions: the channel tests, invented parameters (P) redrawn within 3x, 4 seeds per world")
    for i, (name, f) in enumerate(TESTS):
        if not any(c in name for c in ("ai_scout", "friend", "mvt", "front")):
            continue
        r = ST.sweep(P, f, KEYS, draws=40, seed=i)
        v = r["vals"]
        print(f"   {name:56s} median {r['median']:+.3f}, middle half {r['q1']:+.3f} to {r['q3']:+.3f}, "
              f"holds (>0) in {100 * r['pos']:.0f}% of {r['n']} worlds, ties (=0) {100 * np.mean(v == 0):.0f}%", flush=True)


if __name__ == "__main__" and "--sessions" in sys.argv:
    sessions_report()
    sys.exit()

if __name__ == "__main__" and "--friend" in sys.argv:
    friend_report()
    sys.exit()

if __name__ == "__main__":
    print(__doc__.split("\n")[0])
    print(f"Acquired-taste fit reused: A1={AT.A1:.2f} s1={AT.S1:.2f} a0={AT.A0:.3f}")
    print("Invented parameters:", ", ".join(f"{k}={v:g}" for k, v in P.items()), f"THETA={THETA}")
    print(f"World: {FAM} familiar sources, {NPATCH} patches x {NPER} candidates; {SEEDS} seeds (each redraws the world)")
    print(f"Search sessions: {SESSION} ({'every look of a session' if SESSION == 'full' else 'stop at the first adoption'})")
    ws = [world(sd) for sd in range(SEEDS)]
    l0s = np.concatenate([x["l0"][FAM:] for x in ws])
    Us = np.concatenate([x["U"] for x in ws])
    nc = NPATCH * NPER
    print(f"  per world: easy (l0>=0) {np.mean(l0s >= 0) * nc:.1f}, acquirable (l0<0, U>={THETA}) "
          f"{np.mean((l0s < 0) & (Us >= THETA)) * nc:.1f}, never liked (U<{THETA}) {np.mean(Us < THETA) * nc:.1f} of {nc}")
    print("  LIKED = rested liking >= THETA at every checkpoint of the last third (acquired: l0<0; easy: l0>=0);")
    print("  'old acq' = hx_foraging's metric (l0<0, fresh liking > 0 at the end, used in the last quarter)")

    print("\n1. Channels x policies, steady search (one search per %g slots), TRAVEL=1; means over seeds" % P["SEARCH_EVERY"])
    for chan in ["known"] + CHANNELS:
        for pol in "AB":
            print(f"  {chan:9s} {pol}  " + fmt(avg(pol, SEEDS, chan=chan)))
    for chan in ["known"] + CHANNELS:
        k = dict(chan=chan)
        print(f"  B - A, {chan:9s} acquired: " + ST.fmt_paired(pair("A", k, "B", k, "acq", SEEDS)) +
              "; late pleasure: " + ST.fmt_paired(pair("A", k, "B", k, "late", SEEDS)))

    print("\n1b. Search effort: slots between searches. B (A in brackets): acquired tastes, and acquired per 100 search slots")
    print("   every | " + " | ".join(f"{c:>20s}" for c in CHANNELS))
    old = P["SEARCH_EVERY"]
    for ev in [50.0, 100.0, 300.0]:
        P["SEARCH_EVERY"] = ev
        cells = []
        for c in CHANNELS:
            rb, ra = avg("B", SEEDS, chan=c), avg("A", SEEDS, chan=c)
            per = 100 * rb["acq"] / max(rb["search"] * P["H"], 1e-9)
            cells.append(f"{rb['acq']:5.2f} ({ra['acq']:4.2f}) {per:5.1f}/100")
        print(f"   {ev:5.0f} | " + " | ".join(f"{x:>20s}" for x in cells))
    P["SEARCH_EVERY"] = old

    print("\n2. Discovery cost: each look's time x TRAVEL (same looks, more dead time)")
    print("   strategy chan    TRAVEL | A: acq liked  old  late  search | B: acq liked  old  late  search | B-A acq  B-A late")
    for strat in ["steady", "front"]:
        for chan in ["browse", "friend"]:
            for tr in [0.0, 1.0, 2.0, 4.0, 8.0]:
                ra, rb = avg("A", SEEDS, chan=chan, travel=tr, strat=strat), avg("B", SEEDS, chan=chan, travel=tr, strat=strat)
                print(f"   {strat:6s}  {chan:6s}  {tr:4.1f}  | {ra['acq']:5.2f} {ra['liked']:5.2f} {ra['old']:4.2f} {ra['late']:+.3f} "
                      f"{ra['search']:4.0%} | {rb['acq']:5.2f} {rb['liked']:5.2f} {rb['old']:4.2f} {rb['late']:+.3f} "
                      f"{rb['search']:4.0%} | {rb['acq'] - ra['acq']:+6.2f}  {rb['late'] - ra['late']:+.3f}")
    rk = {p: avg(p, SEEDS, chan="known") for p in "AB"}
    print(f"   known (free, exact cues): B-A acquired {rk['B']['acq'] - rk['A']['acq']:+.2f}, B-A late {rk['B']['late'] - rk['A']['late']:+.3f}")

    print("\n3. Search strategies (browse): when to search")
    for tr in [1.0, 4.0]:
        for strat in ["steady", "front", "mvt"]:
            for pol in "AB":
                r = avg(pol, SEEDS, chan="browse", strat=strat, travel=tr)
                print(f"  TRAVEL {tr:3.1f} {strat:6s} {pol}  " + fmt(r) + f" | looks {r['looks']:4.1f}")

    print("\n4. AI bias BETA: narrowing (toward current taste) vs mainstream (toward the population mean)")
    print("   BETA | ai_narrow A: acq easy  late  | ai_narrow B: acq easy  late  | ai_pop B: acq easy  late")
    for b in [0.0, 0.3, 0.5, 0.7, 0.9]:
        na, nb, pb = (avg(p, SEEDS, chan=c, beta=b) for p, c in [("A", "ai_narrow"), ("B", "ai_narrow"), ("B", "ai_pop")])
        print(f"   {b:.1f}  |   {na['acq']:5.2f} {na['easy']:5.2f} {na['late']:+.3f}  |   {nb['acq']:5.2f} {nb['easy']:5.2f} "
              f"{nb['late']:+.3f}  |  {pb['acq']:5.2f} {pb['easy']:5.2f} {pb['late']:+.3f}")
    for pol in "AB":
        for key, lab in [("acq", "acquired"), ("easy", "easy"), ("late", "late pleasure")]:
            print(f"  {pol}: ai_narrow - ai_scout, {lab:13s}: " +
                  ST.fmt_paired(pair(pol, dict(chan="ai_scout"), pol, dict(chan="ai_narrow"), key, SEEDS)))

    print("\n5. Friend's bridge (BRIDGE added to the first N_BRIDGE uses), friend channel")
    old = P["BRIDGE"]
    for br in [0.0, 0.1, 0.2, 0.4, 0.8]:
        P["BRIDGE"] = br
        ra, rb = avg("A", SEEDS, chan="friend"), avg("B", SEEDS, chan="friend")
        print(f"  BRIDGE {br:.1f}: A acquired {ra['acq']:.2f} old {ra['old']:.2f} late {ra['late']:+.3f} | "
              f"B acquired {rb['acq']:.2f} late {rb['late']:+.3f}")
    P["BRIDGE"] = old

    print("\n6. Measurement: LIKED threshold THETA and forgetting, browse, steady. acquired (old metric) for A / B")
    for fg in [0.0, 0.002]:
        P["FORGET"] = fg
        for th in [0.1, 0.3, 0.6, 1.0]:
            THETA = th
            ra, rb = avg("A", SEEDS), avg("B", SEEDS)
            print(f"  FORGET {fg:.3f} THETA {th:.1f}: A {ra['acq']:5.2f} ({ra['old']:.2f}) | B {rb['acq']:5.2f} ({rb['old']:.2f})")
        THETA = 0.3
    P["FORGET"] = 0.0
    for strat in ["steady", "front"]:
        rb = avg("B", SEEDS, strat=strat)
        print(f"  {strat}: B acquired by LIKED {rb['acq']:.2f} vs old metric {rb['old']:.2f} (the old metric needs late use)")

    print("\n7. Robustness: invented parameters redrawn log-uniformly within 3x (hx_stats.sweep);"
          " effect per world = mean over 4 seeds; THETA, FORGET=0 and the acquired-taste fit held fixed")
    print("   Redrawn:", ", ".join(KEYS))
    for i, (name, f) in enumerate(TESTS):
        r = ST.sweep(P, f, KEYS, draws=40, seed=i)
        v = r["vals"]
        print(f"   {name:56s} median {r['median']:+.3f}, middle half {r['q1']:+.3f} to {r['q3']:+.3f}, "
              f"holds (>0) in {100 * r['pos']:.0f}% of {r['n']} worlds, ties (=0) {100 * np.mean(v == 0):.0f}%", flush=True)
