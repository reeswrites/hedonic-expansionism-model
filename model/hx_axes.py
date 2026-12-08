"""Search along named axes: is "one axis per session" (Systematizing Art Exploration) a good way to find acquired tastes?

The method in the post "Systematizing Art Exploration" (reeswrites.com/posts/systematizing-art-exploration): pick a seed you already love,
hold ONE axis for the session (Audience, Mood/Aesthetic, Movement, Geography, Lineage, Form), find
3-4 neighbours along it, engage them blind, write notes. This script models that as *search*
(finding sources by moving through a style space) feeding a *foraging* layer (working the finds).
Reused, not rebuilt: the calibrated acquired-taste mechanism (hx_acquired_taste: A_K, sig_K, a_K,
d_K; via hx_discovery.phi for the spaced-use steady state), hx_discovery's slot loop conventions
(search slots are dead time and count in the habitat average E; switch cost SW; familiar sources;
LIKED and the old metric), the learning-forager result (hx_learning_forager: a forager that counts
growth returns on its own unless its prior is pessimistic) in reduced form, and hx_stats.
Everything new is [assumed] unless cited.

Style space [assumed]. Six coordinates, one per axis (audience cluster, mood, movement/scene,
geography, lineage, form). Current taste sits at the origin with FAM familiar sources.
Eventual liking U(x) (steady liking under spaced use) is
    U = U_BASE + U_HOME exp(-|x|^2 / 2 W_H^2) + sum of bumps + N(0, U_SD)
Bumps are regions of acquirable taste (a country's cinema, a form). Each world has DENS * 6 bumps;
each is either separable (a 1-D bump on one coordinate: anything with that geography, whatever
else it is) or, with probability COUPLE, coupled (a 2-D blob on a pair of coordinates: it pays
only in combination, e.g. this form *from* this place). Bump centres sit BUMP_RMIN..BUMP_RMAX from
home, height BUMP_H (x U(0.7, 1.3)), width BUMP_W. Coupled landscapes are where coordinate search
should stall (Wright 2015, coordinate descent; general knowledge, not fetched).
Initial liking falls with distance from current taste, mean  L_NEAR - SLOPE |x|  (as hx_discovery).
Scent [assumed]. Each axis a has a scent quality SC_a: how first-exposure liking tracks eventual
liking among the sources that axis leads to.  l0 = mean + L_SD (SC_a zU + sqrt(1-SC_a^2) e),
zU = (U - U_MID) / U_SPREAD, the source's eventual liking standardised (clipped at +-3). Negative SC = deception (Lehman & Stanley 2011): along that
axis the better a source will become, the worse it seems at first. DEC shifts every SC_a down.
Across places there is also built-in deception: bumps are far from home, so far sources start
disliked even when they will be loved (hx_discovery's finding). The growth U - l0 is clipped to
what the acquired-taste curve allows, and the source's complexity K is read off that curve, so
every source then follows hx_acquired_taste's dynamics exactly.
Axis moves from a seed at x [assumed]:
  Audience  small step on every coordinate (people-also-liked mixes everything), SC +0.6
  Mood      small step on the mood coordinate, SC +0.4
  Movement  half the time a peer (small step on the movement coordinate, SC +0.4), half the time
            what it reacted against (jump to the other side of the movement coordinate, SC -0.3)
  Geography heavy-tailed (Cauchy) step on the geography coordinate: the long jump, SC 0
  Lineage   mid-range step on the lineage coordinate along a strong link: the neighbour inherits
            LINK_LIN of the seed's eventual liking, SC -0.2 (influences are older, harder)
  Form      keep the form coordinate, move every other coordinate mid-range (same technique,
            any subject), link LINK_FORM, SC +0.2
  Levy      (policy, not an axis) isotropic direction, Pareto step length (tail LEVY_MU), SC 0.
Search policies (all: one session every SESSION_EVERY slots, NB probes per session, a seed drawn
at random among sources you currently love (rested liking >= LOVE); each probe costs C_LOOK dead
slots to find plus one engagement slot (a first use, experienced); every distinct axis used in a
session costs C_SETUP dead slots (getting into that mode of looking):
  fixed_<axis>  one axis per session, the same axis forever
  rotate        one axis per session, cycling through all six across sessions
  randmove      a random axis for every probe (same seed)
  levy          Levy jumps from the seed
  rec           recommender-like: seed = what you like most right now; preview REC_POOL small
                Audience-like candidates (C_REC each), engage the NB with the highest predicted
                first-exposure liking (l0 + N(0, N_REC))
  method        the post's full method: rotate + blind engagement of all NB neighbours + NOTE slots of
                notes per session + a return schedule (N_RET returns every GAP) for every find
Any policy can also be run with the return schedule (ret=True); method = rotate + notes + returns.
Foraging layer (all policies) [assumed, reduced form of hx_learning_forager's policy D]. Every
engaged source is known. Belief about a source's eventual liking after n uses:
    Uhat = w U + (1 - w)(v1 + G_PRIOR),  w = n / (n + N0)
(first impression plus an expected growth G_PRIOR, replaced by the truth as uses accumulate;
G_PRIOR = 0.3 is a fairly pessimistic prior, the case where the learning forager got stuck).
Each slot: scheduled returns that are due go first (oldest first); else a candidate rested GAP
slots with Uhat >= E + SW gets an anticipation return (oldest first; D's "count future growth");
else hx_foraging's leave rule on the true next value. No plain leave-rule-only forager is run.
Measures (hx_discovery): LIKED acquired = engaged sources with l0 < 0 whose rested liking stays
>= THETA at every checkpoint of the last third; old metric = l0 < 0, fresh liking > 0 at the end,
used in the last quarter; coverage = MAP-Elites-style count of style cells (6-D grid, side CELL)
holding a LIKED source (Mouret & Clune 2015); discovery cost = dead search slots + engagement
slots, per acquired taste; pleasure = mean value per slot (dead slots 0), late = last third.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hx_acquired_taste as AT  # noqa: E402  (calibrated acquired-taste curve)
import hx_discovery as HD  # noqa: E402  (phi: spaced-use steady state; THETA, FAM, familiar sources)
import hx_stats as ST  # noqa: E402

AXES = ["Audience", "Mood", "Movement", "Geography", "Lineage", "Form"]
D6 = 6
P = dict(
    H=3000.0, EMA=0.02, SW=0.10, GAP=4.0,          # hx_discovery / hx_foraging [assumed]
    FAM_L0=0.3, FAM_K=0.5,                          # familiar sources (hx_discovery) [assumed]
    U_BASE=-0.3, U_HOME=0.8, W_H=0.8, U_SD=0.3,     # eventual-liking landscape [assumed]
    DENS=1.0,                                       # bumps per axis (6 DENS bumps per world) [assumed]
    COUPLE=0.5,                                     # share of bumps that are coupled (2-D) [assumed]
    BUMP_H=1.6, BUMP_W=0.5, BUMP_RMIN=1.0, BUMP_RMAX=4.0,   # [assumed]
    L_NEAR=0.8, SLOPE=0.45, L_SD=0.4,               # first-exposure (baseline) liking [assumed]
    SC_AUD=0.6, SC_MOOD=0.4, SC_PEER=0.4, SC_REACT=-0.3, SC_GEO=0.0, SC_LIN=-0.2, SC_FORM=0.2,
    SC_LEVY=0.0,                                    # scent quality per move [assumed]
    STEP_AUD=0.25, STEP_MOOD=0.5, STEP_PEER=0.4, JUMP_REACT=1.5,   # step sizes [assumed]
    GEO_SCALE=0.7, LIN_STEP=1.2, FORM_STEP=0.45,     # [assumed]
    LINK_LIN=0.5, LINK_FORM=0.3,                    # share of the seed's eventual liking inherited [assumed]
    LEVY_R0=0.3, LEVY_MU=1.2,                       # Levy step: R0 * u^(-1/MU), capped at 8 [assumed]
    SESSION_EVERY=100.0, NB=4.0,                     # session cadence, neighbours per session (post: 3-4)
    C_LOOK=2.0, C_SETUP=2.0, NOTE=1.0,              # dead slots: per probe, per axis per session, notes [assumed]
    REC_POOL=16.0, C_REC=0.25, N_REC=0.2,           # recommender: preview pool, cost, cue noise [assumed]
    N_RET=4.0,                                      # return schedule: returns per find, every GAP [assumed]
    RET_TOP=0.0,                                    # 0: every find gets the schedule; k: only the session's top k by first impression [assumed]
    N0=3.0, G_PRIOR=0.3,                            # forager's belief: pseudo-uses, expected growth [assumed]
    LOVE=0.5,                                       # rested liking that makes a source a seed [assumed]
)
DEC = 0.0           # global scent shift (subtracted from every SC); experiment variable
U_MID, U_SPREAD = 0.3, 0.6   # typical centre and spread of eventual liking, to standardise it (measurement of the scent) [assumed]
THETA = HD.THETA    # LIKED threshold 0.3 (measurement choice, as hx_discovery)
CELL = 1.0          # MAP-Elites cell side (measurement choice) [assumed]
FAM = HD.FAM
NMAX = 1400
KGRID = np.logspace(-1, 2.5, 500)


def growth_curve():
    """Spaced-use growth G(K) = A_K phi_K(GAP), monotone in K (hx_acquired_taste via hx_discovery.phi)."""
    return np.array([AT.params(k)[0] * HD.phi(k, P["GAP"]) for k in KGRID])


def landscape(seed):
    r = np.random.default_rng(7000 + seed)
    nb = max(1, int(round(6 * P["DENS"])))
    cpl = r.random(nb) < P["COUPLE"]
    bumps = []
    for b in range(nb):
        rad = r.uniform(P["BUMP_RMIN"], P["BUMP_RMAX"])
        hgt = P["BUMP_H"] * r.uniform(0.7, 1.3)
        if cpl[b]:
            ax = r.choice(D6, 2, replace=False)
            ang = r.uniform(0, 2 * np.pi)
            c = rad * np.array([np.cos(ang), np.sin(ang)])
        else:
            ax = r.choice(D6, 1)
            c = np.array([rad * r.choice([-1, 1])])
        bumps.append((ax, c, hgt))
    return bumps


def u_land(x, bumps):
    u = P["U_BASE"] + P["U_HOME"] * np.exp(-x @ x / (2 * P["W_H"] ** 2))
    w2 = 2 * P["BUMP_W"] ** 2
    for ax, c, hgt in bumps:
        d = x[ax] - c
        u += hgt * np.exp(-(d @ d) / w2)
    return u


def scent(name):
    return float(np.clip(P[name] - DEC, -0.95, 0.95))


def move(kind, x, rng):
    """One probe from seed position x. Returns (new position, scent key, link)."""
    y = x.copy()
    if kind == 0:                                     # Audience
        y += rng.normal(0, P["STEP_AUD"], D6)
        return y, "SC_AUD", 0.0
    if kind == 1:                                     # Mood
        y[1] += rng.normal(0, P["STEP_MOOD"])
        return y, "SC_MOOD", 0.0
    if kind == 2:                                     # Movement: peer or reaction
        if rng.random() < 0.5:
            y[2] += rng.normal(0, P["STEP_PEER"])
            return y, "SC_PEER", 0.0
        s = np.sign(y[2]) if abs(y[2]) > 1e-9 else rng.choice([-1, 1])
        y[2] = -s * (abs(y[2]) * 0.5 + P["JUMP_REACT"] * rng.uniform(0.5, 1.5))
        return y, "SC_REACT", 0.0
    if kind == 3:                                     # Geography: Cauchy long jump
        y[3] += np.clip(P["GEO_SCALE"] * rng.standard_cauchy(), -8, 8)
        return y, "SC_GEO", 0.0
    if kind == 4:                                     # Lineage: mid-range along a strong link
        y[4] += rng.choice([-1, 1]) * P["LIN_STEP"] * rng.uniform(0.6, 1.4)
        return y, "SC_LIN", P["LINK_LIN"]
    if kind == 5:                                     # Form: keep form, move everything else
        mask = np.ones(D6, bool)
        mask[5] = False
        y[mask] += rng.normal(0, P["FORM_STEP"], D6 - 1)
        return y, "SC_FORM", P["LINK_FORM"]
    if kind == 6:                                     # Levy jump (policy)
        u = rng.normal(size=D6)
        u /= np.linalg.norm(u)
        r = min(P["LEVY_R0"] * (1 - rng.random()) ** (-1 / P["LEVY_MU"]), 8.0)
        return y + r * u, "SC_LEVY", 0.0
    raise ValueError(kind)


POLICIES = [f"fixed_{a}" for a in AXES] + ["rotate", "randmove", "levy", "rec", "method"]


def run(policy, seed=0, ret=None, full=False):
    """One life of H slots. ret: give every find a return schedule (default: only for 'method')."""
    ret = (policy == "method") if ret is None else ret
    bumps = landscape(seed)
    rng = np.random.default_rng(seed)
    Gc = growth_curve()
    H = int(P["H"])
    gap = max(1, int(round(P["GAP"])))
    nb = max(1, int(round(P["NB"])))
    nret = max(0, int(round(P["N_RET"])))
    every = P["SESSION_EVERY"]
    rh, rm = np.exp(-AT.RHO), np.exp(-AT.EPS)

    pos = np.zeros((NMAX, D6))
    U = np.zeros(NMAX); l0 = np.zeros(NMAX); A = np.zeros(NMAX); sig = np.ones(NMAX)
    a = np.zeros(NMAX); d = np.zeros(NMAX); S = np.zeros(NMAX)
    ha = np.ones(NMAX); ma = np.ones(NMAX); tl = np.full(NMAX, -10 ** 6)
    uses = np.zeros(NMAX, int); v1 = np.zeros(NMAX); axis_of = np.full(NMAX, -1)
    rets = np.zeros(NMAX, int); nxt = np.full(NMAX, 10 ** 9)
    late_use = np.zeros(NMAX, int)
    n = 0
    for f in range(FAM):                                   # familiar sources (hx_discovery)
        K = P["FAM_K"] * np.exp(rng.uniform(-0.5, 0.5))
        A[n], sig[n], a[n], d[n] = AT.params(K)
        l0[n] = P["FAM_L0"] * rng.uniform(0.5, 1.5)
        U[n] = l0[n] + A[n] * HD.phi(K, P["GAP"])
        S[n] = 30.0
        pos[n] = rng.normal(0, 0.2, D6)
        n += 1

    def hm(t, idx):
        k = np.maximum(t - tl[idx] - 1, 0)
        return 1 - (1 - ha[idx]) * rh ** k, 1 - (1 - ma[idx]) * rm ** k

    def rested(t, idx):
        _, m_ = hm(t, idx)
        return l0[idx] + A[idx] * (1 - np.exp(-S[idx] / sig[idx])) * m_

    def new_source(y, sc_key, link, seed_i, kind):
        nonlocal n
        s = scent(sc_key)
        zu = rng.normal()
        u = u_land(y, bumps)
        if link > 0:
            u = (1 - link) * u + link * U[seed_i]
        u += P["U_SD"] * zu
        mu = P["L_NEAR"] - P["SLOPE"] * np.sqrt(y @ y)
        zt = np.clip((u - U_MID) / U_SPREAD, -3, 3)     # the source's eventual liking, standardised
        lr = mu + P["L_SD"] * (s * zt + np.sqrt(1 - s * s) * rng.normal())
        g = np.clip(u - lr, Gc[0], Gc[-1])
        K = np.interp(g, Gc, KGRID)
        i = n
        n += 1
        pos[i] = y
        U[i], l0[i] = u, u - g
        A[i], sig[i], a[i], d[i] = AT.params(K)
        axis_of[i] = kind
        return i

    order = rng.permutation(6)
    fixed_ax = AXES.index(policy[6:]) if policy.startswith("fixed_") else None
    sess_k = 0
    actions = []
    sess_new = []
    sample = list(range(FAM))
    next_sess = float(FAM)
    E, cur = None, -1
    vals = np.zeros(H)
    chk = []
    t0chk = H - H // 3
    dead = eng = ret_slots = 0
    for t in range(H):
        # ---- start a search session
        if not actions and not sample and t >= next_sess and n + 2 * P["REC_POOL"] < NMAX:
            next_sess = t + every
            idx = np.arange(n)
            if policy == "rec":
                hh, mm = hm(t, idx)
                pv = l0[idx] + A[idx] * (1 - np.exp(-(S[idx] + 1) / sig[idx])) * hh * (1 - a[idx]) * mm * (1 - d[idx])
                seed_i = int(np.argmax(pv))
            else:
                loved = idx[rested(t, idx) >= P["LOVE"]]
                seed_i = int(rng.choice(loved)) if len(loved) else int(rng.integers(FAM))
            x = pos[seed_i]
            c = 0.0
            new = []
            if policy == "rec":
                pool = []
                for _ in range(int(round(P["REC_POOL"]))):
                    y, k, lk = move(0, x, rng)
                    pool.append(new_source(y, k, lk, seed_i, 0))
                cue = l0[pool] + rng.normal(0, P["N_REC"], len(pool))
                keep = [pool[j] for j in np.argsort(-cue)[:nb]]
                c += P["C_REC"] * len(pool) + P["C_SETUP"]
                new = keep                       # previewed-but-skipped sources stay unknown
            else:
                if policy == "rotate" or policy == "method":
                    kinds = [order[sess_k % 6]] * nb
                elif fixed_ax is not None:
                    kinds = [fixed_ax] * nb
                elif policy == "randmove":
                    kinds = list(rng.integers(0, 6, nb))
                elif policy == "levy":
                    kinds = [6] * nb
                else:
                    raise ValueError(policy)
                c += P["C_SETUP"] * len(set(kinds))
                for k in kinds:
                    y, sk, lk = move(k, x, rng)
                    new.append(new_source(y, sk, lk, seed_i, k))
                    c += P["C_LOOK"]
                if policy == "method":
                    c += P["NOTE"]
            sess_k += 1
            nd = int(np.floor(c)) + (rng.random() < c - np.floor(c))
            actions = [-1] * nd + [("eng", i) for i in new]
            sess_new = list(new)
        # ---- spend the slot
        forced = False
        if actions:
            act = actions.pop(0)
            if act == -1:
                i = -1
            else:
                i = act[1]
                forced = True
        elif sample:
            i = sample.pop(0)
        else:
            idx = np.arange(FAM, n)
            due = idx[(rets[idx] > 0) & (nxt[idx] <= t)]
            if len(due):
                i = int(due[np.argmin(nxt[due])])
                ret_slots += 1
            else:
                i = -2
                rest_ok = idx[(t - tl[idx]) >= gap]
                if len(rest_ok):
                    w = uses[rest_ok] / (uses[rest_ok] + P["N0"])
                    uh = w * U[rest_ok] + (1 - w) * (v1[rest_ok] + P["G_PRIOR"])
                    go = rest_ok[uh >= E + P["SW"]]
                    if len(go):
                        i = int(go[np.argmin(tl[go])])
                if i == -2:                                  # leave rule (hx_foraging A), true next value
                    allk = np.arange(n)
                    hh, mm = hm(t, allk)
                    pv = l0[:n] + A[:n] * (1 - np.exp(-(S[:n] + 1) / sig[:n])) * hh * (1 - a[:n]) * mm * (1 - d[:n])
                    if cur >= 0 and pv[cur] >= E:
                        i = cur
                    else:
                        good = pv >= E
                        i = int(np.argmax(np.where(good, pv, -np.inf))) if good.any() else int(np.argmax(pv))
        if i == -1:
            v = 0.0
            dead += 1
        else:
            hh, mm = hm(t, np.array([i]))
            S[i] += 1
            ha[i] = hh[0] * (1 - a[i])
            ma[i] = mm[0] * (1 - d[i])
            v = l0[i] + A[i] * (1 - np.exp(-S[i] / sig[i])) * ha[i] * ma[i]
            if uses[i] == 0 and i >= FAM:
                v1[i] = v
                eng += 1
                if ret and nret > 0:
                    rets[i] = nret + 1          # the engagement itself is decremented below
                    k_top = int(round(P["RET_TOP"]))
                    if k_top > 0 and i == sess_new[-1]:   # session done: keep the schedule only for the top k first impressions
                        keep = set(sorted(sess_new, key=lambda j: -v1[j])[:k_top])
                        for j in sess_new:
                            if j not in keep:
                                rets[j] = 0
                                nxt[j] = 10 ** 9
            if rets[i] > 0:
                rets[i] -= 1
                nxt[i] = t + gap if rets[i] > 0 else 10 ** 9
            if i != cur:
                v -= P["SW"]
            uses[i] += 1
            tl[i] = t
            if t >= 0.75 * H:
                late_use[i] += 1
        vals[t] = v
        E = v if E is None else (E + (v - E) / (t + 1) if t < FAM else E + P["EMA"] * (v - E))
        cur = i if i >= 0 else cur
        if i == -1:
            cur = -1
        if t >= t0chk and (t - t0chk) % 50 == 0:
            chk.append(rested(t, np.arange(n)))
    rest_min = np.array([np.r_[c, np.full(n - len(c), -np.inf)] for c in chk]).min(0)  # found late: not sustained
    cand = np.arange(n) >= FAM
    eng_m = cand & (uses[:n] > 0)
    neg = l0[:n] < 0
    liked = eng_m & (rest_min >= THETA)
    acq = liked & neg
    fresh = l0[:n] + A[:n] * (1 - np.exp(-S[:n] / sig[:n]))
    cells = {tuple(np.floor(p / CELL).astype(int)) for p in pos[:n][liked]}
    cells_acq = {tuple(np.floor(p / CELL).astype(int)) for p in pos[:n][acq]}
    acquirable = eng_m & neg & (l0[:n] + A[:n] >= THETA)   # could reach THETA rested with enough use
    out = dict(acq=acq.sum(), liked=liked.sum(), easy=(liked & ~neg).sum(), old=(eng_m & neg & (fresh > 0) & (late_use[:n] > 0)).sum(),
               cov=len(cells), cov_acq=len(cells_acq), found=acquirable.sum(), eng=eng,
               dead=dead / H, cost=(dead + eng) / max(acq.sum(), 0.5), ret_slots=ret_slots / H,
               pl=vals.mean(), late=vals[-H // 3:].mean(),
               dist=np.mean(np.linalg.norm(pos[:n][acq], axis=1)) if acq.any() else np.nan)
    if full:
        m = eng_m
        out.update(axis=axis_of[:n][m], v1=v1[:n][m], U=U[:n][m], l0=l0[:n][m])
    return out


KEYS_OUT = ("acq", "liked", "easy", "old", "cov", "cov_acq", "found", "eng", "dead", "cost", "ret_slots", "pl", "late")
_CACHE = {}


def runs(policy, seeds, **kw):
    key = (policy, seeds, tuple(sorted(kw.items())), tuple(P.values()), DEC)
    if key not in _CACHE:
        _CACHE[key] = [run(policy, seed=s, **kw) for s in range(seeds)]
    return _CACHE[key]


def avg(policy, seeds, **kw):
    if policy == "fixed_avg":
        rs = [avg(f"fixed_{a}", seeds, **kw) for a in AXES]
        return {k: np.mean([r[k] for r in rs]) for k in KEYS_OUT}
    rs = runs(policy, seeds, **kw)
    return {k: np.mean([r[k] for r in rs]) for k in KEYS_OUT}


def per_seed(policy, seeds, key, **kw):
    if policy == "fixed_avg":
        return np.mean([per_seed(f"fixed_{a}", seeds, key, **kw) for a in AXES], axis=0)
    return np.array([r[key] for r in runs(policy, seeds, **kw)])


def pair(pa, kwa, pb, kwb, key, seeds):
    da, db = per_seed(pa, seeds, key, **kwa), per_seed(pb, seeds, key, **kwb)
    return ST.paired(lambda s: da[s], lambda s: db[s], seeds)


def fmt(r):
    return (f"acq {r['acq']:5.2f} (old {r['old']:5.2f}) easy {r['easy']:5.2f} | cover {r['cov']:5.1f} (acq {r['cov_acq']:4.1f}) | "
            f"found {r['found']:5.1f}/{r['eng']:4.0f} | dead {r['dead']:4.0%} ret {r['ret_slots']:4.0%} cost/acq {r['cost']:6.1f} | "
            f"pl {r['pl']:+.3f} late {r['late']:+.3f}")


def with_p(fn, **over):
    def g():
        old = {k: P[k] for k in over}
        P.update(over)
        try:
            return fn()
        finally:
            P.update(old)
    return g


def with_dec(fn, dv):
    def g():
        global DEC
        old = DEC
        DEC = dv
        try:
            return fn()
        finally:
            DEC = old
    return g


NS = 4  # seeds per robustness world


def m1(pol, key, **kw):
    return float(np.mean(per_seed(pol, NS, key, **kw)))


def best_fixed(key, **kw):
    return max(m1(f"fixed_{a}", key, **kw) for a in AXES)


def axis_gap(dens):
    """Long-jump axes (Geography, Lineage, Form) minus local axes (Audience, Mood) acquired, fixed policies, returns."""
    def g():
        far = np.mean([m1(f"fixed_{a}", "acq", ret=True) for a in ("Geography", "Lineage", "Form")])
        near = np.mean([m1(f"fixed_{a}", "acq", ret=True) for a in ("Audience", "Mood")])
        return far - near
    return with_p(g, DENS=dens)


def far_minus_local(dens):
    """Long-jump/linked axes (Geography, Lineage, Form) minus local axes (Audience, Mood), acquired, fixed axis, returns."""
    def g():
        far = np.mean([m1(f"fixed_{a}", "acq", ret=True) for a in ("Geography", "Lineage", "Form")])
        near = np.mean([m1(f"fixed_{a}", "acq", ret=True) for a in ("Audience", "Mood")])
        return far - near
    return with_p(g, DENS=dens)


def geo_minus_local(dens):
    def g():
        return m1("fixed_Geography", "acq", ret=True) - np.mean([m1(f"fixed_{a}", "acq", ret=True) for a in ("Audience", "Mood")])
    return with_p(g, DENS=dens)


def dec(f, dv=0.6):
    return with_dec(f, dv)()


TESTS = [
    ("method acquires more than rotate without returns", lambda: m1("method", "acq") - m1("rotate", "acq")),
    ("returns raise acquired (levy)", lambda: m1("levy", "acq", ret=True) - m1("levy", "acq")),
    ("returns raise acquired (rec)", lambda: m1("rec", "acq", ret=True) - m1("rec", "acq")),
    ("method acquires more than rec", lambda: m1("method", "acq") - m1("rec", "acq")),
    ("method acquires more than rec with returns", lambda: m1("method", "acq") - m1("rec", "acq", ret=True)),
    ("method covers more cells than rec", lambda: m1("method", "cov") - m1("rec", "cov")),
    ("method late pleasure > rec", lambda: m1("method", "late") - m1("rec", "late")),
    ("method late pleasure > rotate without returns", lambda: m1("method", "late") - m1("rotate", "late")),
    ("method whole-life pleasure > rotate without returns", lambda: m1("method", "pl") - m1("rotate", "pl")),
    ("returns for top first impression only: fewer acquired", lambda: m1("method", "acq") - with_p(lambda: m1("method", "acq"), RET_TOP=1.0)()),
    ("rotate (ret) acquires more than mean fixed axis (ret)",
     lambda: m1("rotate", "acq", ret=True) - np.mean([m1(f"fixed_{a}", "acq", ret=True) for a in AXES])),
    ("rotate (ret) acquires at least as many as best fixed axis",
     lambda: m1("rotate", "acq", ret=True) - max(m1(f"fixed_{a}", "acq", ret=True) for a in AXES) + 1e-9),
    ("rotate (ret) acquires more than randmove (ret)", lambda: m1("rotate", "acq", ret=True) - m1("randmove", "acq", ret=True)),
    ("rotate (ret) cheaper per acquired than randmove (ret)", lambda: m1("randmove", "cost", ret=True) - m1("rotate", "cost", ret=True)),
    ("levy (ret) acquires more than rotate (ret)", lambda: m1("levy", "acq", ret=True) - m1("rotate", "acq", ret=True)),
    ("sparse (DENS/3): far axes beat local axes", far_minus_local(1 / 3)),
    ("dense (DENS x3): far axes beat local axes", far_minus_local(3.0)),
    ("sparse (DENS/3): Geography beats local axes", geo_minus_local(1 / 3)),
    ("dense (DENS x3): Geography beats local axes", geo_minus_local(3.0)),
    ("coupled landscape cuts rotate's acquired (ret)",
     lambda: with_p(lambda: m1("rotate", "acq", ret=True), COUPLE=0.0)() - with_p(lambda: m1("rotate", "acq", ret=True), COUPLE=0.95)()),
    ("coupling hurts rotate more than randmove (ret)",
     lambda: (with_p(lambda: m1("rotate", "acq", ret=True), COUPLE=0.0)() - with_p(lambda: m1("rotate", "acq", ret=True), COUPLE=0.95)())
     - (with_p(lambda: m1("randmove", "acq", ret=True), COUPLE=0.0)() - with_p(lambda: m1("randmove", "acq", ret=True), COUPLE=0.95)())),
    ("deception (DEC 0.6) cuts rotate's late pleasure (no returns)", lambda: m1("rotate", "late") - dec(lambda: m1("rotate", "late"))),
    ("deception (DEC 0.6) cuts the method's late pleasure", lambda: m1("method", "late") - dec(lambda: m1("method", "late"))),
    ("deception cuts late pleasure more without returns (rotate vs method)",
     lambda: (m1("rotate", "late") - dec(lambda: m1("rotate", "late"))) - (m1("method", "late") - dec(lambda: m1("method", "late")))),
    ("deception (DEC 0.6) cuts rotate's total LIKED (no returns)", lambda: m1("rotate", "liked") - dec(lambda: m1("rotate", "liked"))),
    ("deception: method still acquires more than rotate", lambda: dec(lambda: m1("method", "acq") - m1("rotate", "acq"))),
    ("old metric: method acquires more than rotate", lambda: m1("method", "old") - m1("rotate", "old")),
]

ROB_KEYS = [k for k in P if k not in ("H",)]


def rob_world(w):
    """All TESTS in one redrawn world (parameters within 3x, hx_stats.perturbed)."""
    _CACHE.clear()
    rng = np.random.default_rng(9100 + w)
    with ST.perturbed(P, rng, ROB_KEYS, 3.0):
        P["SC_AUD"], P["SC_MOOD"], P["SC_PEER"], P["SC_FORM"] = (min(P[k], 0.95) for k in
                                                                  ("SC_AUD", "SC_MOOD", "SC_PEER", "SC_FORM"))
        P["SC_REACT"], P["SC_LIN"] = max(P["SC_REACT"], -0.95), max(P["SC_LIN"], -0.95)
        P["SESSION_EVERY"] = max(P["SESSION_EVERY"], 12.0)
        out = []
        for _, f in TESTS:
            out.append(f())
    _CACHE.clear()
    return out


if __name__ == "__main__":
    import multiprocessing as mp
    import time
    T0 = time.time()
    SEEDS = int(os.environ.get("HX_SEEDS", 20))
    NW = int(os.environ.get("HX_WORLDS", 20))
    print(__doc__.split("\n")[0])
    print(f"Acquired-taste fit reused: A1={AT.A1:.2f} s1={AT.S1:.2f} a0={AT.A0:.3f}")
    print("Invented parameters:", ", ".join(f"{k}={v:g}" for k, v in P.items()), f"THETA={THETA} CELL={CELL}")
    print(f"{SEEDS} seeds per cell (each redraws the landscape); sessions every {P['SESSION_EVERY']:g} slots, "
          f"{P['NB']:g} neighbours each")

    print("\n0. Scent check: correlation of first-exposure liking v1 with eventual liking U among engaged sources,")
    print("   by axis (method: rotate + returns; pooled over seeds; includes the between-place part)")
    pooled = [run("method", seed=s, full=True) for s in range(SEEDS)]
    ax = np.concatenate([r["axis"] for r in pooled]); vv = np.concatenate([r["v1"] for r in pooled])
    uu = np.concatenate([r["U"] for r in pooled]); ll = np.concatenate([r["l0"] for r in pooled])
    for k, nm in enumerate(AXES):
        mk = ax == k
        print(f"   {nm:10s} n={mk.sum():4d}  corr(v1,U) {np.corrcoef(vv[mk], uu[mk])[0, 1]:+.2f}  "
              f"share acquirable (l0<0, U>={THETA}) {np.mean((ll[mk] < 0) & (uu[mk] >= THETA)):.0%}  "
              f"share easy (l0>=0) {np.mean(ll[mk] >= 0):.0%}")

    print("\n1. Policies at defaults (COUPLE 0.5, DENS 1), each without and with a return schedule for finds")
    print("   acq = LIKED acquired tastes (old = hx_foraging metric); cover = MAP-Elites cells holding a LIKED source;")
    print("   found = acquirable sources engaged / engaged; dead = search share; ret = scheduled-return share")
    for pol in POLICIES:
        for rt in ([False, True] if pol != "method" else [True]):
            print(f"  {pol:18s} {'ret' if rt else '   '}  " + fmt(avg(pol, SEEDS, ret=rt)))
    print(f"  {'fixed_avg':18s} ret  " + fmt(avg("fixed_avg", SEEDS, ret=True)))
    print(f"  {'fixed_avg':18s}      " + fmt(avg("fixed_avg", SEEDS, ret=False)))
    print("  Paired differences (acquired; SE over seeds):")
    for lab, a_, b_ in [("method - rotate (no ret)", ("rotate", {}), ("method", {})),
                        ("method - rec", ("rec", {}), ("method", {})),
                        ("method - rec (ret)", ("rec", dict(ret=True)), ("method", {})),
                        ("rotate - fixed_avg (both ret)", ("fixed_avg", dict(ret=True)), ("rotate", dict(ret=True))),
                        ("rotate - randmove (both ret)", ("randmove", dict(ret=True)), ("rotate", dict(ret=True))),
                        ("levy - rotate (both ret)", ("rotate", dict(ret=True)), ("levy", dict(ret=True)))]:
        print(f"   {lab:30s} acq " + ST.fmt_paired(pair(a_[0], a_[1], b_[0], b_[1], "acq", SEEDS)) +
              " | late " + ST.fmt_paired(pair(a_[0], a_[1], b_[0], b_[1], "late", SEEDS)) +
              " | cover " + ST.fmt_paired(pair(a_[0], a_[1], b_[0], b_[1], "cov", SEEDS)))
    print(f"   [{time.time() - T0:.0f}s]", flush=True)

    print("\n2. Which axes pay: one fixed axis forever, with returns, by density of acquirable bumps (DENS = bumps per axis)")
    print("   DENS | " + " | ".join(f"{a[:9]:>15s}" for a in AXES) + " |       rotate |         levy |          rec")
    for dens in [1 / 3, 1.0, 3.0]:
        P["DENS"] = dens
        cells = [avg(f"fixed_{a}", SEEDS, ret=True) for a in AXES] + [avg(p, SEEDS, ret=True) for p in ("rotate", "levy", "rec")]
        print(f"   {dens:4.2f} | " + " | ".join(f"{c['acq']:5.2f} cov {c['cov']:4.1f}" for c in cells))
    P["DENS"] = 1.0
    print("   (cells: LIKED acquired tastes, then coverage)")
    print(f"   [{time.time() - T0:.0f}s]", flush=True)

    print("\n3. Separable vs coupled landscapes (COUPLE = share of bumps that pay only in combination), with returns")
    print("   COUPLE | fixed_avg | best fixed | rotate | randmove |  levy  |  rec   | method (LIKED acquired; coverage in brackets)")
    for cp in [0.0, 0.5, 0.95]:
        P["COUPLE"] = cp
        fx = [avg(f"fixed_{a}", SEEDS, ret=True) for a in AXES]
        bf = max(fx, key=lambda r: r["acq"])
        row = [avg("fixed_avg", SEEDS, ret=True), bf] + [avg(p, SEEDS, ret=True) for p in ("rotate", "randmove", "levy", "rec", "method")]
        print(f"   {cp:5.2f}  | " + " | ".join(f"{r['acq']:5.2f} ({r['cov']:4.1f})" for r in row))
    P["COUPLE"] = 0.5
    print(f"   [{time.time() - T0:.0f}s]", flush=True)

    print("\n4. Deceptive scent: every axis's scent shifted down by DEC; corr = empirical corr(v1, U) of the method's engaged sources")
    print("   Deception relabels: good sources start lower, so more of them count as 'acquired' (l0 < 0) rather than 'easy'.")
    print("   Total LIKED and late pleasure are the cleaner harm measures. Cells: acquired / total LIKED / late pleasure")
    labs = [("rotate", False), ("rotate", True), ("randmove", True), ("levy", False), ("levy", True), ("rec", False), ("method", None)]
    print("   DEC  |  corr | " + " | ".join(f"{p + (' ret' if rt else ''):>19s}" for p, rt in labs))
    for dv in [-0.3, 0.0, 0.3, 0.6, 0.9, 1.2]:
        DEC = dv
        pr = [run("method", seed=s, full=True) for s in range(min(SEEDS, 6))]
        cc = np.corrcoef(np.concatenate([r["v1"] for r in pr]), np.concatenate([r["U"] for r in pr]))[0, 1]
        cells = []
        for p, rt in labs:
            r = avg(p, SEEDS) if rt is None else avg(p, SEEDS, ret=rt)
            cells.append(f"{r['acq']:5.1f}/{r['liked']:5.1f}/{r['late']:+.2f}")
        print(f"   {dv:+.1f} | {cc:+.2f} | " + " | ".join(f"{c:>19s}" for c in cells))
    DEC = 0.0
    print(f"   [{time.time() - T0:.0f}s]", flush=True)

    print("\n5. Is one axis per session efficient? Rotate (one axis per session) vs randmove (a new axis every probe),")
    print("   both with returns, as the setup cost of switching axes (C_SETUP, dead slots per axis per session) varies")
    for cs in [0.0, 2.0, 6.0]:
        P["C_SETUP"] = cs
        ro, rm_ = avg("rotate", SEEDS, ret=True), avg("randmove", SEEDS, ret=True)
        pr_ = pair("randmove", dict(ret=True), "rotate", dict(ret=True), "acq", SEEDS)
        print(f"   C_SETUP {cs:3.0f}: rotate acq {ro['acq']:5.2f} cost/acq {ro['cost']:5.1f} cov {ro['cov']:4.1f} | "
              f"randmove acq {rm_['acq']:5.2f} cost/acq {rm_['cost']:5.1f} cov {rm_['cov']:4.1f} | rotate - randmove " + ST.fmt_paired(pr_))
    P["C_SETUP"] = 2.0
    print(f"   [{time.time() - T0:.0f}s]", flush=True)

    print("\n6. Return schedule length and the forager's prior (method): N_RET returns per find; G_PRIOR = expected growth")
    for gp in [0.0, 0.3, 1.0]:
        P["G_PRIOR"] = gp
        cells = []
        for nr in [0.0, 2.0, 4.0, 12.0]:
            P["N_RET"] = nr
            r = avg("method", SEEDS)
            cells.append(f"N_RET {nr:2.0f}: acq {r['acq']:5.2f} late {r['late']:+.3f} ret {r['ret_slots']:3.0%}")
        print(f"   G_PRIOR {gp:.1f} | " + " | ".join(cells))
    P["G_PRIOR"], P["N_RET"] = 0.3, 4.0
    print("   Who gets the return schedule (method): every find vs only the session's best first impression(s)")
    for dv in [0.0, 0.6]:
        DEC = dv
        cells = []
        for top in [0.0, 1.0, 2.0]:
            P["RET_TOP"] = top
            r = avg("method", SEEDS)
            cells.append(f"{'all' if top == 0 else 'top %d' % top}: acq {r['acq']:5.2f} liked {r['liked']:5.1f} late {r['late']:+.3f}")
        print(f"   DEC {dv:.1f} | " + " | ".join(cells))
    P["RET_TOP"], DEC = 0.0, 0.0
    print(f"   [{time.time() - T0:.0f}s]", flush=True)

    print(f"\n7. Robustness: invented parameters redrawn log-uniformly within 3x (hx_stats.perturbed), {NW} worlds,")
    print(f"   {NS} seeds each, the same worlds for every test; THETA, CELL, H and the acquired-taste fit held fixed")
    print("   Redrawn:", ", ".join(ROB_KEYS))
    with mp.Pool(int(os.environ.get("HX_PROCS", 2))) as pool:
        res = np.array(pool.map(rob_world, range(NW)))
    for j, (name, _) in enumerate(TESTS):
        v = res[:, j]
        print(f"   {name:58s} median {np.median(v):+.3f}, middle half {np.percentile(v, 25):+.3f} to "
              f"{np.percentile(v, 75):+.3f}, holds (>0) {100 * np.mean(v > 1e-12):.0f}%, ties {100 * np.mean(np.abs(v) <= 1e-12):.0f}%")
    print(f"   [{time.time() - T0:.0f}s]")
