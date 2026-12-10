"""Search as a dial, and general inner work: what keeps expansion going once it is upkeep?

Two tests in one shared world. The world, the acquired-taste dynamics, the foraging policy and the
measures are hx_discovery's (calibrated acquired-taste curve via hx_acquired_taste; committed
returns B; LIKED), with forgetting of unused capital on by default, so that expansion is upkeep,
not accumulation (finding 19). Everything new is [assumed] unless cited.

World [assumed; hx_discovery's form]. FAM familiar sources (capital 30) at current taste; NPATCH
patches of NPER candidates at distance R_MIN..R_MAX in a feature plane, each patch with its own
complexity (median CAND_K, x e^{+-1.2}). Initial liking l0 = L_NEAR - SLOPE d + N(0, L_SD); eventual
liking under spaced use U = l0 + A_K phi_K(GAP). More candidates than hx_discovery (60 x 5), so that
even the highest search rate does not run out of things to find: the liked count levels off from
upkeep, not exhaustion.

Foraging [hx_discovery policy B]. Familiar sources are sampled once; an adopted candidate gets N_TRY
committed tries every GAP slots (at most MAXTRIAL open at once; the rest queue); otherwise the MVT
leave rule on the true next value against the habitat average E. Unused capital decays at FORGET
per slot. Dead slots (search, practice) have value 0 and count in E.

Search [assumed]. A look takes C_LOOK slots and draws one undiscovered candidate at random (unbiased
browsing), with a cue U + N(0, N_CUE); the candidate is adopted if the cue >= ADOPT, else passed
over for good. Search is ALWAYS ON at some rate r(t), the share of slots spent looking (a running
debt, so the realised share is r on average; area-restricted search treats search as an intensity,
not a switch: Hills et al. 2015, cited from memory, not checked). Policies for r(t):
  steady r      a fixed share r.
  schedule      hx_discovery's fixed schedule ("steady" there): a search session every SEARCH_EVERY
                slots, MAXLOOK looks (every look by default, SESSION = "full"; the earlier rule,
                stopping at the first adoption, is SESSION = "first", --first-find), paused while
                trials are full. hx_combined.py has no search schedule (its EXP_SCHED schedules uses of known
                sources), so this is the repo's current fixed exploration schedule.
  pleasure      r = R_LO (R_HI/R_LO)^s with s = clip((p_slow - p_fast) / P_DROP, 0, 1): turn search
                up when what you are doing stops pleasing (fast running average of experienced value,
                rate SIG_RATE, below its own slow average, rate P_SLOW). Leave-rule logic as a dial.
  pleasure_mvt  the same dial with s = 1 when no known, non-trial source is predicted to reach E
                (hx_discovery's "mvt" search as a dial with a floor), else 0.
  growth        the same dial with s = clip(1 - g_hat / G_REF, 0, 1): turn search up when what you
                are doing stops BUILDING liking. g_hat is a running average (rate SIG_RATE) of a NOISY
                sensed growth per use: o = (anticipated rise in rested liking from this use) x b_i
                + N(0, NOISE), where the anticipation is hx_combined's anticipation hook form
                A_K (exp(-S/sig_K) - exp(-(S+1)/sig_K)) and b_i = exp(N(0, BIAS)) is a fixed per-source
                misjudgement of depth. The forager never reads the model's realised growth.
  matched       steady at the growth dial's realised search share, per seed (same effort, no timing).
Stretch [assumed]: patches sit near (closer than D_FAR) with probability NEAR_P and far otherwise:
near-dense worlds NEAR_P = 0.9, near-sparse NEAR_P = 0.1. A local look lands on a random candidate
spot closer than D_FAR (cost C_LOOK), a long look anywhere (cost C_LOOK x FAR_COST); landing on one
already looked at finds nothing (ground already covered). Mixed = a long look with probability 0.3.

Inner work [assumed]. A practice the forager spends slots on (share q, by a running debt). It trains a
capacity X += PR_RATE (1 - X) per practice slot, which decays by PR_DECAY per slot. Kinds:
  general   forager-level: for EVERY source, the initial dislike shrinks, l0 -> l0 (1 - ENTRY X) when
            l0 < 0 (lower entry blocks), and forgetting slows, FORGET (1 - UPKEEP X) (cheaper upkeep).
  domain    the same effects for one patch only (digestion for one domain): practice trains X_p of the
            patch of the most recently adopted candidate, DOM_GAIN times faster than general practice;
            every X_p decays at PR_DECAY.
  aim       the same practice aimed at needing less: baseline contentment AIM X is added to every
            slot's felt value (search and practice slots too); no change to entry or upkeep, and
            choices are unchanged (E and the dials use the value without it).
Search in test (b) is steady at R_B.
Practice's pleasure side (b3; run with the argument "pleasure", off by default) [assumed]. Two switches
on general practice, each usable alone; the expansion effects (entry, upkeep) can be switched off too:
  intrinsic a practice slot is worth INTR felt pleasure instead of 0, set as a fraction (0, 1/4, 1/2) of
            a typical patch slot: the mean felt value of a non-practice, non-search slot with no
            practice, per durability variant. Like AIM, it is felt only: choices, E and the dials use 0.
  reset     practice undoes adaptation: the recovery rates of freshness and novelty (RHO, EPS, the
            model's existing satiation/adaptation recovery) are multiplied by (1 + RESET X), so liked
            sources feel fresh sooner. No change to entry or upkeep.

Contentment traps (t; run with the argument "traps", off by default) [assumed unless cited]. The idea (reeswrites):
liking adapts to a mediocre situation and can keep one at a local maximum. Three candidate mechanisms (Claude's):
  (a) adaptation  each use of a source whose base liking is below REF moves it a share `adapt` of the way to REF;
            real felt liking, every source, never reversed (partial adaptation, Lucas 2007; adaptive preferences).
  (b) leaving     adopt only if the cue beats the status quo (habitat average E) by `sq`; each trial slot costs
            `exit` felt (status quo bias, Samuelson and Zeckhauser 1988; Rusbult 1983).
  (c) gate        search at r0 only while the fast average of felt value is below G ("abs"), or below its own
            slow average by REL_DROP ("rel"; finding 22's pleasure dial with no floor); else no search (Simon 1955).
Escapes: a search floor the gate can't switch off; finding 22's growth dial on top of the gate; general inner
work; an external prompt every PROMPT slots that adopts one random undiscovered candidate (bypassing gate and
premium). A quiet trap: long-run pleasure >= DELTA below a same-world benchmark (committed returns, steady R_B,
absolute adoption, no gate; adaptation and exit cost kept) while long-run felt pleasure >= G; below G, a felt rut.

Measures (hx_discovery). LIKED = known candidates whose rested liking l0 + G_K(S) m (with the current
entry effect) stays >= THETA at every checkpoint (every 50 slots) of the last third; split into
acquired (l0 < 0 before any inner work) and easy. Liked curve = number of known candidates whose
liking needs learned capital (l0 < THETA before inner work: what forgetting can take away) with rested
liking >= THETA, every CURVE_EVERY slots (candidates liked on first meeting are left out: they need no
upkeep, so they would only measure how many were found); levelling = growth over the second half,
count(H) / count(H/2) - 1. Pleasure = mean felt value per slot (dead slots 0); late = last third;
dips = share of slots below 0.
Durability: the main comparisons are rerun under hx_durability's three variants (complex tastes last
longer / equal wear / wear faster; refitted to Szpunar et al. 2004).
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hx_acquired_taste as AT  # noqa: E402  (calibrated Berlyne two-factor fit, reused)
import hx_discovery as HD  # noqa: E402  (phi: spaced-use steady state)
import hx_durability as DU  # noqa: E402  (durability variants)
import hx_stats as ST  # noqa: E402

P = dict(
    RHO=AT.RHO, EPS=AT.EPS,        # freshness / novelty recovery per slot (hx_acquired_taste)
    H=3000.0,                      # horizon in slots (hx_discovery) [assumed]
    EMA=0.02, SW=0.10,             # habitat-average rate, switch cost (hx_discovery) [assumed]
    N_TRY=12.0, GAP=4.0, MAXTRIAL=3.0,   # committed returns (hx_discovery) [assumed]
    FAM_L0=0.3, FAM_K=0.5,         # familiar sources (hx_discovery) [assumed]
    FORGET=0.002,                  # unused capital forgotten per slot (hx_discovery variant, hx_drift LAM0) [assumed]
    R_MIN=0.3, R_MAX=4.0, PATCH_SD=0.3, CAND_K=2.0,      # habitat (hx_discovery) [assumed]
    L_NEAR=0.8, SLOPE=0.7, L_SD=0.2, ADOPT=0.3,          # initial liking, adoption cue (hx_discovery) [assumed]
    C_LOOK=3.0, N_CUE=0.6,         # slots per look, cue noise (hx_discovery browse) [assumed]
    SEARCH_EVERY=100.0, MAXLOOK=8.0,   # the fixed schedule (hx_discovery steady) [assumed]
    R_LO=0.02, R_HI=0.2,           # dial range: search share at s = 0 and s = 1 [assumed]
    SIG_RATE=0.05, P_SLOW=0.005,   # running-average rates of the sensed signals [assumed]
    P_DROP=0.2,                    # pleasure dial: drop below the slow average that turns search fully up [assumed]
    G_REF=0.05,                    # growth dial: sensed growth per use at or above which search is at R_LO [assumed]
    PR_RATE=0.01, PR_DECAY=0.0005,  # practice: capacity gained per practice slot, lost per slot [assumed]
    ENTRY=0.5, UPKEEP=0.5,         # general inner work at X = 1: initial dislike halved, forgetting halved [assumed]
    DOM_GAIN=3.0,                  # domain practice trains its one patch this many times faster [assumed]
    AIM=0.3,                       # aim variant: contentment added per slot at X = 1 [assumed]
    R_B=0.05,                      # search share in test (b) [assumed]
    D_FAR=2.0, FAR_COST=2.0,       # stretch: local radius, cost multiplier of a long look [assumed]
)
NOISE, BIAS = 0.1, 0.0             # growth-sense noise: per-use sd, per-source log-sd (experiment variables)
THETA = HD.THETA                   # LIKED threshold 0.3 (measurement choice, hx_discovery)
SESSION = "first" if "--first-find" in sys.argv else "full"   # schedule sessions: every look, or stop at the first adoption
TP = dict(REF=0.6, G=0.7, REL_DROP=0.05, PROMPT=150.0, DELTA=0.2)   # part (t), traps [assumed]; see section_t
FAM, NPATCH, NPER = 3, 60, 5
CURVE_EVERY = 250
STEADY = [0.02, 0.05, 0.1, 0.2]
SPLITS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7]


def world(seed, near=None):
    r = np.random.default_rng(6000 + seed)
    nc = NPATCH * NPER
    ang = r.uniform(0, 2 * np.pi, NPATCH)
    rad = r.uniform(P["R_MIN"], P["R_MAX"], NPATCH)
    if near is not None:                                     # stretch: near-dense / near-sparse worlds
        isn = r.random(NPATCH) < near
        rad = np.where(isn, r.uniform(P["R_MIN"], P["D_FAR"], NPATCH), r.uniform(P["D_FAR"], P["R_MAX"], NPATCH))
    centre = np.c_[rad * np.cos(ang), rad * np.sin(ang)]
    patch = np.repeat(np.arange(NPATCH), NPER)
    pos = centre[patch] + r.normal(0, P["PATCH_SD"], (nc, 2))
    Kp = P["CAND_K"] * np.exp(r.uniform(-1.2, 1.2, NPATCH))
    Kc = Kp[patch] * np.exp(r.uniform(-0.3, 0.3, nc))
    dist = np.hypot(*pos.T)
    l0c = P["L_NEAR"] - P["SLOPE"] * dist + r.normal(0, P["L_SD"], nc)
    Kf = P["FAM_K"] * np.exp(r.uniform(-0.5, 0.5, FAM))
    l0f = P["FAM_L0"] * r.uniform(0.5, 1.5, FAM)
    return dict(K=np.r_[Kf, Kc], l0=np.r_[l0f, l0c], patch=np.r_[np.full(FAM, -1), patch],
                dist=np.r_[np.zeros(FAM), dist], bias=r.normal(size=FAM + nc), cue=r.normal(size=FAM + nc))


def run(pol="steady", r0=0.05, seed=0, inner=None, q=0.0, look="any", near=None,
        H=None, full=False, expand=True, reset=0.0, intr=0.0,
        adapt=0.0, sq=None, exit=0.0, gate=None, floor=0.0, grow_esc=False, prompt=0, ntry=None, qfn=None):
    """One life. pol: steady | schedule | pleasure | pleasure_mvt | growth. inner: None | general |
    domain | aim, practised a share q of slots. look: any | local | long | mixed (stretch).
    b3 (general only): expand=False switches off the entry and upkeep effects; reset multiplies the
    freshness/novelty recovery rates by (1 + reset X); intr is the felt value of a practice slot.
    Traps (part t; all off by default): adapt = rate at which used liking adapts up toward TP["REF"]; sq =
    status-quo premium for adopting (None: absolute cue rule); exit = felt cost of each trial slot; gate =
    None | "abs" | "rel" (search only when discontent); floor = search share the gate cannot switch off;
    grow_esc = add finding 22's growth dial on top of the gate; prompt = slots between external prompts;
    ntry overrides N_TRY (1 = the leave rule).
    qfn (opt-in, hx_equanimity_skill.py): practice share as a function of (slot, horizon), in place of q."""
    w = world(seed, near)
    K, l0b, patch = w["K"], w["l0"], w["patch"]
    n = len(K)
    par = np.array([AT.params(k) for k in K])
    A, sig, a, d = par.T
    U = l0b + np.array([AT.params(k)[0] * HD.phi(k, P["GAP"]) for k in K])
    bias = np.exp(BIAS * w["bias"])
    S = np.r_[np.full(FAM, 30.0), np.zeros(n - FAM)]
    h, m = np.ones(n), np.ones(n)
    rng = np.random.default_rng(seed)
    H = int(P["H"] if H is None else H)
    ntry_, gap, maxtrial = (max(1, int(round(P[k]))) for k in ("N_TRY", "GAP", "MAXTRIAL"))
    ntry = ntry_ if ntry is None else int(ntry)
    rh, rm = np.exp(-P["RHO"]), np.exp(-P["EPS"])
    cand = np.arange(n) >= FAM
    neg = cand & (l0b < 0)
    learned = cand & (l0b < THETA)                           # liking that needs learned capital (upkeep)
    known = ~cand.copy()
    seen = ~cand.copy()
    tries = np.zeros(n, int)
    last = np.full(n, -10 ** 6)
    trial_open = np.zeros(n, bool)
    queue, sample = [], list(range(FAM))
    X, Xp, target = 0.0, np.zeros(NPATCH), -1
    vals, raw = np.zeros(H), np.zeros(H)
    kind = np.zeros(H, int)                                  # 0 exploit, 1 search, 2 practice
    curve, chk = [], []
    t0chk = H - H // 3
    sdebt, pdebt, lprog, look_far = 0.0, 0.0, 0.0, None
    sess_left, next_sess = 0, float(FAM)
    E, cur = None, -1
    pf = ps = None
    g_hat = P["G_REF"]
    adopted = 0
    rlog = []
    ad = np.zeros(n)                                         # traps (a): adaptation added to base liking
    home_use = []                                            # traps: exploit slot on a familiar source?

    def eff():
        if inner == "general":
            return np.full(n, X) if expand else np.zeros(n)
        if inner == "domain":
            return np.where(patch >= 0, Xp[np.maximum(patch, 0)], 0.0)
        return np.zeros(n)

    def l0eff(e):
        b = np.where(l0b < 0, l0b * (1 - P["ENTRY"] * e), l0b) if inner in ("general", "domain") else l0b
        return b + ad if adapt else b

    def predict(l0e):
        return l0e + A * (1 - np.exp(-(S + 1) / sig)) * h * (1 - a) * m * (1 - d)

    def do_look(far):
        nonlocal adopted, target
        und = np.where(cand & ~seen)[0]
        if not len(und):
            return False
        if look == "any":
            j = rng.choice(und)
        else:                                                # stretch: land on a spot, local or long
            spots = np.where(cand & (far | (w["dist"] < P["D_FAR"])))[0]
            j = rng.choice(spots) if len(spots) else rng.choice(und)
            if seen[j]:
                return False
        seen[j] = True
        e = eff()
        cue = U[j] + (l0eff(e)[j] - l0b[j]) + P["N_CUE"] * rng.normal()
        if cue >= P["ADOPT"] and (sq is None or E is None or cue >= E + sq):   # traps (b): beat the status quo
            known[j] = True
            adopted += 1
            queue.append(j)
            target = patch[j]
            return True
        return False

    for t in range(H):
        while queue and trial_open.sum() < maxtrial:
            trial_open[queue.pop(0)] = True
        e = eff()
        l0e = l0eff(e)
        # ---- the search share for this slot
        left = (cand & ~seen).any()
        if pol == "schedule":
            r = 0.0
            if sess_left == 0 and left and t >= next_sess and not (trial_open.sum() >= maxtrial or queue):
                sess_left, next_sess = int(round(P["MAXLOOK"])), t + P["SEARCH_EVERY"]
                lprog = 0.0
        else:
            if pol == "steady":
                s = None
            elif pol == "pleasure":
                s = 0.0 if pf is None else float(np.clip((ps - pf) / P["P_DROP"], 0, 1))
            elif pol == "pleasure_mvt":
                pr = predict(l0e)
                s = float(E is not None and not (known & ~trial_open & (pr >= E)).any())
            elif pol == "growth":
                s = float(np.clip(1 - g_hat / P["G_REF"], 0, 1))
            else:
                raise ValueError(pol)
            r = r0 if s is None else P["R_LO"] * (P["R_HI"] / P["R_LO"]) ** s
        if gate is not None:                                 # traps (c): search only when discontent
            if pf is None:
                on = True
            elif gate == "abs":
                on = pf < TP["G"]
            else:
                on = ps - pf > TP["REL_DROP"]
            rg = r0 if on else 0.0
            if grow_esc:                                     # escape: finding 22's growth dial on top
                rg = max(rg, P["R_LO"] * (P["R_HI"] / P["R_LO"]) ** float(np.clip(1 - g_hat / P["G_REF"], 0, 1)))
            r = max(rg, floor)
        if prompt and t > 0 and t % prompt == 0:             # escape: someone brings a candidate; you go along
            und = np.where(cand & ~seen)[0]
            if len(und):
                j = rng.choice(und)
                seen[j] = known[j] = True
                adopted += 1
                queue.append(j)
        rlog.append(r)
        # ---- what this slot is spent on
        act = 0
        if not sample:
            qt = qfn(t, H) if qfn else q
            if inner and qt > 0:
                pdebt += qt
            if left:
                sdebt += r
            if inner and pdebt >= 1:
                act, pdebt = 2, pdebt - 1
            elif pol == "schedule" and sess_left > 0 and left:
                act = 1
            elif pol != "schedule" and sdebt >= 1 and left:
                act, sdebt = 1, sdebt - 1
            if not left:
                sdebt = 0.0
        if act == 1:
            if look_far is None:                             # stretch: is this look a long one?
                look_far = look == "long" or (look == "mixed" and rng.random() < 0.3)
            need = P["C_LOOK"] * (P["FAR_COST"] if look_far else 1.0)
            lprog += 1
            if lprog >= need:
                lprog -= need
                got = do_look(look_far)
                look_far = None
                if pol == "schedule":
                    sess_left -= 1
                    if (got and SESSION == "first") or not (cand & ~seen).any():
                        sess_left = 0
            v, i = 0.0, -1
        elif act == 2:
            if inner == "domain":
                if target >= 0:
                    Xp[target] += P["DOM_GAIN"] * P["PR_RATE"] * (1 - Xp[target])
            else:
                X += P["PR_RATE"] * (1 - X)
            v, i = 0.0, -1
        else:
            if sample:
                i = sample.pop(0)
            else:
                due = np.where(trial_open & (t - last >= gap))[0]
                if len(due):
                    i = due[np.argmin(last[due])]
                else:
                    pr = predict(l0e)
                    ok = known & ~trial_open
                    if cur >= 0 and ok[cur] and pr[cur] >= E:
                        i = cur
                    else:
                        good = ok & (pr >= E)
                        pool = good if good.any() else ok
                        i = int(np.argmax(np.where(pool, pr, -np.inf)))
            if pol == "growth" or grow_esc:                  # sensed growth: anticipation x bias + noise
                o = A[i] * (np.exp(-S[i] / sig[i]) - np.exp(-(S[i] + 1) / sig[i])) * bias[i]
                g_hat += P["SIG_RATE"] * (o + NOISE * rng.normal() - g_hat)
            S[i] += 1
            h[i] *= 1 - a[i]
            m[i] *= 1 - d[i]
            v = l0e[i] + A[i] * (1 - np.exp(-S[i] / sig[i])) * h[i] * m[i]
            if i != cur:
                v -= P["SW"]
            if exit and trial_open[i]:                       # traps (b): felt cost of a trial away from the status quo
                v -= exit
            if adapt and l0b[i] + ad[i] < TP["REF"]:        # traps (a): liking adapts up to what you use
                ad[i] += adapt * (TP["REF"] - l0b[i] - ad[i])
            home_use.append(i < FAM)
            tries[i] += 1
            last[i] = t
            if trial_open[i] and tries[i] >= ntry:
                trial_open[i] = False
            pf = v if pf is None else pf + P["SIG_RATE"] * (v - pf)
            ps = v if ps is None else ps + P["P_SLOW"] * (v - ps)
        kind[t] = act
        raw[t] = v
        vals[t] = v + (P["AIM"] * X if inner == "aim" else 0.0)
        if intr and act == 2:                                 # b3: felt pleasure of the practice itself
            vals[t] += intr
        E = v if E is None else (E + (v - E) / (t + 1) if t < FAM else E + P["EMA"] * (v - E))
        cur = i if i >= 0 else -1
        rec = np.ones(n, bool)
        if i >= 0:
            rec[i] = False
        if reset:                                            # b3: practice speeds recovery from adaptation
            h[rec] = 1 - (1 - h[rec]) * np.exp(-P["RHO"] * (1 + reset * X))
            m[rec] = 1 - (1 - m[rec]) * np.exp(-P["EPS"] * (1 + reset * X))
        else:
            h[rec] = 1 - (1 - h[rec]) * rh
            m[rec] = 1 - (1 - m[rec]) * rm
        S[rec] *= 1 - P["FORGET"] * (1 - P["UPKEEP"] * e[rec])
        X *= 1 - P["PR_DECAY"]
        Xp *= 1 - P["PR_DECAY"]
        rested = l0e + A * (1 - np.exp(-S / sig)) * m
        if (t + 1) % CURVE_EVERY == 0:
            curve.append(int((learned & known & (rested >= THETA)).sum()))
        if t >= t0chk and (t - t0chk) % 50 == 0:
            chk.append(rested)
    rmin = np.array(chk).min(0)
    liked = cand & known & (rmin >= THETA)
    c = np.array(curve, float)
    half = c[len(c) // 2 - 1]
    out = dict(liked=liked.sum(), acq=(liked & neg).sum(), easy=(liked & ~neg).sum(),
               pl=vals.mean(), late=vals[-H // 3:].mean(), dips=np.mean(vals < 0),
               search=np.mean(kind == 1), practice=np.mean(kind == 2), adopted=adopted,
               level=c[-1] / max(half, 1) - 1, last=c[-1], X=X if inner != "domain" else Xp.max(), r=np.mean(rlog),
               home=float(np.mean(home_use[-len(home_use) // 3:])))
    if full:
        out["curve"], out["vals"] = c, vals
    return out


KEYS_OUT = ("liked", "acq", "easy", "pl", "late", "dips", "search", "practice", "adopted", "level", "last", "X", "r", "home")
_CACHE = {}


def runs(seeds, **kw):
    key = (seeds, tuple(sorted(kw.items())), tuple(P.values()), tuple(TP.values()), NOISE, BIAS, AT.A0, AT.params, SESSION)
    if key not in _CACHE:
        _CACHE[key] = [run(seed=s, **kw) for s in range(seeds)]
    return _CACHE[key]


def avg(seeds, **kw):
    rs = runs(seeds, **kw)
    return {k: float(np.mean([r[k] for r in rs])) for k in KEYS_OUT}


def per_seed(seeds, key, **kw):
    return np.array([r[key] for r in runs(seeds, **kw)], float)


def matched(seeds, key, **gkw):
    """Steady search at the growth dial's realised share, per seed."""
    sh = per_seed(seeds, "search", pol="growth", **gkw)
    return np.array([run(pol="steady", r0=float(x), seed=s, **{k: v for k, v in gkw.items() if k != "pol"})[key]
                     for s, x in enumerate(sh)])


def best_steady(seeds, key, **kw):
    return max(STEADY, key=lambda r: np.mean(per_seed(seeds, key, pol="steady", r0=r, **kw)))


def fmt(r):
    return (f"LIKED {r['liked']:5.2f} (acq {r['acq']:5.2f}, easy {r['easy']:5.2f}) | pleasure {r['pl']:+.3f} "
            f"late {r['late']:+.3f} dips {r['dips']:4.0%} | search {r['search']:4.1%} practice {r['practice']:4.0%} "
            f"| adopted {r['adopted']:5.1f}")


def pd(a, b):
    """Paired mean difference b - a with SE."""
    dd = np.asarray(b) - np.asarray(a)
    return f"{dd.mean():+.3f} ± {dd.std(ddof=1) / np.sqrt(len(dd)):.3f}"


def with_noise(fn, nz, bz=0.0):
    def g():
        global NOISE, BIAS
        old = NOISE, BIAS
        NOISE, BIAS = nz, bz
        try:
            return fn()
        finally:
            NOISE, BIAS = old
    return g


# ------------------------------------------------------------ robustness
NS = 4


def m1(key, **kw):
    return float(np.mean(per_seed(NS, key, **kw)))


def best_q(kind, key="late"):
    return max(SPLITS[1:], key=lambda x: m1(key, inner=kind, q=x))


TESTS = [
    ("a growth dial: more pleasure than the best steady rate", lambda: m1("pl", pol="growth")
     - max(m1("pl", pol="steady", r0=r) for r in STEADY)),
    ("a growth dial: more pleasure than steady at matched share", lambda: m1("pl", pol="growth")
     - float(np.mean(matched(NS, "pl")))),
    ("a growth dial: more LIKED than steady at matched share", lambda: m1("liked", pol="growth")
     - float(np.mean(matched(NS, "liked")))),
    ("a growth dial: more pleasure than the pleasure dial", lambda: m1("pl", pol="growth") - m1("pl", pol="pleasure")),
    ("a growth dial: more LIKED than the pleasure dial", lambda: m1("liked", pol="growth") - m1("liked", pol="pleasure")),
    ("a growth dial: more pleasure than the fixed schedule", lambda: m1("pl", pol="growth") - m1("pl", pol="schedule")),
    ("a growth dial: more LIKED than the fixed schedule", lambda: m1("liked", pol="growth") - m1("liked", pol="schedule")),
    ("a pleasure dial: less pleasure than the fixed schedule", lambda: m1("pl", pol="schedule") - m1("pl", pol="pleasure")),
    ("a NOISE 1.0: growth dial loses to the best steady rate", lambda: -(with_noise(lambda: m1("pl", pol="growth"), 1.0)()
                                                                   - max(m1("pl", pol="steady", r0=r) for r in STEADY))),
    ("b general practice (best q) raises LIKED over none", lambda: max(m1("liked", inner="general", q=x) for x in SPLITS[1:])
     - m1("liked", inner="general", q=0.0)),
    ("b general practice q=0.1 lowers whole-life pleasure", lambda: m1("pl", inner="general", q=0.0)
     - m1("pl", inner="general", q=0.1)),
    ("b LIKED peaks at an interior split (0 < q* < 0.7)", lambda: float(
        0 < SPLITS[int(np.argmax([m1("liked", inner="general", q=x) for x in SPLITS]))] < SPLITS[-1]) - 0.5),
    ("b general beats domain at the same q=0.1 (LIKED)", lambda: m1("liked", inner="general", q=0.1)
     - m1("liked", inner="domain", q=0.1)),
    ("b general q=0.1 raises the learned-liked plateau (H 6000)", lambda: m1("last", inner="general", q=0.1, H=6000)
     - m1("last", inner="general", q=0.0, H=6000)),
    ("b general q=0.1: curve still rising in 2nd half (H 6000, > +10%)",
     lambda: m1("level", inner="general", q=0.1, H=6000) - 0.10),
    ("b no practice: curve still rising in 2nd half (H 6000, > +10%)",
     lambda: m1("level", inner="general", q=0.0, H=6000) - 0.10),
    ("b aim cuts dips (q=0.1 vs none)", lambda: m1("dips", inner="aim", q=0.0) - m1("dips", inner="aim", q=0.1)),
    ("b aim raises whole-life pleasure, net of practice time (q=0.1)", lambda: m1("pl", inner="aim", q=0.1)
     - m1("pl", inner="aim", q=0.0)),
    ("b aim does not raise LIKED (q=0.1 vs none; ties count)", lambda: m1("liked", inner="aim", q=0.0)
     - m1("liked", inner="aim", q=0.1) + 1e-9),
    ("b general raises LIKED more than aim (q=0.1)", lambda: m1("liked", inner="general", q=0.1)
     - m1("liked", inner="aim", q=0.1)),
]
ROB_KEYS = [k for k in P if k not in ("H", "RHO", "EPS", "D_FAR", "FAR_COST")]
VNAMES = list(DU.VARIANTS)


def rob_world(args):
    wi, vn = args
    _CACHE.clear()
    rng = np.random.default_rng(9300 + wi)
    with DU.variant(DU.VARIANTS[vn]), ST.perturbed(P, rng, ROB_KEYS, 3.0):
        P["R_HI"] = max(P["R_HI"], P["R_LO"])
        out = [f() for _, f in TESTS]
    _CACHE.clear()
    return out


# ------------------------------------------------------------ report
def section_a(SEEDS):
    print("\n(a) SEARCH AS A DIAL (committed returns B; FORGET %g; LIKED of %d candidates). Main pleasure measure:"
          % (P["FORGET"], NPATCH * NPER))
    print("    whole-life pleasure per slot (search costs are paid all along); 'late' (last third) shown too")
    for vn in VNAMES:
        with DU.variant(DU.VARIANTS[vn]):
            print(f"  [{vn}]")
            for r in STEADY:
                print(f"   steady {r:4.2f}        " + fmt(avg(SEEDS, pol="steady", r0=r)))
            for pol in ["schedule", "pleasure", "pleasure_mvt", "growth"]:
                print(f"   {pol:18s}" + fmt(avg(SEEDS, pol=pol)))
            g = {k: per_seed(SEEDS, k, pol="growth") for k in ("pl", "liked", "late")}
            mt = {k: matched(SEEDS, k) for k in ("pl", "liked")}
            print(f"   matched steady    pleasure {mt['pl'].mean():+.3f} LIKED {mt['liked'].mean():5.2f}  "
                  "(steady at the growth dial's own share, per seed)")
            bs = best_steady(SEEDS, "pl")
            print(f"   growth - best steady for pleasure ({bs:g}): pleasure "
                  + pd(per_seed(SEEDS, "pl", pol="steady", r0=bs), g["pl"]) + ", LIKED "
                  + pd(per_seed(SEEDS, "liked", pol="steady", r0=bs), g["liked"]) + ", late "
                  + pd(per_seed(SEEDS, "late", pol="steady", r0=bs), g["late"]))
            print("   growth - matched steady: pleasure " + pd(mt["pl"], g["pl"]) + ", LIKED " + pd(mt["liked"], g["liked"]))
            for pol in ["pleasure", "pleasure_mvt", "schedule"]:
                print(f"   growth - {pol}: pleasure " + pd(per_seed(SEEDS, "pl", pol=pol), g["pl"]) + ", LIKED "
                      + pd(per_seed(SEEDS, "liked", pol=pol), g["liked"]))
    print("\n  Noise sweep, growth dial (default durability). NOISE = sd of sensed growth per use (true growth per use:")
    print("  about 0.3 on a first try of a typical candidate, under 0.05 after a dozen; G_REF %g). BIAS = log-sd of a fixed" % P["G_REF"])
    print("  per-source misjudgement of depth. Paired differences in whole-life pleasure against the best steady rate,")
    print("  steady at matched share, and the fixed schedule; LIKED against matched steady.")
    bs = best_steady(SEEDS, "pl")
    bsp, scp = per_seed(SEEDS, "pl", pol="steady", r0=bs), per_seed(SEEDS, "pl", pol="schedule")
    for nz, bz in [(0.0, 0.0), (0.03, 0.0), (0.1, 0.0), (0.3, 0.0), (1.0, 0.0), (3.0, 0.0), (0.1, 0.5), (0.1, 1.0), (0.1, 2.0)]:
        def row():
            gr = avg(SEEDS, pol="growth")
            gp, gL = per_seed(SEEDS, "pl", pol="growth"), per_seed(SEEDS, "liked", pol="growth")
            return (f"   NOISE {nz:4.2f} BIAS {bz:3.1f}: pleasure {gr['pl']:+.3f} LIKED {gr['liked']:5.2f} search {gr['search']:4.1%} | "
                    f"vs best steady {pd(bsp, gp)} | vs matched {pd(matched(SEEDS, 'pl'), gp)} (LIKED "
                    f"{pd(matched(SEEDS, 'liked'), gL)}) | vs schedule {pd(scp, gp)}")
        print(with_noise(row, nz, bz)())


def section_stretch(SEEDS):
    print("\n(a') STRETCH: do long jumps pay where liking is sparse nearby? Steady search %g; patches near (< D_FAR = %g) with"
          % (P["R_B"], P["D_FAR"]))
    print("    probability 0.9 (near-dense) or 0.1 (near-sparse); local looks land near, long looks anywhere at x%g cost,"
          % P["FAR_COST"])
    print("    mixed = 30% long; a look that lands on ground already covered finds nothing")
    for lab, nr in [("near-dense", 0.9), ("near-sparse", 0.1)]:
        res = {lk: avg(SEEDS, look=lk, near=nr) for lk in ("local", "mixed", "long")}
        print(f"   {lab:11s} " + " | ".join(f"{lk}: LIKED {r['liked']:5.2f} (acq {r['acq']:4.2f}) pleasure {r['pl']:+.3f}"
                                      for lk, r in res.items()))
        for lk in ("mixed", "long"):
            print(f"   {'':11s} {lk} - local: LIKED " + pd(per_seed(SEEDS, "liked", look="local", near=nr),
                                                      per_seed(SEEDS, "liked", look=lk, near=nr))
                  + ", acquired " + pd(per_seed(SEEDS, "acq", look="local", near=nr), per_seed(SEEDS, "acq", look=lk, near=nr))
                  + ", pleasure " + pd(per_seed(SEEDS, "pl", look="local", near=nr), per_seed(SEEDS, "pl", look=lk, near=nr)))


def section_b(SEEDS):
    print("\n(b) INNER WORK (steady search %g; practice share q of all slots, value 0 while practising; FORGET %g)"
          % (P["R_B"], P["FORGET"]))
    for vn in VNAMES:
        with DU.variant(DU.VARIANTS[vn]):
            print(f"  [{vn}]  q:     " + "".join(f"{x:>9g}" for x in SPLITS))
            for kind in ["general", "domain", "aim"]:
                rs = [avg(SEEDS, inner=kind, q=x) for x in SPLITS]
                print(f"   {kind:8s} LIKED     " + "".join(f"{r['liked']:9.2f}" for r in rs))
                print(f"   {'':8s} acquired  " + "".join(f"{r['acq']:9.2f}" for r in rs))
                print(f"   {'':8s} pleasure  " + "".join(f"{r['pl']:+9.3f}" for r in rs))
                print(f"   {'':8s} late      " + "".join(f"{r['late']:+9.3f}" for r in rs))
                print(f"   {'':8s} dips      " + "".join(f"{r['dips']:9.1%}" for r in rs))
                print(f"   {'':8s} capacity  " + "".join(f"{r['X']:9.2f}" for r in rs))
            b0 = {k: per_seed(SEEDS, k, inner="general", q=0.0) for k in ("liked", "pl", "dips")}
            for kind in ["general", "domain", "aim"]:
                qL = SPLITS[int(np.argmax([avg(SEEDS, inner=kind, q=x)["liked"] for x in SPLITS]))]
                qp = SPLITS[int(np.argmax([avg(SEEDS, inner=kind, q=x)["pl"] for x in SPLITS]))]
                print(f"   {kind:8s} best q for LIKED {qL:g}, for pleasure {qp:g}; q=0.1 vs none: LIKED "
                      + pd(b0["liked"], per_seed(SEEDS, "liked", inner=kind, q=0.1)) + ", pleasure "
                      + pd(b0["pl"], per_seed(SEEDS, "pl", inner=kind, q=0.1)) + ", dips "
                      + pd(b0["dips"], per_seed(SEEDS, "dips", inner=kind, q=0.1)))
    print("  DOM_GAIN (how much faster domain practice trains its one patch), q=0.1, default durability: LIKED / pleasure")
    old = P["DOM_GAIN"]
    cells = []
    for dg in [1.0, 3.0, 10.0]:
        P["DOM_GAIN"] = dg
        r = avg(SEEDS, inner="domain", q=0.1)
        cells.append(f"DOM_GAIN {dg:g}: {r['liked']:5.2f} / {r['pl']:+.3f}")
    P["DOM_GAIN"] = old
    g = avg(SEEDS, inner="general", q=0.1)
    print("   " + " | ".join(cells) + f" | general: {g['liked']:5.2f} / {g['pl']:+.3f}")


def section_curve(SEEDS):
    H2 = 6000
    print(f"\n(b2) Does general inner work stop the curve levelling off? Learned-liked count (l0 < {THETA}, rested liking >= "
          f"{THETA}) every {CURVE_EVERY} slots, mean over seeds, H = {H2}, steady search {P['R_B']:g};")
    print("     '2nd half' = count(H)/count(H/2) - 1")
    for vn in VNAMES:
        with DU.variant(DU.VARIANTS[vn]):
            print(f"  [{vn}]")
            rows = [("no practice", dict(inner="general", q=0.0)), ("general q=0.1", dict(inner="general", q=0.1)),
                    ("general q=0.35", dict(inner="general", q=0.35)),
                    ("general q=0.1, UPKEEP=1 (no forgetting at X=1)", dict(inner="general", q=0.1, up=1.0)),
                    ("domain q=0.1", dict(inner="domain", q=0.1)), ("aim q=0.1", dict(inner="aim", q=0.1)),
                    ("no forgetting (FORGET=0), no practice", dict(inner="general", q=0.0, fg=0.0))]
            for lab, kw in rows:
                old = P["UPKEEP"], P["FORGET"]
                P["UPKEEP"], P["FORGET"] = kw.pop("up", old[0]), kw.pop("fg", old[1])
                cs = np.array([run(seed=s, H=H2, full=True, **kw)["curve"] for s in range(SEEDS)])
                P["UPKEEP"], P["FORGET"] = old
                c = cs.mean(0)
                idx = [3, 7, 11, 15, 19, 23]
                print(f"   {lab:46s} " + " ".join(f"t{(j + 1) * CURVE_EVERY}:{c[j]:5.1f}" for j in idx)
                      + f" | 2nd half {c[-1] / c[len(c) // 2 - 1] - 1:+5.0%}")


# ------------------------------------------------------------ b3: the practice's pleasure side
PX = dict(RESET=1.0)                      # b3: recovery from adaptation x (1 + RESET X) [assumed]
INTR_FRACS = [0.0, 0.25, 0.5]             # b3: practice-slot pleasure, as a fraction of a typical patch slot [assumed]
COMBOS = [                                # label, run kwargs (inner="general"), intrinsic on?
    ("expansion only (finding 23)", dict(), False),
    ("no effect at all (pure cost)", dict(expand=False), False),
    ("reset only", dict(expand=False, reset="R"), False),
    ("intrinsic only", dict(expand=False), True),
    ("both (reset + intrinsic)", dict(expand=False, reset="R"), True),
    ("expansion + both", dict(reset="R"), True),
]


def patch_slot(seeds):
    """Typical patch slot: mean felt value of a non-search slot with no practice (dead slots are 0)."""
    rs = runs(seeds, inner="general", q=0.0)
    return float(np.mean([r["pl"] / (1 - r["search"]) for r in rs]))


def ckw(kw, ref, f, R=None):
    kw = dict(kw)
    if kw.get("reset") == "R":
        kw["reset"] = PX["RESET"] if R is None else R
    if f:
        kw["intr"] = f * ref
    return kw


def b3_variant(args):
    vn, SEEDS = args
    out = []
    with DU.variant(DU.VARIANTS[vn]):
        ref = patch_slot(SEEDS)
        b0 = {k: per_seed(SEEDS, k, inner="general", q=0.0) for k in ("liked", "pl", "acq")}
        out.append(f"  [{vn}]  typical patch slot {ref:.3f}; intrinsic levels "
                   + ", ".join(f"{f:g} -> {f * ref:.3f}" for f in INTR_FRACS[1:]) + "; q:"
                   + "".join(f"{x:>8g}" for x in SPLITS))
        for lab, kw, intr in COMBOS:
            fr = INTR_FRACS[1:] if intr else [0.0]
            if kw.get("reset") and intr:
                fr = INTR_FRACS                      # f = 0 shows the reset (+ expansion) dynamics alone
            for f in fr:
                k2 = ckw(kw, ref, f)
                rs = [avg(SEEDS, inner="general", q=x, **k2) for x in SPLITS]
                name = lab + (f", intrinsic {f:g}" if intr else "")
                out.append(f"   {name:44s} pleasure " + "".join(f"{r['pl']:+8.3f}" for r in rs))
                out.append(f"   {'':44s} LIKED    " + "".join(f"{r['liked']:8.2f}" for r in rs))
                out.append(f"   {'':44s} acquired " + "".join(f"{r['acq']:8.2f}" for r in rs))
                qp = SPLITS[int(np.argmax([r["pl"] for r in rs]))]
                qL = SPLITS[int(np.argmax([r["liked"] for r in rs]))]
                line = (f"   {'':44s} best q for pleasure {qp:g}, for LIKED {qL:g}; q=0.1 vs none: pleasure "
                        + pd(b0["pl"], per_seed(SEEDS, "pl", inner="general", q=0.1, **k2)) + ", LIKED "
                        + pd(b0["liked"], per_seed(SEEDS, "liked", inner="general", q=0.1, **k2)) + ", acquired "
                        + pd(b0["acq"], per_seed(SEEDS, "acq", inner="general", q=0.1, **k2)))
                if not f:                            # break-even intrinsic level for these dynamics
                    be = [(b0["pl"].mean() - r["pl"]) / (ref * r["practice"]) for r in rs[1:]]
                    line += "\n   " + " " * 44 + " break-even intrinsic fraction by q: " + " ".join(
                        f"{x:g}:{b:+.2f}" for x, b in zip(SPLITS[1:], be))
                out.append(line)
        # check: intrinsic pleasure is felt only, so it adds exactly intr x practice share
        r0, r1 = avg(SEEDS, inner="general", q=0.1), avg(SEEDS, inner="general", q=0.1, intr=0.5 * ref)
        out.append(f"   check: expansion only q=0.1, intrinsic 0.5 adds {r1['pl'] - r0['pl']:+.4f} = 0.5 x slot x share "
                   f"{0.5 * ref * r0['practice']:+.4f}; LIKED unchanged {r1['liked'] - r0['liked']:+.2f}")
    return "\n".join(out)


def section_b3(SEEDS, procs):
    import multiprocessing as mp
    print("\n(b3) THE PRACTICE'S PLEASURE SIDE. General practice (share q, steady search %g, FORGET %g) with two extra"
          % (P["R_B"], P["FORGET"]))
    print("     switches: intrinsic = a practice slot is felt as a fraction (0, 1/4, 1/2) of a typical patch slot instead of 0")
    print("     (felt only; choices unchanged); reset = recovery from satiation and adaptation (RHO, EPS) x (1 + %g X), no"
          % PX["RESET"])
    print("     change to entry or upkeep. 'Expansion' = finding 23's entry and upkeep effects. Pleasure = whole-life mean")
    print("     felt value per slot. Break-even intrinsic fraction = the fraction at which practice at share q matches no")
    print("     practice in whole-life pleasure (negative: practice already pays with no intrinsic pleasure).")
    with mp.Pool(procs) as pool:
        for txt in pool.map(b3_variant, [(vn, SEEDS) for vn in VNAMES]):
            print(txt, flush=True)
    print("  RESET strength (reset only, no intrinsic, q=0.1 vs none; default durability): pleasure / LIKED")
    cells = []
    for R in [0.5, 1.0, 3.0, 10.0]:
        a0 = {k: per_seed(SEEDS, k, inner="general", q=0.0) for k in ("pl", "liked")}
        k2 = dict(expand=False, reset=R)
        cells.append(f"RESET {R:g}: " + pd(a0["pl"], per_seed(SEEDS, "pl", inner="general", q=0.1, **k2)) + " / "
                     + pd(a0["liked"], per_seed(SEEDS, "liked", inner="general", q=0.1, **k2)))
    print("   " + "\n   ".join(cells))


def b3_world(args):
    wi, vn = args
    _CACHE.clear()
    rng = np.random.default_rng(9300 + wi)
    R = PX["RESET"] * 3.0 ** np.random.default_rng(9400 + wi).uniform(-1, 1)
    with DU.variant(DU.VARIANTS[vn]), ST.perturbed(P, rng, ROB_KEYS, 3.0):
        P["R_HI"] = max(P["R_HI"], P["R_LO"])
        ref = patch_slot(NS)
        p0, L0 = m1("pl", inner="general", q=0.0), m1("liked", inner="general", q=0.0)
        g = lambda key, **kw: m1(key, inner="general", q=0.1, **kw)  # noqa: E731
        ex = avg(NS, inner="general", q=0.1)
        be_ex = (p0 - ex["pl"]) / (ref * ex["practice"])
        rr = avg(NS, inner="general", q=0.1, expand=False, reset=R)
        be_rb = (p0 - g("pl", reset=R)) / (ref * ex["practice"])
        out = [g("pl", expand=False, reset=R) - p0,
               L0 - g("liked", expand=False, reset=R) + 1e-9,
               g("liked") - g("liked", expand=False, reset=R),
               0.5 - be_ex, 0.5 - be_rb,
               g("pl", reset=R, intr=0.25 * ref) - p0,
               rr["pl"] + 0.25 * ref * rr["practice"] - p0,
               be_ex, be_rb]
    _CACHE.clear()
    return out


B3_TESTS = ["reset only (no intrinsic) q=0.1 raises whole-life pleasure",
            "reset only q=0.1 does not raise LIKED (ties count)",
            "expansion only raises LIKED more than reset only (q=0.1)",
            "expansion only q=0.1 breaks even below intrinsic 1/2",
            "expansion + reset q=0.1 breaks even below intrinsic 1/2",
            "expansion + both (intrinsic 1/4) q=0.1 raises pleasure",
            "both, no expansion (intrinsic 1/4) q=0.1 raises pleasure"]


def section_b3_rob(NW, procs):
    import multiprocessing as mp
    print(f"\n(b3 robustness) Invented parameters redrawn as in (c) (same worlds), RESET redrawn within 3x of {PX['RESET']:g};")
    print(f"   {NW} worlds, {NS} seeds each")
    with mp.Pool(procs) as pool:
        res = {vn: np.array(pool.map(b3_world, [(w_, vn) for w_ in range(NW)])) for vn in VNAMES}
    print(f"   {'test (holds = share of worlds > 0)':66s}" + "".join(f" | {vn:30s}" for vn in VNAMES))
    for j, name in enumerate(B3_TESTS):
        cells = []
        for vn in VNAMES:
            v = res[vn][:, j]
            cells.append(f"{100 * np.mean(v > 1e-12):3.0f}% (tie {100 * np.mean(np.abs(v) <= 1e-12):2.0f}%) med {np.median(v):+.3f}")
        print(f"   {name:66s}" + "".join(f" | {c:30s}" for c in cells))
    for j, name in [(7, "break-even intrinsic fraction, expansion only"), (8, "break-even intrinsic fraction, expansion + reset")]:
        print(f"   {name:66s}" + "".join(
            f" | median {np.median(res[vn][:, j]):+.2f} (IQR {np.percentile(res[vn][:, j], 25):+.2f}"
            f" to {np.percentile(res[vn][:, j], 75):+.2f})" for vn in VNAMES))


# ------------------------------------------------------------ t: contentment traps
# Mechanism strengths [assumed]: (a) adaptation rate per use toward TP["REF"]; (b) status-quo premium and
# felt cost per trial slot; (c) the search gate. World facts (adaptation, exit cost) stay on in the benchmark;
# decision habits (gate, premium) are what the benchmark drops.
TA = dict(adapt=0.01)
TB = dict(sq=0.3, exit=0.2)
MECHS = [("none", {}), ("(a) adaptation", TA), ("(b) leaving costs", TB), ("(c) gate, good enough", dict(gate="abs")),
         ("(c') gate, no drop (rel)", dict(gate="rel")), ("(a)+(b)", {**TA, **TB}),
         ("(a)+(c)", {**TA, "gate": "abs"}), ("(b)+(c)", {**TB, "gate": "abs"}), ("(a)+(b)+(c)", {**TA, **TB, "gate": "abs"}),
         ("(a)+(c')", {**TA, "gate": "rel"}),
         ("leave rule", dict(ntry=1)), ("leave rule + (a)", dict(ntry=1, **TA)),
         ("never search", dict(r0=0.0)), ("never search + (a)", dict(r0=0.0, **TA))]
ABC = {**TA, **TB, "gate": "abs"}
ESCAPES = [("none", {}), ("scheduled floor 0.02", dict(floor=0.02)), ("growth dial (finding 22)", dict(grow_esc=True)),
           ("inner work q=0.1 (finding 23)", dict(inner="general", q=0.1)),
           ("prompts every 150 (company)", dict(prompt=150)), ("prompts + floor", dict(prompt=150, floor=0.02))]


def bench_kw(kw):
    """The benchmark in the same world: committed returns, steady search R_B, absolute adoption, no gate;
    the world facts (adaptation, exit cost) kept."""
    return {k: v for k, v in kw.items() if k in ("adapt", "exit")}


def trap_stats(seeds, kw):
    late = per_seed(seeds, "late", **kw)
    bl = per_seed(seeds, "late", pol="steady", r0=P["R_B"], **bench_kw(kw))
    gap = bl - late
    stuck = gap >= TP["DELTA"]
    content = late >= TP["G"]
    return dict(late=late, bench=bl, gap=gap, trap=np.mean(stuck & content), rut=np.mean(stuck & ~content))


def trow(lab, seeds, kw):
    r, t = avg(seeds, **kw), trap_stats(seeds, kw)
    se = t["gap"].std(ddof=1) / np.sqrt(len(t["gap"]))
    return (f"   {lab:32s} late {r['late']:+.3f} (bench {t['bench'].mean():+.3f}, depth {t['gap'].mean():+.3f} ± {se:.3f})"
            f" | quiet trap {t['trap']:4.0%} felt rut {t['rut']:4.0%} | LIKED {r['liked']:5.2f} home {r['home']:4.0%}"
            f" search {r['search']:5.1%} adopted {r['adopted']:5.1f} | whole-life {r['pl']:+.3f}")


def t_variant(args):
    vn, SEEDS = args
    out = []
    with DU.variant(DU.VARIANTS[vn]):
        out.append(f"  [{vn}] mechanisms")
        for lab, kw in MECHS:
            out.append(trow(lab, SEEDS, dict(pol="steady", r0=P["R_B"], **kw) if "r0" not in kw else dict(pol="steady", **kw)))
        out.append(f"  [{vn}] escapes, added to (a)+(b)+(c)")
        for lab, kw in ESCAPES:
            out.append(trow(lab, SEEDS, dict(pol="steady", r0=P["R_B"], **ABC, **kw)))
        out.append(f"  [{vn}] escapes, added to (a)+(c)")
        for lab, kw in ESCAPES[1:5]:
            out.append(trow(lab, SEEDS, dict(pol="steady", r0=P["R_B"], **TA, gate="abs", **kw)))
    return "\n".join(out)


def section_t(SEEDS, PROCS=2):
    print("\n(t) CONTENTMENT TRAPS. A trap = the forager's long-run (last third) pleasure is at least DELTA = %g per slot below"
          % TP["DELTA"])
    print("    the benchmark in the same world (committed returns, steady search %g, adoption by cue alone, no gate; world"
          % P["R_B"])
    print("    facts kept: adaptation and exit cost), AND its own long-run felt pleasure is at or above the good-enough bar")
    print("    G = %g (it doesn't feel bad: 'quiet trap'). Stuck but below G = 'felt rut'. Depth = benchmark - own late"
          % TP["G"])
    print("    pleasure (paired ± SE). home = share of last-third exploit slots on the original familiar sources.")
    print("    Mechanisms: (a) liking of what you use adapts up toward REF %g at rate %g per use (felt: real pleasure);"
          % (TP["REF"], TA["adapt"]))
    print("    (b) adopt only if the cue beats the status quo (habitat average E) by %g, and each trial slot costs %g felt;"
          % (TB["sq"], TB["exit"]))
    print("    (c) search (share %g) only while the fast average of felt pleasure is below G; (c') only while it is %g below"
          % (P["R_B"], TP["REL_DROP"]))
    print("    its own slow average (finding 22's pleasure dial with its floor removed).")
    import multiprocessing as mp
    with mp.Pool(PROCS) as pool:
        for txt in pool.map(t_variant, [(vn, SEEDS) for vn in VNAMES]):
            print(txt, flush=True)
    print("  Sweeps (default durability):")
    base = dict(pol="steady", r0=P["R_B"])
    old = dict(TP)
    for G in [0.5, 0.7, 1.0, 1.3, 1.6, 2.0]:
        TP["G"] = G
        c, ac = avg(SEEDS, gate="abs", **base), avg(SEEDS, gate="abs", **TA, **base)
        print(f"   G {G:3.1f}: (c) late {c['late']:+.2f} LIKED {c['liked']:4.1f} home {c['home']:4.0%} | (a)+(c) late "
              f"{ac['late']:+.2f} LIKED {ac['liked']:4.1f} home {ac['home']:4.0%}  (benchmarks {avg(SEEDS, **base)['late']:+.2f}"
              f" / {avg(SEEDS, **TA, **base)['late']:+.2f})")
    TP.update(old)
    for ref in [0.3, 0.45, 0.6, 0.9]:
        TP["REF"] = ref
        ac, b = avg(SEEDS, gate="abs", **TA, **base), avg(SEEDS, **TA, **base)
        st = avg(SEEDS, pol="steady", r0=0.0, **TA)
        print(f"   REF {ref:4.2f}: (a)+(c) late {ac['late']:+.2f} LIKED {ac['liked']:4.1f} home {ac['home']:4.0%} | never search + (a)"
              f" {st['late']:+.2f} | benchmark {b['late']:+.2f}")
    TP.update(old)
    for ad in [0.001, 0.003, 0.01, 0.03]:
        ac = avg(SEEDS, gate="abs", adapt=ad, **base)
        print(f"   adapt {ad:5.3f}: (a)+(c) late {ac['late']:+.2f} LIKED {ac['liked']:4.1f} home {ac['home']:4.0%}")
    for sq, ex in [(0.1, 0.1), (0.3, 0.2), (0.6, 0.4), (1.0, 0.6)]:
        rb, ra = trap_stats(SEEDS, dict(sq=sq, exit=ex, **base)), trap_stats(SEEDS, dict(sq=sq, exit=ex, **TA, **base))
        lb, la = avg(SEEDS, sq=sq, exit=ex, **base), avg(SEEDS, sq=sq, exit=ex, **TA, **base)
        print(f"   premium {sq:3.1f} exit {ex:3.1f}: (b) depth {rb['gap'].mean():+.2f} LIKED {lb['liked']:4.1f} | (a)+(b) depth"
              f" {ra['gap'].mean():+.2f} LIKED {la['liked']:4.1f} home {la['home']:4.0%}")
    for fl in [0.005, 0.01, 0.02, 0.05]:
        t = trap_stats(SEEDS, dict(floor=fl, **ABC, **base))
        print(f"   floor {fl:5.3f} on (a)+(b)+(c): depth {t['gap'].mean():+.2f}, quiet trap {t['trap']:4.0%}")
    for pe in [50, 150, 500]:
        t = trap_stats(SEEDS, dict(prompt=pe, **ABC, **base))
        print(f"   prompt every {pe:3d} on (a)+(b)+(c): depth {t['gap'].mean():+.2f}, quiet trap {t['trap']:4.0%}")
    for q in [0.1, 0.3]:
        t = trap_stats(SEEDS, dict(inner="general", q=q, **ABC, **base))
        print(f"   inner work q={q:g} on (a)+(b)+(c): depth {t['gap'].mean():+.2f}, quiet trap {t['trap']:4.0%}")


T_KEYS = ["G", "REF", "PROMPT"]


def t_world(args):
    wi, vn = args
    _CACHE.clear()
    rng, r2 = np.random.default_rng(9300 + wi), np.random.default_rng(9500 + wi)
    f = lambda: 3.0 ** r2.uniform(-1, 1)  # noqa: E731
    ta, tb = dict(adapt=TA["adapt"] * f()), dict(sq=TB["sq"] * f(), exit=TB["exit"] * f())
    with DU.variant(DU.VARIANTS[vn]), ST.perturbed(P, rng, ROB_KEYS, 3.0), ST.perturbed(TP, r2, T_KEYS, 3.0):
        P["R_HI"] = max(P["R_HI"], P["R_LO"])
        b = dict(pol="steady", r0=P["R_B"])
        pr = int(round(TP["PROMPT"]))
        d = lambda **kw: float(trap_stats(NS, dict(b, **kw))["gap"].mean())  # noqa: E731
        abc = dict(ta, **tb, gate="abs")
        dc, dac, dabc = d(gate="abs"), d(gate="abs", **ta), d(**abc)
        out = [TP["DELTA"] - d(**ta), TP["DELTA"] - d(**tb), dc - TP["DELTA"], dc, dac - dc,
               m1("home", gate="abs", **ta, **b) - m1("home", gate="abs", **b),
               m1("late", **abc, **b) - TP["G"],
               abs(m1("late", gate="abs", **b) - m1("late", **b)) - abs(m1("late", gate="abs", **b) - TP["G"]),
               dabc / 2 - d(floor=0.02, **abc), dabc / 2 - d(grow_esc=True, **abc),
               dabc / 2 - d(prompt=pr, **abc), dabc / 2 - d(inner="general", q=0.1, **abc),
               m1("liked", ntry=1, **b) - m1("liked", ntry=1, **ta, **b),
               m1("liked", **b) - m1("liked", **ta, **b)]
    _CACHE.clear()
    return out


T_TESTS = ["(a) adaptation alone: no trap (depth < DELTA)",
           "(b) leaving costs alone: no trap (depth < DELTA)",
           "(c) gate alone: a trap (depth >= DELTA)",
           "(c) gate alone: lower long-run pleasure than the benchmark",
           "(a)+(c) deeper than (c) alone",
           "(a)+(c) stays home more than (c) alone",
           "(a)+(b)+(c) feels fine: long-run pleasure >= G",
           "(c): long-run pleasure nearer G than the benchmark",
           "escape: floor 0.02 at least halves the (a)+(b)+(c) depth",
           "escape: growth dial at least halves it",
           "escape: prompts (every PROMPT slots) at least halve it",
           "escape: inner work q=0.1 at least halves it",
           "(a) under the leave rule lowers LIKED (finding 13's mechanism)",
           "(a) under committed returns lowers LIKED"]


def section_t_rob(NW, procs):
    import multiprocessing as mp
    print(f"\n(t robustness) Invented parameters redrawn as in (c) (same worlds); G, REF, PROMPT and the mechanism strengths")
    print(f"   (adapt, premium, exit) also redrawn within 3x; DELTA fixed. {NW} worlds, {NS} seeds each")
    with mp.Pool(procs) as pool:
        res = {vn: np.array(pool.map(t_world, [(w_, vn) for w_ in range(NW)])) for vn in VNAMES}
    print(f"   {'test (holds = share of worlds > 0)':66s}" + "".join(f" | {vn:30s}" for vn in VNAMES))
    for j, name in enumerate(T_TESTS):
        cells = []
        for vn in VNAMES:
            v = res[vn][:, j]
            cells.append(f"{100 * np.mean(v > 1e-12):3.0f}% (tie {100 * np.mean(np.abs(v) <= 1e-12):2.0f}%) med {np.median(v):+.3f}")
        print(f"   {name:66s}" + "".join(f" | {c:30s}" for c in cells))


def sessions_variant(args):
    vn, seeds, ses = args
    global SESSION
    SESSION = ses
    with DU.variant(DU.VARIANTS[vn]):
        sc = {k: per_seed(seeds, k, pol="schedule") for k in ("pl", "liked", "search", "adopted")}
        g = {k: per_seed(seeds, k, pol="growth") for k in ("pl", "liked", "search")}
        pdl = {k: per_seed(seeds, k, pol="pleasure") for k in ("pl", "liked")}
        bs = best_steady(seeds, "pl")
        bsp = per_seed(seeds, "pl", pol="steady", r0=bs)
        mt = {k: matched(seeds, k) for k in ("pl", "liked")}
    return (f"  [{vn}] sessions {ses:5s}: schedule LIKED {sc['liked'].mean():5.2f} pleasure {sc['pl'].mean():+.3f} "
            f"search {sc['search'].mean():4.1%} adopted {sc['adopted'].mean():5.1f} | growth LIKED {g['liked'].mean():5.2f} "
            f"pleasure {g['pl'].mean():+.3f} search {g['search'].mean():4.1%}\n"
            f"      growth - schedule: pleasure {pd(sc['pl'], g['pl'])}, LIKED {pd(sc['liked'], g['liked'])}\n"
            f"      schedule - pleasure dial: pleasure {pd(pdl['pl'], sc['pl'])}\n"
            f"      growth - pleasure dial: LIKED {pd(pdl['liked'], g['liked'])}; growth - best steady ({bs:g}): pleasure "
            f"{pd(bsp, g['pl'])}; growth - matched: pleasure {pd(mt['pl'], g['pl'])}, LIKED {pd(mt['liked'], g['liked'])}")


if __name__ == "__main__" and [a for a in sys.argv[1:] if a != "--first-find"] == ["sessions"]:
    import multiprocessing as mp
    T0 = time.time()
    SEEDS = int(os.environ.get("HX_SEEDS", 100))
    print(__doc__.split("\n")[0])
    print(f"Sessions only (finding 22): the fixed schedule's sessions run in full (default since Dec 2026) or stop at the")
    print(f"first adoption (the earlier rule). {SEEDS} paired seeds per durability variant; paired differences ± SE.")
    with mp.Pool(int(os.environ.get("HX_PROCS", 2))) as pool:
        for line in pool.map(sessions_variant, [(vn, SEEDS, ses) for vn in VNAMES for ses in ("first", "full")]):
            print(line, flush=True)
    print(f"   [{time.time() - T0:.0f}s]")
elif __name__ == "__main__" and [a for a in sys.argv[1:] if a != "--first-find"] == ["traps"]:
    T0 = time.time()
    SEEDS = int(os.environ.get("HX_SEEDS", 20))
    NW = int(os.environ.get("HX_WORLDS", 20))
    PROCS = int(os.environ.get("HX_PROCS", 2))
    print(__doc__.split("\n")[0])
    print("Part (t) only: contentment traps. Run with the argument 'traps'.")
    print("Invented parameters:", ", ".join(f"{k}={v:g}" for k, v in P.items()), f"NOISE={NOISE} BIAS={BIAS} THETA={THETA}")
    print(f"New (t): {', '.join(f'{k}={v:g}' for k, v in TP.items())}; (a) {TA}; (b) {TB}; {SEEDS} seeds;"
          f" durability variants {DU.VARIANTS}")
    section_t(SEEDS, PROCS)
    print(f"   [{time.time() - T0:.0f}s]", flush=True)
    section_t_rob(NW, PROCS)
    print(f"   [{time.time() - T0:.0f}s]")
elif __name__ == "__main__" and [a for a in sys.argv[1:] if a != "--first-find"] == ["pleasure"]:
    T0 = time.time()
    SEEDS = int(os.environ.get("HX_SEEDS", 20))
    NW = int(os.environ.get("HX_WORLDS", 20))
    PROCS = int(os.environ.get("HX_PROCS", 2))
    print(__doc__.split("\n")[0])
    print("Part (b3) only: the pleasure side of general inner work. Run with the argument 'pleasure'.")
    print("Invented parameters:", ", ".join(f"{k}={v:g}" for k, v in P.items()), f"NOISE={NOISE} BIAS={BIAS} THETA={THETA}")
    print(f"New (b3): RESET={PX['RESET']:g}, intrinsic fractions {INTR_FRACS}; {SEEDS} seeds; durability variants {DU.VARIANTS}")
    section_b3(SEEDS, PROCS)
    print(f"   [{time.time() - T0:.0f}s]", flush=True)
    section_b3_rob(NW, PROCS)
    print(f"   [{time.time() - T0:.0f}s]")
elif __name__ == "__main__":
    import multiprocessing as mp
    T0 = time.time()
    SEEDS = int(os.environ.get("HX_SEEDS", 20))
    NW = int(os.environ.get("HX_WORLDS", 20))
    print(__doc__.split("\n")[0])
    print(f"Acquired-taste fit reused: A1={AT.A1:.2f} s1={AT.S1:.2f} a0={AT.A0:.3f}")
    print("Invented parameters:", ", ".join(f"{k}={v:g}" for k, v in P.items()), f"NOISE={NOISE} BIAS={BIAS} THETA={THETA}")
    print(f"World: {FAM} familiar sources, {NPATCH} patches x {NPER} candidates; {SEEDS} seeds (each redraws the world);"
          f" durability variants {DU.VARIANTS} (hx_durability, refit)")
    ws = [world(s) for s in range(SEEDS)]
    Uc = np.concatenate([x["l0"][FAM:] + np.array([AT.params(k)[0] * HD.phi(k, P["GAP"]) for k in x["K"][FAM:]]) for x in ws])
    l0c = np.concatenate([x["l0"][FAM:] for x in ws])
    nc = NPATCH * NPER
    print(f"  per world: easy (l0>=0) {np.mean(l0c >= 0) * nc:.1f}, acquirable (l0<0, U>={THETA}) "
          f"{np.mean((l0c < 0) & (Uc >= THETA)) * nc:.1f}, never liked {np.mean(Uc < THETA) * nc:.1f} of {nc}")
    section_a(SEEDS)
    print(f"   [{time.time() - T0:.0f}s]", flush=True)
    section_stretch(SEEDS)
    section_b(SEEDS)
    print(f"   [{time.time() - T0:.0f}s]", flush=True)
    section_curve(SEEDS)
    print(f"   [{time.time() - T0:.0f}s]", flush=True)
    print(f"\n(c) Robustness: invented parameters redrawn log-uniformly within 3x (hx_stats.perturbed), {NW} worlds, {NS} seeds")
    print("   each, the same worlds for every test and durability variant; THETA, H and each variant's acquired-taste fit fixed")
    print("   Redrawn:", ", ".join(ROB_KEYS))
    with mp.Pool(int(os.environ.get("HX_PROCS", 2))) as pool:
        res = {vn: np.array(pool.map(rob_world, [(w_, vn) for w_ in range(NW)])) for vn in VNAMES}
    print(f"   {'test (holds = share of worlds > 0)':66s}" + "".join(f" | {vn:30s}" for vn in VNAMES))
    for j, (name, _) in enumerate(TESTS):
        cells = []
        for vn in VNAMES:
            v = res[vn][:, j]
            cells.append(f"{100 * np.mean(v > 1e-12):3.0f}% (tie {100 * np.mean(np.abs(v) <= 1e-12):2.0f}%) med {np.median(v):+.3f}")
        print(f"   {name:66s}" + "".join(f" | {c:30s}" for c in cells))
    print(f"   [{time.time() - T0:.0f}s]")
