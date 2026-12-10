"""Combined model: do the headline results survive when the mechanisms interact?

One agent, one shared parameter set P, T periods of SLOTS uses each. Sources by kind:
  sensory (profile, satiety spills within a profile), skill (liking grows while structure
  remains), sensitizing (liking multiplier rises with regular use), material (passive),
  relief (deficit D; also clean relief of distress S), social (a person: closeness, battery,
  shared relief, loss with convex grief), feed (passive, salient, no competence),
  numb (fast relief, capacity cost, opponent-process rebound), acquired (Berlyne two-factor,
  calibrated to Szpunar 2004), practice (meditation: trains equanimity e / concept release cr).
Opt-in, off by default: felt craving (tension, ref_infl; hx_craving.py); flattened or more vivid
  liking and careless choice (flat, vivid, flat_choice; hx_equanimity.py); anticipated growth
  (ant = weight; hx_choice_mix.py): liking adds the rise in rested liking one more use would bring
  over the LP horizon, for skill, sensitizing AND acquired sources, in place of the flat curiosity
  bonus, and the acquired taste joins the free-choice pool before its scheduled trials end.
  Medium (hx_medium.py; parameters in PMED, kept out of P and PM so this script's output is unchanged):
  acts (a list of named sources with a 7-feature medium profile, replacing the default world),
  work (a non-optional daily load with its own profile), force (named sources scheduled first),
  probe_at (record felt yields after that period's work), and two rival mechanisms:
  medA  shared-feature satiation: each use (and each slot of work) also wears every other source
        by SPILL * K * drop, K a Gaussian kernel on the weighted profile distance;
  medB  shared resource: a directed-attention battery da, drained by demanding uses (feature
        "attention") whatever their other features, restored by low-demand uses (detachment) and
        overnight; making (low "direction") adds vigor, which offsets fatigue. Felt yield of a use
        is multiplied by 1 - CAP * demand * (1 - da) * (1 - vigor).
Switchable modules from the forager scripts (findings 13-24), all off by default; with every one off
  the model, its random draws and its saved results are unchanged. Parameters in PM, not P; each
  module's defaults are the settings its finding used, converted to periods where needed (a period is
  SLOTS = 3 slots). See MODULES below for the switches and EXTENSION POINTS for adding more.
Opt-in, off by default (hx_anticipation.py): savoring and dread (savor = L, dread = weight): a use
  scheduled every k periods (cfg sched) is anticipated in each of the min(k, L) periods before it,
  ANT * cached value per period, negative values (dread) weighted by dread; replaces the same-period
  ANT credit for planned uses, which unscheduled plans (relief, social, numbing habit) then lose.
Opt-in, off by default (hx_equanimity_skill.py): equanimity as a costly skill (esk = dict): a practice
  policy takes one slot per practiced period (worth `value`, default 0), trains its own capacity
  XE += gain*g(S)*c*(cap-XE) (st["XE"], separate from the inner-work module's st["X"]), which decays by
  `decay` per unpracticed period; XE is aimed at calm (it IS e), expansion (acquired taste's initial
  dislike x (1-0.5XE); learning on skill, sensitizing, acquired x (1+0.5XE)) or needing less (reference
  points x (1-0.5XE) where shortfalls are scored), or nothing (aim none: the time cost alone).
Felt yield of a use = g(S) * capacity * dull * attention(arousal, S, e) * base + competence.
  dull = 1 - K0*x*(1-cr) (categorizing load from expertise x) dulls positives AND felt suffering.
  attention = engagement(a) * (1+0.3a) / (1 + CAPT*S*(1-e)*(1+a))   (capture, inverted U)
Value per period = sum gain(y - R_kind) (shortfalls x LOSS; relief/numb exempt) + relief
  + calm carryover + anticipation (planned uses) + fit - LAM * S*(1-e)*dull*(1+0.3a).
Choice per free slot: with prob pi the urge picks (salience * motivation * (cached v + sensitization)),
  otherwise liking picks (true expected felt yield). Schedules (plans) take slots first.
Calibrated: LAM=LOSS=2 (Brown et al. 2024 loss aversion 1.8-2.1); phi by kind
(adaptation_by_domain.md); acquired-taste A1=3.0, s1=1.46, a0=0.157 (hx_acquired_taste fit);
2-5 close ties (Dunbar). Everything else: the most common value across the scripts, or invented.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hx_acquired_taste as AT  # noqa: E402  (calibrated complexity forms for the candidate tastes)

P = dict(T=300, SLOTS=3, LAM=2.0, LOSS=2.0, K_REF=0.03, REC=0.25, SPILL=0.5, MOTF=2.0, GS=0.3,
         PHI=dict(material=0.9, sensory=0.5, social=0.2, skill=0.15, sensitizing=0.2, feed=0.5,
                  acquired=0.5, practice=0.15),
         ALPHA=dict(sensory=0.30, social=0.20, skill=0.20, sensitizing=0.15, feed=0.05, practice=0.10),
         FADE=0.05, INFLOW=0.02, SHOCK_P=0.03, SHOCK=(0.5, 2.0),
         RHO_C=0.15, RHO_P=0.10, RHO_N=0.30, MU=0.05, PSI=0.05, REB=0.15, BUILD=0.3,
         CAPT=0.15, K0=0.6, X0=0.5, COMP=0.15, ANT=0.1, ETA=0.5, WDECAY=0.1,
         SAL=dict(material=1.0, sensory=1.0, social=0.7, skill=0.6, sensitizing=0.7, relief=1.0,
                  feed=1.6, numb=1.3, acquired=0.5, practice=0.5),
         SENS=dict(feed=0.2, numb=0.3, relief=0.0), SENS0=0.1,
         AMP=1.3, BUNDLE=0.4, AUT=0.3, GROW=0.08, CDECAY=0.01, RHO_SH=0.15, RHO_AL=0.03,
         CONFLICT=0.03, IMPORT=0.027, Q=0.004, GRIEF=10.0, DRAIN=0.25, RECH=0.25, B_LOW=0.3, OVER=0.6,
         GAMMA=1.0,         ACQ_A=2.0, ACQ_SIG=4.38, ACQ_a=0.052, ACQ_L0=-0.5, ACQ_N=60, C0=0.8, LP=10.0)
ACTIVE = {"skill", "social", "sensitizing", "practice"}
# Medium hooks (hx_medium.py). Feature order and meaning, 0..1 (from Claude; invented scales):
#   eyes (near focus / screen light), body (1 = sedentary), attention (1 = directed),
#   arousal, symbolic (words and ideas vs sensation), direction (1 = consuming, 0 = making),
#   company (1 = alone).
DIMS = ("eyes", "body", "attention", "arousal", "symbolic", "direction", "company")
PMED = dict(WM=0.25, SPILL=0.5, WORK_ALPHA=0.3,                # (A) kernel width, spill share, work wear
          DRAIN=0.2, DETACH=0.15, NIGHT=0.5, CAP=0.7,           # (B) battery per slot-equivalent
          MASTERY=0.1, VDECAY=0.5,                              # (B) vigor from making
          WDIM=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0))             # (A) kernel weight per feature


def kern(a, b, w, norm=None):
    """Medium similarity in [0, 1]: Gaussian in the weighted mean squared feature distance.
    norm fixes the divisor (default: the weights' sum), so a feature can be dropped (weight 0)
    without the others counting for more."""
    w = np.asarray(w, float)
    d2 = float(np.sum(w * (np.asarray(a) - np.asarray(b)) ** 2) / (norm or w.sum()))
    return float(np.exp(-d2 / (2 * PMED["WM"] ** 2)))


def med_wear(W, prof, drop, cfg, skip=None):
    """(A) A use (or a slot of work) with profile prof wears every other profiled source."""
    w = cfg.get("wdim", PMED["WDIM"])
    for o in W:
        if o is not skip and o.get("med") is not None:
            o["h"] -= PMED["SPILL"] * kern(prof, o["med"], w, cfg.get("wnorm")) * drop * o["h"]


def med_battery(st, prof, load=1.0):
    """(B) Demand drains the battery; low demand detaches (restores); making adds vigor."""
    d = prof[2]
    st["da"] = min(1.0, max(0.0, st["da"] - load * (PMED["DRAIN"] * d - PMED["DETACH"] * (1 - d))))
    st["vig"] = min(0.9, st["vig"] + load * PMED["MASTERY"] * (1 - prof[5]))
EXEMPT = {"relief", "numb"}
g = lambda S: np.exp(-P["GS"] * S)        # distress numbs liking; p(S) = g(S) blocks learning

# ------------------------------------------------------------------ MODULES (all off by default)
# Candidate tastes are acquired-kind sources with their own complexity K (hx_acquired_taste forms:
# A_K, sig_K, a_K, d_K) and starting liking l0; everything below acts on them unless stated.
#   cands=N        N candidate tastes. Without `discover`: hx_foraging's habitat (CAND_K 6, l0 = -CAND_L0
#                  x U(0.25, 1.75)), all known. With `discover`: hx_discovery's plane (NPATCH x NPER at
#                  distance R_MIN..R_MAX, l0 = L_NEAR - SLOPE d + noise, patch complexity D_CAND_K).
#   forage        "leave" (default): one sampling try per found candidate, then hx_combined's own liking
#                  chooser decides (the myopic stand-in for the MVT leave rule, as in hx_consistency).
#                  "returns": N_TRY committed tries, one every GAP periods, MAXTRIAL open at once, then the
#                  liking chooser (hx_foraging B). "returns_best": returns only for the find with the best
#                  first try so far (hx_axes). n_try overrides N_TRY. ant (existing hook) now covers them.
#   upkeep        None | "forget" (unused capital fades, LAM0 per slot; hx_digestion_budget, hx_drift) |
#                  "units" | "skills" (forgetting plus a budget: over CAP, all capital decays faster).
#                  Applies to candidates and to the skill source's learned liking (struct is returned).
#   discover      None | "schedule" (a session every SEARCH_EVERY periods of MAXLOOK looks; every look by
#                  default, or stop at the first adoption with session="first", the pre-Dec 2026 rule;
#                  hx_discovery steady) | "bored" (a session only when no known source
#                  scores >= the habitat average E; hx_discovery mvt) | ("steady", r) | "dial_growth" |
#                  "dial_pleasure" (search share r(t); hx_search_inner). A look costs LOOK slots (dead
#                  time, value 0) and draws one unfound candidate: channel "browse" (random; cue = eventual
#                  liking + noise) or "narrow" (ranked by a mix of present and eventual liking).
#   drift         d: candidates' and sensory sources' liking walks (OU, QSD, DTHETA x d), jumps (JUMP x d)
#                  and candidates close (DEATH x d) and are replaced by new ones (hx_drift).
#   cand_K, cand_l0  a given portfolio instead of a draw: every candidate has this K and l0 (finding 14).
#   cofor         (w, p): share w of sensory sources and candidates are SHARED, the rest RIVAL; others
#                  spend share p of their time on feeds. Rival yield x (1+CROWD)/(1+CROWD(1-p)); shared
#                  yield follows partners' turnout with an Allee threshold, and shared learning scales with
#                  turnout (TEACH) (hx_coforager).
#   vary          s: each sensory use is a new item drawn at spread s around the liked centre (units of the
#                  liking width VQ): liking x VQ^2/(VQ^2+s^2), the satiation deficit seen x VW^2/(VW^2+2s^2)
#                  (the expectations of hx_variation's Gaussian liking and satiation kernels in 2-D).
#   memory        (mode, log): mode "poor" | "good" forgetting hazard M/(1+STAB F) per unused slot for
#                  candidates; a forgotten one is off the menu and its committed tries end; P_SPONT chance
#                  of recall. log None | "liked" | "try": every LOG_GAP slots liked entries (and, with
#                  "try", candidates with open tries, which are then never forgotten) come back (hx_memory).
#   engage        True: a candidate use teaches fully only if engaged (not background, and the attention
#                  budget C >= 1, refilled ENG_R (1 - S/5) per period up to CMAX); else PASS (hx_engagement).
#   push          True: social bridge, + BPUSH exp(-uses/N_SOC) to a candidate's predicted value (choice
#                  only; hx_bridges social).
#   practice      new orders "X" (general inner work: trains X; candidates' first dislike x (1 - ENTRY X),
#                  forgetting x (1 - UPKEEP X)), "N" (aimed at needing less: + AIM X per slot, felt only),
#                  "0" (a practice with no effect). expand=False keeps X but drops entry/upkeep; reset=True
#                  speeds every recovery clock by (1 + RESET X); pjoy sets a practice slot's felt value
#                  (None: hx_combined's own practice yield) (hx_search_inner a/b/b3).
# EXTENSION POINTS for modules still on branches: add the switch to the docs above, its parameters to
# PM, its per-use effect in _use_module(), its per-period effect in _period_module(), and any change
# to what a candidate is worth in _cand_base(); keep every effect behind `if cfg.get(<switch>)`.
PM = dict(
    NCAND=4, CAND_K=6.0, CAND_L0=0.6,                     # hx_foraging candidates
    N_TRY=12, GAP=2, MAXTRIAL=3, TRIAL_SLOTS=1,           # returns: 12 tries every 2 periods (6 slots; hx_foraging 4)
    THETA=0.3, CHECK=10,                                  # LIKED: rested liking >= THETA at every CHECK-period
                                                          #   checkpoint of the last third (hx_discovery)
    NPATCH=12, NPER=5, R_MIN=0.3, R_MAX=4.0, PATCH_SD=0.3, D_CAND_K=2.0,   # hx_discovery plane
    L_NEAR=0.8, SLOPE=0.7, L_SD=0.2, ADOPT=0.3, N_CUE=0.6, N_AI=0.2, BETA=0.7,
    LOOK=3, MAXLOOK=8, SEARCH_EVERY=33,                   # look = 3 slots; session every ~100 slots
    R_LO=0.02, R_HI=0.2, SIG_RATE=0.05, P_SLOW=0.005, P_DROP=0.2, G_REF=0.05, NOISE=0.1, EMA=0.02,
    LAM0=0.002, LAMB=0.02, CAP_U=40.0, CAP_N=3.0, S_SKILL=5.0,   # upkeep (per slot)
    DEATH=0.0005, QSD=0.3, DTHETA=0.001, JUMP=0.0005,     # drift (per slot)
    CROWD=1.0, N_PART=8.0, BASE_ATT=0.6, ATHR=2.0, HILL=4.0, ADJ=0.02, TEACH=0.5,   # co-foragers
    VQ=1.0, VW=0.4,                                       # variation: liking width, satiation kernel
    M_POOR=0.05, M_GOOD=0.005, STAB=0.1, P_SPONT=0.005, LOG_GAP=7,   # memory (per slot)
    PASS=0.1, ENG_R=1.0, CMAX=2.0, BPUSH=1.0, N_SOC=8.0,  # engagement, social bridge
    PR_RATE=0.01, PR_DECAY=0.0005, ENTRY=0.5, UPKEEP=0.5, AIM=0.3, RESET=1.0,   # inner work
)
# Everything on together, each at its finding's setting (hx_consistency_modules.py "all on").
# Upkeep is forgetting without a budget (findings 19, 22-24); the skills budget of finding 14 is run as a
# separate column, because whether a budget exists is untested and it dominates everything else.
# drift=1: hx_drift's per-slot rates (hx_consistency_modules.py --drift 3 triples them, which
# compresses its 5000-slot turnover into this 900-slot horizon; results/hx_consistency_modules_drift3.txt).
ALL_ON = dict(cands=60, discover="schedule", forage="returns", upkeep="forget", drift=1.0,
              cofor=(0.5, 0.4), vary=0.4, memory=("poor", "try"), engage=True, push=True,
              practice="X", sched={"practice": 3}, reset=True)


def src(kind, l=1.0, prof=None, **kw):
    return dict(dict(kind=kind, l=l, prof=prof, h=1.0, m=0.3, mot=1.0, ema=0.0, ov=0, v=l, w=0.0, sens=1.0,
                     struct=0.0, D=0.0, cl=0.3, share=0.0, F=0.0, ha=1.0, ma=1.0, n=0, quit=False, uses=0,
                     med=None, name=None), **kw)


def world(cfg):
    if cfg.get("acts") is not None:                  # opt-in (hx_medium.py): named, profiled sources
        return [src(**a) for a in cfg["acts"]] + [src("relief", 0.0, rate=0.3)]
    profs = cfg.get("profs", [0, 0, 1, 2])
    W = [src("sensory", 1.0 - 0.05 * i, prof=p) for i, p in enumerate(profs)]
    W += [src("material", 0.5), src("relief", 0.0, rate=0.3)]
    W += [src("skill", 0.5, struct=1.5), src("sensitizing", 0.5)] if cfg.get("skill", True) else []
    W += [src("social", 0.9) for _ in range(cfg.get("people", 1))]
    W += [src("feed", 0.5, m=1.0)] if cfg.get("feed") else []
    W += [src("numb", 0.3)] if cfg.get("numb") else []
    W += [src("acquired", P["ACQ_L0"])] if cfg.get("acq") else []
    W += [src("practice", 0.2)] if cfg.get("practice") else []
    return W + cands(cfg) if cfg.get("cands") else W


def _new_cand(r, cfg, K=None, l0=None, pos=None):
    if K is None:
        K = PM["CAND_K"] * np.exp(r.uniform(-0.7, 0.7))
    if l0 is None:
        l0 = -PM["CAND_L0"] * r.uniform(0.25, 1.75)
    A, sig, a, _ = AT.params(K)
    gap = PM["GAP"] * P["SLOTS"]                     # eventual liking under spaced use (hx_discovery U)
    er, ee = np.exp(-0.3 * gap), np.exp(-0.005 * gap)
    phi = (1 - er) / (1 - (1 - a) * er) * (1 - a) * (1 - ee) / (1 - (1 - a / 5) * ee) * (1 - a / 5)
    disc = cfg.get("discover") is not None
    return src("acquired", l0, cand=True, K=K, A=A, sig=sig, a=a, l00=l0, U=l0 + A * phi, pos=pos,
               known=not disc, passed=False, mem=True, tries=0, trial=False, last=-99, first=None,
               rested=[], q=1.0, shared=False, att=PM["BASE_ATT"],
               n_part=PM["N_PART"] * PM["BASE_ATT"], n0=PM["N_PART"] * PM["BASE_ATT"])


def cands(cfg):
    """Candidate tastes for the modules (own random stream, so the rest of the world is untouched)."""
    r = np.random.default_rng(7000 + cfg.get("_seed", 0))
    n = cfg["cands"]
    if cfg.get("cand_K") is not None:                # a given portfolio (finding 14): fixed K and l0
        out = [_new_cand(r, cfg, K=cfg["cand_K"], l0=cfg.get("cand_l0", 0.0)) for _ in range(n)]
    elif cfg.get("discover") is None:
        out = [_new_cand(r, cfg) for _ in range(n)]
    else:                                            # hx_discovery's plane of patches
        npt = max(1, n // PM["NPER"])
        ang, rad = r.uniform(0, 2 * np.pi, npt), r.uniform(PM["R_MIN"], PM["R_MAX"], npt)
        Kp = PM["D_CAND_K"] * np.exp(r.uniform(-1.2, 1.2, npt))
        out = []
        for i in range(n):
            p = i % npt
            pos = np.array([rad[p] * np.cos(ang[p]), rad[p] * np.sin(ang[p])]) + r.normal(0, PM["PATCH_SD"], 2)
            l0 = PM["L_NEAR"] - PM["SLOPE"] * np.hypot(*pos) + r.normal(0, PM["L_SD"])
            out.append(_new_cand(r, cfg, K=Kp[p] * np.exp(r.uniform(-0.3, 0.3)), l0=l0, pos=pos))
    if cfg.get("cofor"):                             # the first round(w n) are shared, the rest rival
        for i, s in enumerate(out):
            s["shared"] = i < round(cfg["cofor"][0] * len(out))
    return out


def _cand_l(s, st):
    """A candidate's present starting liking, after general inner work softens a first dislike."""
    l = s["l"]
    if l < 0 and st.get("Xent"):
        l *= 1 - PM["ENTRY"] * st["X"]
    return l


def _cand_base(s, st):
    l = _cand_l(s, st)
    G = s["A"] * (1 - np.exp(-s["F"] / s["sig"])) * s["ha"] * s["ma"]
    return min(l, 0.0) + s["q"] * (max(l, 0.0) + G)


def rested(s, st):
    """Rested liking of a candidate (freshness recovered, novelty as it stands): the LIKED measure."""
    return _cand_l(s, st) + s["A"] * (1 - np.exp(-s["F"] / s["sig"])) * s["ma"]


def base_yield(s, st):
    k = s["kind"]
    if k == "social":
        b = P["GAMMA"] * st["gamma"] * P["AMP"] * s["l"] * s["h"] * (0.7 + 0.3 * s["cl"])
        b += P["BUNDLE"] * s["cl"] - P["AUT"] * (1 - s["cl"])
        return b * (1 - P["OVER"] * st["over"])
    if k == "acquired":
        if s.get("cand"):
            return _cand_base(s, st)
        l = s["l"] * (1 - 0.5 * st["xp"]) if st.get("xp") and s["l"] < 0 else s["l"]   # opt-in esk, aim expand
        return l + P["ACQ_A"] * (1 - np.exp(-s["F"] / P["ACQ_SIG"])) * s["ha"] * s["ma"]
    if k == "practice":
        return s["l"]
    nov = 1.0 if k == "feed" else 0.7 + 0.6 * s["m"]
    if k == "sensory" and st.get("vary") is not None:    # module: a new item from the region each use
        v2, q2, w2 = st["vary"] ** 2, PM["VQ"] ** 2, PM["VW"] ** 2
        h = 1 - (1 - s["h"]) * w2 / (w2 + 2 * v2)
        return s["l"] * s["sens"] * h * nov * q2 / (q2 + v2) * s.get("q", 1.0)
    return s["l"] * s["sens"] * s["h"] * nov * s.get("q", 1.0)


def attention(st):
    a, e = st["a"], st["e"]
    eng = 1 - 0.8 * (2 * a - 1) ** 2
    return eng * (1 + 0.3 * a) / (1 + P["CAPT"] * st["S"] * (1 - e) * (1 + a))


def felt(s, st, bg):
    """Felt yield (no noise) of using s now; bg = background mode."""
    k = s["kind"]
    if k == "relief":
        return 0.8 * s["D"]
    if k == "numb":
        return s["l"] * g(st["S"]) * st["c"]
    if k == "practice" and st.get("pjoy") is not None:   # module: practice slot's own felt value
        return st["pjoy"]
    y = g(st["S"]) * st["c"] * st["dull"] * attention(st) * base_yield(s, st)
    y *= 0.5 if bg else 1.0
    if st.get("medB") and s.get("med") is not None and y > 0:   # opt-in (hx_medium.py): battery
        y *= 1 - PMED["CAP"] * s["med"][2] * (1 - st["da"]) * (1 - st["vig"])
    if k in ACTIVE and not bg:
        y += P["COMP"] * g(st["S"]) * st["c"]          # competence: producing effects
    if st.get("vivid") and y > 0:                    # opt-in (hx_equanimity.py): liking itself more vivid
        y *= 1 + st["vivid"]
    if st.get("flat"):                               # opt-in (hx_equanimity.py): liking pulled toward the
        y = (1 - st["flat"]) * y + st["flat"] * st["ybar"]   # running average of unflattened liking
    return y


def liking_score(s, st, cfg):
    k = s["kind"]
    if k == "relief":
        return 0.8 * s["D"] + P["LAM"] * P["RHO_C"] * st["S"]
    if k == "numb":
        return felt(s, st, False) + P["LAM"] * P["RHO_N"] * st["S"]
    y = felt(s, st, k == "feed" or cfg.get("bg", 0) > 0.5)
    if cfg.get("ant") is not None:                   # opt-in (hx_choice_mix.py): anticipated growth
        y += cfg["ant"] * anticipation(s, st)
    else:
        learn = g(st["S"]) * st["c"]                 # curiosity: expected liking gain (LP horizon)
        if k == "skill" and s["struct"] > 0:
            y += P["LP"] * 0.02 * learn
        if k == "sensitizing":
            y += P["LP"] * 0.04 * learn * (2.5 - s["sens"]) * s["l"] * 0.1
    if s.get("cand") and cfg.get("push"):            # module: social bridge (prediction only)
        y += PM["BPUSH"] * np.exp(-s["uses"] / PM["N_SOC"])
    if k == "social":                                # feel the battery about to run low
        B = st["B"] - P["DRAIN"] / P["SLOTS"] / max(st["gamma"], 0.2)
        y -= P["LAM"] * 0.3 * max(0.0, P["B_LOW"] - B) / P["B_LOW"]
    return y


def anticipation(s, st):
    """Opt-in hook (cfg["ant"] = weight; see hx_choice_mix.py): the rise in rested liking that one
    more use would add, counted over the curiosity horizon LP. Replaces the flat curiosity bonus
    above, and extends it to the acquired taste, which the flat bonus never covered:
      skill        LP * (structure learned per use)
      sensitizing  LP * (rise in sensitivity per use) * l
      acquired     LP * ACQ_A * (exp(-F/ACQ_SIG) - exp(-(F + learn)/ACQ_SIG))
    The forager knows each source's growth form (an oracle on structure, as in hx_choice_mix)."""
    k, learn = s["kind"], g(st["S"]) * st["c"]
    if k == "skill":
        return P["LP"] * min(0.02 * learn, s["struct"])
    if k == "sensitizing":
        return P["LP"] * 0.04 * learn * (2.5 - s["sens"]) * s["l"]
    if k == "acquired":
        F, sig, A = s["F"], s.get("sig", P["ACQ_SIG"]), s.get("A", P["ACQ_A"])
        return P["LP"] * A * (np.exp(-F / sig) - np.exp(-(F + learn) / sig))
    return 0.0


def want_score(s, st, cfg):
    sal = P["SAL"][s["kind"]] if cfg.get("sal", "biased") == "biased" else 1.0
    extra = 0.8 * s["D"] if s["kind"] == "relief" else 0.0
    extra += 0.3 * st["S"] if s["kind"] == "numb" else 0.0      # negative reinforcement
    return sal * s["mot"] * (s["v"] + s["w"]) + extra


def plan(t, W, st, cfg):
    """Scheduled uses for period t (relief policy, habits, social plan, expansion plans)."""
    S, out = st["S"], []
    if cfg.get("force"):                             # opt-in (hx_medium.py): named sources first
        out += [s for nm in cfg["force"](t) for s in W if s.get("name") == nm]
    rel = next(s for s in W if s["kind"] == "relief")
    mode, thr = cfg.get("relief", "policy"), cfg.get("thr", 2.0)
    k_rel = {"gate": P["SLOTS"] * (S > thr), "fixed": 1,
             "gradient": int(P["SLOTS"] * S**2 / (S**2 + thr**2) + 0.5)}.get(mode, 0)
    out += [rel] * int(k_rel)
    if cfg.get("numb_habit") is not None:
        nb = next(s for s in W if s["kind"] == "numb")
        if S > cfg["numb_habit"] or nb["w"] > 1.0 or t < cfg.get("numb_first", 0):
            out.append(nb)
    if cfg.get("soc_slots", 0) and (not cfg.get("rhythm", True) or st["B"] >= 0.4):
        ppl = sorted([s for s in W if s["kind"] == "social"], key=lambda s: -s["h"] * (0.5 + s["cl"]))
        out += ppl[:cfg["soc_slots"]]
    if cfg.get("cands"):                             # module: first tries and committed returns
        out += _cand_plan(t, W, cfg)
    if S <= cfg.get("expand_gate", np.inf):
        for kind, every in cfg.get("sched", {}).items():
            for s in W:
                if s["kind"] != kind or t % every or s.get("cand") or (
                        kind == "practice" and t >= 200 and cfg.get("practice") not in ("X", "N", "0")):
                    continue
                if kind == "acquired":
                    if s["quit"] or s["n"] >= P["ACQ_N"]:
                        continue
                    out += [s] * cfg.get("burst", 1)
                else:
                    out.append(s)
    return out


def _cand_plan(t, W, cfg):
    """First (sampling) try of every newly found candidate, then committed returns under `forage`."""
    C = [s for s in W if s.get("cand") and s["known"]]
    out = [s for s in C if s["tries"] == 0 and s["mem"]][:1]
    pol = cfg.get("forage", "leave")
    if pol in ("returns", "returns_best"):
        ntry = cfg.get("n_try", PM["N_TRY"])
        listed = (cfg.get("memory") or (None, None))[1] == "try"
        opn = [s for s in C if s["trial"] and s["tries"] < ntry and (s["mem"] or listed)]
        opn = sorted(opn, key=lambda s: s["last"])[:PM["MAXTRIAL"]]   # oldest first; the rest queue
        due = [s for s in opn if t - s["last"] >= PM["GAP"] and all(s is not o for o in out)]
        out += due[:PM["TRIAL_SLOTS"]]
    return out


def _search_slots(t, W, st, cfg, mrng):
    """Module `discover`: how many of this period's slots go to looking, and the looks themselves."""
    mode, SL = cfg["discover"], P["SLOTS"]
    C = [s for s in W if s.get("cand")]
    ntrial = sum(1 for s in C if s["trial"] and s["tries"] < cfg.get("n_try", PM["N_TRY"]))
    if mode in ("schedule", "bored") and not st["session"] and ntrial < PM["MAXTRIAL"]:
        if mode == "schedule":
            start = t % PM["SEARCH_EVERY"] == 0
        else:                                        # only when nothing known reaches the average
            known = [s for s in W if s["kind"] not in ("material", "practice", "relief", "numb")
                     and (not s.get("cand") or (s["known"] and s["mem"]))]
            start = all(felt(s, st, False) < st["E"] for s in known)
        if start:
            st["session"], st["sdebt"] = PM["MAXLOOK"], st["sdebt"] + PM["LOOK"]
    elif mode not in ("schedule", "bored"):
        if isinstance(mode, tuple):
            r = mode[1]
        else:
            if mode == "dial_growth":
                x = np.clip(1 - st["ghat"] / PM["G_REF"], 0, 1)
            else:
                x = np.clip((st["pslow"] - st["pfast"]) / PM["P_DROP"], 0, 1)
            r = PM["R_LO"] * (PM["R_HI"] / PM["R_LO"]) ** x
        st["sdebt"] += r * SL
    n = min(SL, int(st["sdebt"]))
    st["sdebt"] -= n
    st["lookprog"] += n
    while st["lookprog"] >= PM["LOOK"]:
        st["lookprog"] -= PM["LOOK"]
        pool = [s for s in C if not s["known"] and not s["passed"]]
        if not pool:
            st["session"] = 0
            break
        if cfg.get("channel", "browse") == "narrow":  # ranked by present liking, mostly
            sc = [(1 - PM["BETA"]) * s["U"] + PM["BETA"] * s["l"] + mrng.normal(0, PM["N_AI"]) for s in pool]
            i = int(np.argmax(sc)); cue = sc[i]
        else:
            i = int(mrng.integers(len(pool))); cue = pool[i]["U"] + mrng.normal(0, PM["N_CUE"])
        s = pool[i]
        st["looks"] += 1
        if cue >= PM["ADOPT"]:
            s["known"], s["mem"] = True, True
            s["trial"] = cfg.get("forage", "leave") == "returns"
            if cfg.get("session", "full") == "first":
                st["session"] = 0
            elif st["session"]:
                st["session"] -= 1
                if st["session"]:
                    st["sdebt"] += PM["LOOK"]
        else:
            s["passed"] = True
            if st["session"]:
                st["session"] -= 1
                if st["session"]:
                    st["sdebt"] += PM["LOOK"]
    return n


def _use_module(s, st, cfg, t, y, learn, bg):
    """Per-use module effects on a candidate; returns the learning credited to its capital."""
    s["tries"] += 1; s["last"] = t
    if s["first"] is None:
        s["first"] = y
        if cfg.get("forage") == "returns_best":      # returns only for the best first impression so far
            s["trial"] = y >= st["best_first"]
            st["best_first"] = max(st["best_first"], y)
        elif cfg.get("forage") == "returns" and cfg.get("discover") is None:
            s["trial"] = True
    if cfg.get("engage"):
        if not bg and st["C"] >= 1.0:
            st["C"] -= 1.0
        else:
            learn *= PM["PASS"]
    if s["shared"]:
        learn *= (1 - PM["TEACH"]) + PM["TEACH"] * min(s["n_part"] / s["n0"], 2.0)
    return learn


def _period_module(t, W, st, cfg, chosen, mrng):
    """Per-period module effects: upkeep, drift, co-foragers, memory, inner work, LIKED checkpoints."""
    SL, T = P["SLOTS"], cfg.get("T", P["T"])
    C = [s for s in W if s.get("cand")]
    used = {id(c): 0 for c in W}
    for c in chosen:
        used[id(c)] += 1
    X = st["X"]
    if cfg.get("upkeep"):
        lam = PM["LAM0"] * (1 - PM["UPKEEP"] * X * st["Xent"])
        sk = [s for s in W if s["kind"] == "skill"]
        units = [s["F"] for s in C] + [max(0.0, s["l"] - s["l_base"]) / 0.02 for s in sk]
        ex = 0.0
        if cfg["upkeep"] in ("units", "skills"):
            L = (sum(units) if cfg["upkeep"] == "units"
                 else sum(1 - np.exp(-u / PM["S_SKILL"]) for u in units))
            cap = PM["CAP_U"] if cfg["upkeep"] == "units" else PM["CAP_N"]
            ex = min(0.5, PM["LAMB"] * (L / cap - 1)) if L > cap else 0.0
        for s in C + sk:
            keep = (1 - lam) ** (SL - used[id(s)]) * (1 - ex) ** SL
            if s["kind"] == "skill":
                lost = max(0.0, s["l"] - s["l_base"]) * (1 - keep)
                s["l"] -= lost; s["struct"] += lost
            else:
                s["F"] *= keep
    d = cfg.get("drift")
    if d:
        th, sd = PM["DTHETA"] * d * SL, PM["QSD"] * np.sqrt(2 * PM["DTHETA"] * d * SL)
        for s in W:
            if s["kind"] == "sensory":
                s.setdefault("l_home", s["l"])
                s["l"] += th * (s["l_home"] - s["l"]) + sd * mrng.normal()
                if mrng.random() < PM["JUMP"] * d * SL:
                    s["l"] = s["l_home"] + mrng.normal(0, PM["QSD"])
            elif s.get("cand"):
                s["l"] += th * (s["l00"] - s["l"]) + sd * mrng.normal()
                if mrng.random() < PM["JUMP"] * d * SL:
                    s["l"] = s["l00"] + mrng.normal(0, PM["QSD"])
                if mrng.random() < PM["DEATH"] * d * SL:   # closes; a new source takes its place
                    pos = None if s["pos"] is None else s["pos"] + mrng.normal(0, 0.5, 2)
                    l0 = None if pos is None else PM["L_NEAR"] - PM["SLOPE"] * np.hypot(*pos) + mrng.normal(0, PM["L_SD"])
                    K = s["K"] * np.exp(mrng.uniform(-0.3, 0.3)) if pos is not None else (
                        s["K"] if cfg.get("cand_K") is not None else None)   # a given portfolio keeps its K
                    if pos is None and cfg.get("cand_K") is not None:
                        l0 = cfg.get("cand_l0", 0.0)
                    new = _new_cand(mrng, cfg, K=K, l0=l0, pos=pos)
                    new.update(shared=s["shared"], att=PM["BASE_ATT"])
                    s.clear(); s.update(new)
    if cfg.get("cofor"):
        p = cfg["cofor"][1]
        qr = (1 + PM["CROWD"]) / (1 + PM["CROWD"] * (1 - p))
        n0 = PM["N_PART"] * PM["BASE_ATT"]
        qs = lambda n: (1 + (PM["ATHR"] / n0) ** PM["HILL"]) / (1 + (PM["ATHR"] / max(n, 1e-9)) ** PM["HILL"])
        for s in W:
            if s["kind"] == "sensory" or s.get("cand"):
                if s["shared"]:
                    n = PM["N_PART"] * s["att"] + s["ema"]          # partners present + the focal person's regularity
                    s["att"] += PM["ADJ"] * SL * (min(1.0, (1 - p) * PM["BASE_ATT"] * qs(n)) - s["att"])
                    s["q"], s["n_part"], s["n0"] = qs(n), n, n0
                else:
                    s["q"] = qr
    mem = cfg.get("memory")
    if mem:
        mode, log = mem
        Mh = PM["M_POOR"] if mode == "poor" else PM["M_GOOD"]
        for s in C:
            if not s["known"]:
                continue
            if s["mem"] and not used[id(s)]:
                listed = log == "try" and s["trial"] and s["tries"] < cfg.get("n_try", PM["N_TRY"])
                if not listed and mrng.random() < 1 - (1 - Mh / (1 + PM["STAB"] * s["F"])) ** SL:
                    s["mem"] = False
                    if cfg.get("forage") in ("returns", "returns_best"):
                        s["trial"] = False                    # the plan to return goes with the memory
            elif not s["mem"] and mrng.random() < 1 - (1 - PM["P_SPONT"]) ** SL:
                s["mem"] = True
        if log and (t * SL) // PM["LOG_GAP"] != ((t + 1) * SL) // PM["LOG_GAP"]:
            for s in C:
                if s["known"] and rested(s, st) >= PM["THETA"]:
                    s["mem"] = True
    if cfg.get("engage"):
        st["C"] = min(PM["CMAX"], st["C"] + PM["ENG_R"] * (1 - min(st["S"] / 5, 1)))
    st["X"] *= (1 - PM["PR_DECAY"]) ** SL
    if cfg.get("practice") == "N":
        st["aimV"] = PM["AIM"] * st["X"] * SL
    if C and t >= T - T // 3 and (T - 1 - t) % PM["CHECK"] == 0:
        for s in C:
            s["rested"].append(rested(s, st) if s["known"] else -9.0)


def liked(W, st, acquired_only=True):
    """LIKED count of candidates: rested liking >= THETA at every checkpoint of the last third
    (acquired_only: those that started disliked, l0 < 0)."""
    return sum(1 for s in W if s.get("cand") and s["rested"] and min(s["rested"]) >= PM["THETA"]
               and (s["l00"] < 0 or not acquired_only))


def run(cfg, seed=0):
    rng, env, lossr = (np.random.default_rng(seed + i * 10**6) for i in range(3))  # choice, shocks, losses
    mrng = np.random.default_rng(seed + 3 * 10**6)     # modules' own stream (unused when all are off)
    W, T, SL = world(dict(cfg, _seed=seed)), cfg.get("T", P["T"]), P["SLOTS"]
    mods = bool(cfg.get("cands") or cfg.get("upkeep") or cfg.get("drift") or cfg.get("cofor")
                or cfg.get("practice") in ("X", "N", "0"))
    st = dict(S=cfg.get("S0", 1.0), c=1.0, e=cfg.get("e", 0.0), cr=cfg.get("cr", 0.0),
              x=cfg.get("x", P["X0"]), a=cfg.get("a", 0.5), B=1.0, over=0.0,
              gamma=cfg.get("gamma", 1.0), flat=cfg.get("flat", 0.0), vivid=cfg.get("vivid", 0.0),
              ybar=cfg.get("ybar0", 0.5),
              vary=cfg.get("vary"), pjoy=cfg.get("pjoy"), X=0.0, aimV=0.0,   # modules (inert when off)
              Xent=float(cfg.get("practice") == "X" and cfg.get("expand", True)),
              E=0.0, pfast=0.0, pslow=0.0, ghat=PM["G_REF"], sdebt=0.0, lookprog=0, session=0, looks=0,
              C=PM["CMAX"], best_first=-np.inf,
              medB=cfg.get("medB", False), da=1.0, vig=0.0)   # medium (hx_medium.py)
    if cfg.get("cofor"):
        sen = [s for s in W if s["kind"] == "sensory"]
        for i, s in enumerate(sen):
            s.update(shared=i < round(cfg["cofor"][0] * len(sen)), att=PM["BASE_ATT"], q=1.0)
    for s in W:
        if s["kind"] == "skill":
            s["l_base"] = s["l"]
    esk = cfg.get("esk")                                 # opt-in: equanimity as a costly skill
    if esk:
        st.update(XE=0.0, xp=0.0, xl=0.0)
        log_x, log_p = np.zeros(T), np.zeros(T, bool)
    R = {k: 0.0 for k in P["PHI"]}
    carry, pend, build, pi = 0.0, 0.0, 0.0, cfg.get("pi", 0.0)
    rho_al, motf = cfg.get("rho_al", P["RHO_AL"]), cfg.get("motf", P["MOTF"])
    V, log = np.zeros(T), dict(uses={}, feed_y=[], other_y=[], pl=np.zeros(T), su=np.zeros(T), tens=np.zeros(T))
    tau, rc = cfg.get("tension", 0.0), cfg.get("ref_infl", 0.0)   # opt-in craving costs (hx_craving.py)
    curve = []
    for t in range(T):
        if cfg.get("remove_at") == t:                    # lose the most-used sensory source
            W.remove(max((s for s in W if s["kind"] == "sensory"), key=lambda s: s["uses"]))
        if cfg.get("add") and t == 100:                  # one new source (claim 9)
            k = cfg["add"]; l = dict(material=0.8, skill=0.5, sensitizing=0.5, relief=0.0).get(k, 1.0)
            W.append(src(k, l, m=1.0, prof=7 if k == "sensory" else None, struct=1.5 * (k == "skill"), rate=0.3))
        st["S"] += pend + cfg.get("inflow", P["INFLOW"]); pend = 0.0
        shock, size = env.random() < P["SHOCK_P"], env.uniform(*P["SHOCK"])
        st["S"] += size * (shock and cfg.get("shocks", True))
        st["dull"] = 1 - P["K0"] * st["x"] * (1 - st["cr"])
        st["over"] = max(0.0, P["B_LOW"] - st["B"]) / P["B_LOW"]
        wk = cfg.get("work")                             # opt-in (hx_medium.py): non-optional load
        if wk and t % 7 < wk.get("days", 5):
            for _ in range(int(wk["load"])):
                if cfg.get("medA"):
                    med_wear(W, wk["med"], PMED["WORK_ALPHA"], cfg)
            if st["medB"]:
                med_battery(st, wk["med"], wk["load"])
        if cfg.get("probe_at") == t:
            log["probe"] = {s["name"]: felt(s, st, False) for s in W if s.get("name")}
        nsrch = _search_slots(t, W, st, cfg, mrng) if cfg.get("discover") is not None else 0
        prac = bool(esk) and bool(esk["policy"](t, st))  # opt-in esk: a practice slot comes out of this period's uses
        nsl = SL - nsrch - prac
        planned = plan(t, W, st, cfg)[:nsl]
        chosen = list(planned)
        ban = set(cfg.get("ban", ())) | {"material", "practice"}
        while len(chosen) < nsl:
            pool = [s for s in W if s["kind"] not in ban and all(s is not c for c in chosen)
                    and not (s["kind"] == "acquired" and not s.get("cand")
                             and (s["quit"] or (s["n"] < P["ACQ_N"] and cfg.get("ant") is None)))
                    and not (s.get("cand") and not (s["known"] and s["mem"] and s["tries"] > 0))]
            if not pool:
                break
            f = want_score if rng.random() < pi else liking_score
            if st["flat"] and cfg.get("flat_choice") and rng.random() < st["flat"] * cfg["flat_choice"]:
                chosen.append(pool[rng.integers(len(pool))])   # opt-in: indifference picks at random
                continue
            chosen.append(max(pool, key=lambda s: f(s, st, cfg)))
        unmet = 0.0
        if tau:
            rest = [s for s in W if s["kind"] not in ban and all(s is not c for c in chosen)]
            unmet = max([max(0.0, want_score(s, st, cfg) - max(liking_score(s, st, cfg), 0.0)) for s in rest] or [0.0])
        v, pos, nsoc, ys = 0.0, 0.0, 0, []
        for i, s in enumerate(chosen):
            k = s["kind"]; s["uses"] += 1
            log["uses"][k] = log["uses"].get(k, 0) + 1
            bg = k == "feed" or (k in ("sensory", "acquired") and rng.random() < cfg.get("bg", 0))
            nz = 1 if k in EXEMPT else rng.uniform(0.8, 1.2)
            y = felt(s, st, bg) * nz
            (log["feed_y"] if k == "feed" else log["other_y"]).append(y)
            ys.append(y)
            if st["flat"] and k not in EXEMPT:           # average of what would be felt unflattened
                st["ybar"] += 0.05 * (felt(s, dict(st, flat=0.0), bg) * nz - st["ybar"])
            if i < len(planned) and cfg.get("savor") is not None:   # opt-in (hx_anticipation.py): savoring
                lead = min(cfg.get("sched", {}).get(k, 0), cfg["savor"])   # and dread over the wait for a
                av = P["ANT"] * s["v"] * (cfg.get("dread", 1.0) if s["v"] < 0 else 1.0)   # scheduled use
                for j in range(1, lead + 1):
                    if t - j >= 0:
                        V[t - j] += av; log["pl"][t - j] += av
            elif i < len(planned):
                v += P["ANT"] * max(s["v"], 0)           # anticipation of planned pleasures
            if k == "relief":
                v += y; s["D"] = 0.0; st["S"] -= P["RHO_C"] * st["S"]
            elif k == "numb":
                v += y; st["S"] -= P["RHO_N"] * st["S"]; st["c"] *= 1 - P["MU"]
                pend += P["REB"] * (1 + build); build += P["BUILD"]
            else:
                Rk = R[k] * (1 - 0.5 * st["xl"]) if esk else R[k]   # opt-in esk, aim less: need less
                v += y - Rk if y >= Rk else P["LOSS"] * (y - Rk)
                R[k] += P["K_REF"] * (P["PHI"][k] * y + rc * s["w"] - R[k])
                pos += max(y, 0)
                if y > 0 and not bg:                     # savoring relieves (undoing effect)
                    st["S"] -= min(0.5, P["RHO_P"] * y) * st["S"]
            s["v"] += P["ETA"] * (y - s["v"]); s["w"] += P["SENS"].get(k, P["SENS0"]) * cfg.get("sens_on", 1)
            learn = g(st["S"]) * st["c"]
            if esk and k in ("skill", "sensitizing", "acquired"):
                learn *= 1 + 0.5 * st["xp"]              # opt-in esk, aim expand: learning sticks faster
            drop =min(0.95, P["ALPHA"].get(k, 0.0) * (0.6 if bg else 1.0))
            s["ov"] = 6 if s["h"] < 0.2 else s["ov"]
            s["h"] -= drop * s["h"]; s["mot"] -= min(0.95, motf * drop) * s["mot"]
            if s["prof"] is not None:
                for o in W:
                    if o is not s and o["prof"] == s["prof"]:
                        o["h"] -= P["SPILL"] * drop * o["h"]
            if s.get("med") is not None:                 # opt-in (hx_medium.py)
                if cfg.get("medA"):
                    med_wear(W, s["med"], drop, cfg, skip=s)
                if st["medB"]:
                    med_battery(st, s["med"])
            s["m"] -= 0.03 * s["m"] * (k != "feed")
            if k == "skill" and s["struct"] > 0:
                d = min(0.02 * learn, s["struct"]); s["l"] += d; s["struct"] -= d
                st["x"] += 0.004 * (1 - st["x"])
            if k == "sensitizing":
                s["sens"] += 0.04 * learn * (2.5 - s["sens"])
            if cfg.get("discover") == "dial_growth":     # sensed growth of every use, not only candidates'
                o = anticipation(s, st) / P["LP"] + mrng.normal(0, PM["NOISE"])   # (hx_search_inner senses
                st["ghat"] += PM["SIG_RATE"] * (o - st["ghat"])                    # every use it makes)
            if s.get("cand"):                            # module candidates: own complexity, no quitting
                s["F"] += _use_module(s, st, cfg, t, y, learn, bg); s["n"] += 1
                s["ha"] *= 1 - s["a"]; s["ma"] *= 1 - s["a"] / 5
            elif k == "acquired":
                s["F"] += learn; s["n"] += 1
                s["ha"] *= 1 - P["ACQ_a"]; s["ma"] *= 1 - P["ACQ_a"] / 5
                if s["n"] <= P["ACQ_N"] and y <= 0 and rng.random() > P["C0"] * (1 - min(st["S"] / 5, 1)):
                    s["quit"] = True                     # filed as a 'bad', never resampled
            if k == "practice" and cfg["practice"] in ("X", "N", "0"):   # module: inner work
                if cfg["practice"] != "0":
                    st["X"] += PM["PR_RATE"] * (1 - st["X"])
            elif k == "practice":                        # order: E, C, EC (e to 0.5 first), CE
                o = cfg["practice"]
                q = "e" if o == "E" or (o == "EC" and st["e"] < 0.5) or (o == "CE" and st["cr"] >= 0.5) else "cr"
                st[q] += 0.02 * learn * ((0.9 if q == "e" else 1.0) - st[q])
            if k == "social":
                nsoc += 1
                st["S"] -= P["RHO_SH"] * min(st["gamma"], 1) * s["cl"] * st["S"] * (1 - st["over"])
                st["S"] += P["CONFLICT"] + P["IMPORT"] + 0.3 * st["over"]
                s["cl"] += P["GROW"] * (1 - s["cl"])
        mat = sum(s["l"] * (0.7 + 0.6 * s["m"]) * rng.uniform(0.9, 1.1) for s in W if s["kind"] == "material")
        if mat:
            y = mat * g(st["S"]) * st["dull"]
            Rm = R["material"] * (1 - 0.5 * st["xl"]) if esk else R["material"]
            v += y - Rm if y >= Rm else P["LOSS"] * (y - Rm)
            R["material"] += P["K_REF"] * (P["PHI"]["material"] * y - R["material"]); pos += y
        for k in R:
            if all(c["kind"] != k for c in chosen) and k != "material":
                R[k] -= 0.5 * P["K_REF"] * R[k]          # deprivation lowers the reference
        if esk and prac:
            v += esk.get("value", 0.0)                   # felt value of the practice slot itself
        keep = 0.6 * (1 - st["a"]) + 0.2 * st["a"]
        Sfelt = st["S"] * (1 - st["e"]) * st["dull"] * (1 + 0.3 * st["a"])
        V[t] = v + carry + 0.2 * (1 - abs(st["a"] - 0.5)) - P["LAM"] * (Sfelt + tau * unmet)
        if mods:
            V[t] += st["aimV"]
            if cfg.get("discover") is not None:
                for y in ys + [0.0] * nsrch:         # habitat average and the pleasure dial's averages
                    st["E"] += PM["EMA"] * (y - st["E"])
                    st["pfast"] += PM["SIG_RATE"] * (y - st["pfast"])
                    st["pslow"] += PM["P_SLOW"] * (y - st["pslow"])
        log["pl"][t] = v + carry; log["su"][t] = Sfelt + tau * unmet; log["tens"][t] = tau * unmet
        carry = keep * 0.5 * pos
        if esk:                                          # train the capacity, or let it fade
            if prac:
                lr = g(st["S"]) * st["c"] if esk.get("block", True) else 1.0
                st["XE"] += esk.get("gain", 0.02) * lr * (esk.get("cap", 0.9) - st["XE"])
            else:
                st["XE"] -= esk.get("decay", 0.005) * st["XE"]
            aim = esk.get("aim", "calm")
            if aim == "calm":
                st["e"] = st["XE"]
            elif aim == "expand":
                st["xp"] = st["XE"]
            elif aim == "less":
                st["xl"] = st["XE"]
            elif aim != "none":                          # "none": the practice does nothing (time cost only)
                raise ValueError(aim)
            log_x[t], log_p[t] = st["XE"], prac
        # relationship loss: convex grief in the share of (recent) time the person carried
        for s in W:
            if s["kind"] == "social":
                s["share"] = 0.9 * s["share"] + 0.1 * sum(1 for c in chosen if c is s) / max(len(chosen), 1)
                if lossr.random() < P["Q"]:
                    st["S"] += P["GRIEF"] * s["share"] ** 2
                    s.update(cl=0.1, h=1.0, share=0.0)
                s["cl"] *= 1 - P["CDECAY"]
        nal = len(chosen) - nsoc
        st["S"] -= rho_al * nal / SL * st["S"]
        st["B"] = min(1, max(0, st["B"] - P["DRAIN"] * nsoc / SL / max(st["gamma"], 0.2) + P["RECH"] * nal / SL))
        st["S"] = max(0.0, st["S"] * (1 - P["FADE"]))
        st["c"] += P["PSI"] * (1 - st["c"]); build *= 0.9
        if st["medB"]:                                   # overnight: battery refills, vigor fades
            st["da"] += PMED["NIGHT"] * (1 - st["da"]); st["vig"] *= 1 - PMED["VDECAY"]
        for s in W:                                      # recovery clocks
            used = sum(1 for c in chosen if c is s)
            s["ema"] = 0.9 * s["ema"] + 0.1 * (used > 0)
            rf = 1 + PM["RESET"] * st["X"] if cfg.get("reset") else 1.0   # module: practice resets adaptation
            r = P["REC"] * (0.5 + 1.5 * s["ema"]) * (0.4 if s["ov"] > 0 else 1.0) * rf
            s["h"] += r * (1 - s["h"]); s["mot"] += 0.6 * r * (1 - s["mot"])
            s["ov"] = max(0, s["ov"] - 1); s["m"] += 0.004 * (1 - s["m"])
            s["w"] *= 1 - P["WDECAY"]
            if s["kind"] == "acquired":
                idle = SL - used
                s["ha"] = 1 - (1 - s["ha"]) * np.exp(-0.3 * rf * idle)
                s["ma"] = 1 - (1 - s["ma"]) * np.exp(-0.005 * rf * idle)
            if s["kind"] == "relief":
                s["D"] = min(3.0, s["D"] + s["rate"])
            if s["kind"] == "sensitizing" and not used:
                s["sens"] -= 0.01 * (s["sens"] - 1.0)
        if mods:
            _period_module(t, W, st, cfg, chosen, mrng)
            if cfg.get("cands") and t % 25 == 24:        # liked curve: tastes that needed learning
                curve.append(sum(1 for s in W if s.get("cand") and s["known"] and s["l00"] < PM["THETA"]
                                 and rested(s, st) >= PM["THETA"]))
    log["W"], log["st"] = W, st
    if cfg.get("cands"):
        log.update(liked=liked(W, st), liked_all=liked(W, st, False), looks=st["looks"], curve=curve)
    if esk:
        log["X"], log["prac"] = log_x, log_p
    return V, log


def M(cfg, seeds=8, lo=0, hi=None, full=False):
    out = [run(cfg, s) for s in range(seeds)]
    m = np.mean([V[lo:hi].mean() for V, _ in out])
    return (m, out) if full else m


# --------------------------------------------------------------- the eleven claims
LIKE = dict(pi=0.0)


def c1():
    print("1. Breadth vs ceiling: n sensory sources (distinct profiles), liking-driven")
    print("   n   mean V   p95 V   loss over t150-170 from losing the favourite at t150 (paired)")
    for n in [2, 4, 8, 16]:
        cfg = dict(LIKE, profs=list(range(n)), skill=False)
        m, out = M(cfg, full=True)
        p95 = np.mean([np.percentile(V, 95) for V, _ in out])
        drop = np.mean([V[150:170].mean() - run(dict(cfg, remove_at=150), sd)[0][150:170].mean()
                        for sd, (V, _) in enumerate(out)])
        print(f"   {n:<3} {m:7.3f} {p95:7.3f}   {drop:+.3f}")


def c2():
    print("\n2. Equanimity vs concept release, liking-driven; ordinary vs chronic distress (inflow 0.3)")
    for lab, kw in [("ordinary", {}), ("chronic", dict(inflow=0.3))]:
        print(f"   [{lab}] static, full expertise x=1: " + "  ".join(
            f"e{e}/cr{cr} {M(dict(LIKE, e=e, cr=cr, x=1.0, **kw)):.3f}" for e, cr in [(0, 0), (0.8, 0), (0, 1), (0.8, 1)]))
        row = []
        for order in [None, "E", "C", "EC", "CE"]:
            cfg = dict(LIKE, practice=order, sched={"practice": 2} if order else {}, **kw)
            m, out = M(cfg, lo=200, full=True)
            e = np.mean([o[1]["st"]["e"] for o in out]); cr = np.mean([o[1]["st"]["cr"] for o in out])
            row.append(f"{order}: {m:.3f} (e{e:.2f} cr{cr:.2f})")
        print(f"   [{lab}] practice every 2nd period t<200, V t200-300: " + "  ".join(row))


EXP_SCHED = {"skill": 2, "sensitizing": 3, "acquired": 3}


def c3():
    print("\n3. Relief from S0=6 (mean V over t0-150; best threshold per policy)")
    base = dict(LIKE, S0=6.0, acq=True, sched=EXP_SCHED, ban=("relief",))
    rows = {"no relief": [dict(base)],
            "fixed 1 slot": [dict(base, relief="fixed")],
            "gate (all-or-none)": [dict(base, relief="gate", thr=t) for t in [0.5, 1, 2, 3]],
            "gradient (share rises w/ S)": [dict(base, relief="gradient", thr=t) for t in [0.5, 1, 2, 3]],
            "two-phase: relieve, then expand": [dict(base, relief="gate", thr=t, expand_gate=t) for t in [0.5, 1, 2, 3]],
            "three-phase: relieve, savor, expand": [dict(base, relief="gate", thr=t, expand_gate=t2)
                                                    for t in [1, 2, 3] for t2 in [0.25, 0.5] if t2 < t]}
    for name, cfgs in rows.items():
        best = max((M(c, hi=150), c.get("thr"), c.get("expand_gate")) for c in cfgs)
        print(f"   {name:<38} V={best[0]:7.3f}  thr={best[1]} expand<={best[2]}")


def c4():
    print("\n4. Habitual numbing when suffering fades (S0=6, no shocks, no clean relief); mean V t0-150")
    base = dict(LIKE, S0=6.0, numb=True, shocks=False, skill=False, ban=("relief", "numb"))
    for name, kw in [("nothing (ordinary pleasures only)", {}),
                     ("bridge: numb first 2 periods only", dict(numb_habit=99, numb_first=2)),
                     ("habit: numb if S>0.5 or urge>1", dict(numb_habit=0.5)),
                     ("habit: numb if S>2 or urge>1", dict(numb_habit=2.0))]:
        m, out = M(dict(base, **kw), hi=150, full=True)
        n = np.mean([o[1]["uses"].get("numb", 0) for o in out])
        print(f"   {name:<36} V={m:7.3f}  numb uses={n:5.1f}  final S={np.mean([o[1]['st']['S'] for o in out]):.2f}")


def c5():
    print("\n5. Urge surfing: probability pi that the urge steers (salience biased, feed present)")
    base = dict(feed=True)
    def uses(cfg):
        m, out = M(cfg, full=True)
        u = np.mean([o[1]["uses"].get("skill", 0) + o[1]["uses"].get("sensitizing", 0) for o in out])
        return m, u
    for pi in [1.0, 0.75, 0.5, 0.25, 0.0]:
        m, u = uses(dict(base, pi=pi))
        print(f"   pi={pi:<5} V={m:7.3f}  skill+sensitizing uses={u:5.1f}")
    print("   Underuse decomposition at pi=1 (uses of skill+sensitizing; V):")
    ref = uses(dict(base, pi=0.0))[1]; b = uses(dict(base, pi=1.0))
    for name, kw in [("flat salience", dict(sal="flat")), ("wanting habituates 1x", dict(motf=1.0)),
                     ("no sensitization", dict(sens_on=0)), ("flat salience + no sensitization", dict(sal="flat", sens_on=0)),
                     ("no feed in the world", dict(feed=False))]:
        m, u = uses(dict(base, pi=1.0, **kw))
        print(f"   {name:<34} uses={u:5.1f} (recovers {(u - b[1]) / (ref - b[1] + 1e-9):5.0%} of gap; "
              f"liking-driven {ref:.0f}, urge {b[1]:.0f}) V={m:.3f}")


def c6():
    print("\n6. Acquired taste (K=2, l0=-0.5, 60 planned exposures, then free choice); 20 seeds")
    for name, kw in [("massed: 3 per period", dict(sched={"acquired": 1}, burst=3)),
                     ("spaced: 1 every 3 periods", dict(sched={"acquired": 3})),
                     ("spaced, distressed (S0=5)", dict(sched={"acquired": 3}, S0=5.0)),
                     ("widely spaced: every 8", dict(sched={"acquired": 8}))]:
        out = [run(dict(LIKE, acq=True, skill=False, **kw), s) for s in range(20)]
        a = [next(x for x in o[1]["W"] if x["kind"] == "acquired") for o in out]
        acq = np.mean([not x["quit"] for x in a])
        fresh = np.mean([x["l"] + P["ACQ_A"] * (1 - np.exp(-x["F"] / P["ACQ_SIG"])) * x["ma"] for x in a])
        neg = np.mean([x["n"] for x in a if x["quit"]] or [np.nan])
        print(f"   {name:<28} P(kept trying)={acq:4.0%}  quit at exposure {neg:5.1f}  rested liking at end "
              f"{fresh:+.2f}  V={np.mean([o[0].mean() for o in out]):.3f}")


def c7():
    print("\n7. Broad social vs broad solo (8 solo sources; social plan k slots/period when battery>=0.4)")
    types = {"average": {}, "low sociability": dict(gamma=0.6),
             "solitude is my relief": dict(gamma=0.8, rho_al=0.10)}
    for tname, kw in types.items():
        solo = M(dict(LIKE, profs=list(range(8)), people=0, **kw))
        res = {n: max(M(dict(LIKE, profs=list(range(8)), people=n, soc_slots=k, ban=("social",), **kw))
                      for k in [1, 2]) for n in [1, 2, 3, 4, 6, 12]}
        bn = max(res, key=res.get)
        print(f"   {tname:<22} solo {solo:6.3f} | social by #people " +
              " ".join(f"{n}:{v:.3f}" for n, v in res.items()) + f" | best {bn}")


def c8(seeds=40, N=12, Tp=200):
    """Pair: simplified, standalone. Same satiety/recovery/reference/loss/competence params."""
    print("\n8. Pairs (simplified: 12 joint activities, taste overlap 0, mudita 0.5, learning 0.05)")
    res = {}
    for strat in ["solo", "compromise", "turns", "overlap"]:
        tot = []
        for sd in range(seeds):
            rng = np.random.default_rng(sd)
            L = np.clip(1 + 0.4 * rng.normal(size=(2, N)), 0, 2); H = np.ones((2, N))
            Rf, val = np.zeros(2), 0.0
            for t in range(Tp):
                fav = np.argmax(L * H, axis=1)
                if strat == "solo":
                    pick, joint = fav, False
                else:
                    i = {"turns": fav[t % 2], "compromise": np.argmax(np.min(L * H, axis=0)),
                         "overlap": np.argmax((L * H).sum(0))}[strat]
                    pick, joint = np.array([i, i]), True
                y = L[[0, 1], pick] * H[[0, 1], pick]
                if joint:
                    y = P["AMP"] * y + 0.5 * y[::-1] + P["BUNDLE"] + P["COMP"]
                for p_ in (0, 1):
                    d = y[p_] - Rf[p_]
                    val += d if d >= 0 else P["LOSS"] * d
                    Rf[p_] += P["K_REF"] * (P["PHI"]["social"] * y[p_] - Rf[p_])
                    used = np.zeros(N, bool); used[pick[p_]] = True
                    H[p_, used] -= P["ALPHA"]["sensory"] * H[p_, used]
                    H[p_, ~used] += P["REC"] * (1 - H[p_, ~used])
                if joint:
                    i = pick[0]; d = L[1, i] - L[0, i]
                    L[0 if d > 0 else 1, i] += 0.05 * abs(d)
            tot.append(val / Tp / 2)
        res[strat] = np.mean(tot)
    print("   " + "  ".join(f"{k} {v:.3f}" for k, v in res.items()))


def c9():
    print("\n9. Which expansions last: add one source at t=100 to a world without skill/sensitizing")
    base = [run(dict(LIKE, skill=False), s)[0] for s in range(8)]
    for k in ["material", "sensory", "social", "skill", "relief", "sensitizing"]:
        d = np.array([run(dict(LIKE, skill=False, add=k), s)[0] - base[s] for s in range(8)])
        a, b = d[:, 100:200].mean(), d[:, 200:300].mean()
        print(f"   {k:<12} early {a:+.3f}  late {b:+.3f}  kept {b / a if a > 0 else float('nan'):5.0%}")


def c10():
    print("\n10. Arousal x equanimity (liking-driven, standard world)")
    for a in [0.2, 0.5, 0.8]:
        r = [M(dict(LIKE, a=a, e=e)) for e in [0.0, 0.8]]
        print(f"   a={a}: e=0 {r[0]:.3f}  e=0.8 {r[1]:.3f}  equanimity gain {r[1] - r[0]:+.3f}")


def c11():
    print("\n11. Feeds (urge steers 80%): share of slots, felt yield per use, cached wanting vs liking")
    for pi in [0.8, 0.0]:
        m, out = M(dict(pi=pi, feed=True), full=True)
        m0 = M(dict(pi=pi, feed=False))
        n = sum(sum(o[1]["uses"].values()) for o in out)
        f = sum(o[1]["uses"].get("feed", 0) for o in out)
        fy = np.mean([y for o in out for y in o[1]["feed_y"]] or [0])
        oy = np.mean([y for o in out for y in o[1]["other_y"]])
        fd = [x for o in out for x in o[1]["W"] if x["kind"] == "feed"]
        wl = np.mean([P["SAL"]["feed"] * x["mot"] * (x["v"] + x["w"]) for x in fd])
        print(f"   pi={pi}: feed share {f / n:4.0%}, feed yield {fy:.3f} vs other uses {oy:.3f}, "
              f"feed wanting {wl:.2f}, competence from feed 0; V with feed {m:.3f} vs without {m0:.3f}")


# ------------------------------------------------- default vs expansionist life
DEFAULT = dict(pi=0.5, bg=0.5, a=0.75, feed=True, numb=True, people=1, acq=True,
               sched={"acquired": 1}, burst=3)
EXPANSIONIST = dict(pi=0.1, bg=0.0, a=0.5, feed=True, numb=True, ban=("feed", "numb", "social"),
                    people=3, soc_slots=1, rhythm=True, acq=True, relief="gradient", thr=2.0,
                    practice="EC", sched={"skill": 3, "sensitizing": 4, "acquired": 3, "practice": 3})
ABLATE = {"choice (urge steers)": dict(pi=0.8),
          "attention mode (background)": dict(bg=0.5),
          "arousal (high)": dict(a=0.75),
          "practice (no equanimity/release)": dict(practice=None, sched={"skill": 3, "sensitizing": 4, "acquired": 3}),
          "relief policy (no gradient)": dict(relief="policy"),
          "numbing + feed allowed": dict(ban=("social",)),
          "social (1 person, unplanned)": dict(people=1, soc_slots=0, ban=("feed", "numb")),
          "acquired taste massed": dict(sched={"skill": 3, "sensitizing": 4, "acquired": 1, "practice": 3}, burst=3),
          "no skill/sensitizing plan": dict(sched={"acquired": 3, "practice": 3})}


def lives():
    print("\nLIVES (10 seeds, mean V per period over all 300 periods; and t200-300)")
    d, de = M(DEFAULT, 10), M(DEFAULT, 10, lo=200)
    x, xe = M(EXPANSIONIST, 10), M(EXPANSIONIST, 10, lo=200)
    print(f"   default      {d:.3f}  late {de:.3f}\n   expansionist {x:.3f}  late {xe:.3f}  gap {x - d:+.3f} (late {xe - de:+.3f})")
    dn = M(dict(DEFAULT, numb=False), 10)
    print(f"   default with no numbing source in its world {dn:.3f}  gap {x - dn:+.3f}")
    print("   Ablation: revert one component of the expansionist life to default (loss of V; share of gap)")
    for name, kw in ABLATE.items():
        a = M(dict(EXPANSIONIST, **kw), 10)
        print(f"   {name:<34} {a:.3f}  loss {x - a:+.3f}  ({(x - a) / (x - d):5.0%})")
    print("   Add one component to the default life (gain)")
    for name, kw in [("urge surfing pi=0.1", dict(pi=0.1)), ("focused mode", dict(bg=0.0)),
                     ("moderate arousal", dict(a=0.5)), ("ban numbing+feed", dict(ban=("feed", "numb"))),
                     ("3 people, planned", dict(people=3, soc_slots=1, ban=("social",)))]:
        print(f"   + {name:<32} gain {M(dict(DEFAULT, **kw), 10) - d:+.3f}")


def mechanisms():
    """Switch one mechanism off in BOTH lives; how much of the gap is left?"""
    print("   Mechanism ablation (switched off in both lives): default / expansionist / gap")
    zero_phi = {k: 0.0 for k in P["PHI"]}
    for name, kw in [("none (full model)", {}), ("reference points (phi=0)", dict(PHI=zero_phi)),
                     ("loss weight (LOSS=LAM=1)", dict(LOSS=1.0, LAM=1.0)), ("distress numbing (g=1)", dict(GS=0.0)),
                     ("attention capture", dict(CAPT=0.0)), ("categorizing dulling", dict(K0=0.0)),
                     ("numbing rebound", dict(REB=0.0, BUILD=0.0, MU=0.0)), ("competence", dict(COMP=0.0)),
                     ("anticipation", dict(ANT=0.0)), ("convex grief", dict(GRIEF=0.0)),
                     ("sensitization", dict(SENS=dict(feed=0.0, numb=0.0, relief=0.0), SENS0=0.0))]:
        old = {k: P[k] for k in kw}; P.update(kw)
        d, x = M(DEFAULT, 10), M(EXPANSIONIST, 10)
        P.update(old)
        print(f"   {name:<30} {d:7.3f} {x:7.3f}  gap {x - d:+.3f}")


if __name__ == "__main__":
    print(__doc__.split("\n")[0])
    print({k: v for k, v in P.items() if not isinstance(v, dict)}, "\n")
    for f in [c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, lives, mechanisms]:
        f()
