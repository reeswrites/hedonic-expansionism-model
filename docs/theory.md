# Hedonic expansionism: the theory

This document states the theory that the code in this repository tests: why it is worth asking, what it claims, which value commitments it rests on, how it relates to existing work, the strongest objections, and what would count against it. Each claim links to the proof, script or saved result that bears on it. Every assumption the model makes, including the implicit ones, is listed in [assumptions.md](assumptions.md).

> **Status.** Exploratory and not peer reviewed. The formal model is a toy. Almost every numeric parameter is invented, so the model can show which claims *follow from* the commitments, which need extra premises, and which are false as stated. It cannot show how large any effect is. Read results as directions, not sizes.

**Contents**

1. [Motivation](#1-motivation)
2. [Thesis](#2-thesis)
3. [Value commitments](#3-value-commitments)
4. [Sub-claims](#4-sub-claims)
5. [Content constraints](#5-content-constraints)
6. [Relationship to hedonism and to prior work](#6-relationship-to-hedonism-and-to-prior-work)
7. [Objections and replies](#7-objections-and-replies)
8. [Open problems and falsifiers](#8-open-problems-and-falsifiers)

---

## 1. Motivation

### Tastes are usually treated as fixed

Most formal accounts of well-being take a person's tastes as given and ask how to satisfy them.

- **Economics.** Stigler and Becker's "De Gustibus Non Est Disputandum" (1977) holds underlying tastes stable across people and time and explains apparent taste change through accumulated "consumption capital." Welfare analysis by revealed preference goes further: what a person chooses *is* the measure of what is good for them, so there is no standpoint from which to ask whether they could come to like something better. Work on endogenous preferences (Bowles 1998) is the main exception, and it is usually framed as a problem for welfare comparison rather than an opportunity.
- **Welfare theory.** Desire-satisfaction theories score a life by how well its desires are met, so changing what one desires is at best neutral. Hedonistic theories score a life by its pleasure and suffering but, in practice, also take the sources of pleasure as fixed and ask how to arrange them.
- **Psychology.** Liking is often measured as a stable trait or a set point that life events perturb and that well-being reverts to.

There are good reasons for this. Fixed tastes make choice data interpretable, protect against paternalism ("you should want something else"), and match the observation that people adapt to most changes in circumstances.

### The question this theory asks instead

Tastes demonstrably change. Most adults like things they disliked as children (coffee, bitter greens, chili, sad music); repeated exposure raises liking for unfamiliar foods and music (Zajonc 2001; Wardle et al. 2003; Szpunar et al. 2004); people acquire tastes from those around them (Birch 1980); and expertise changes how things are experienced, though not always for the better (Rocklage et al. 2021). If tastes can grow, then a theory of well-being has to ask a question that the fixed-taste framing rules out:

> **Is coming to like more things, and to like things better, a good in its own right, and if so, when is it worth pursuing, and which kinds of new liking count?**

Hedonic expansionism is an answer to that question, framed within ethical hedonism. It does not claim that tastes *should* change, or that anyone has a duty to change theirs. It claims that the capacity to like is a lever on how well a life goes, that the lever has predictable limits, and that those limits can be stated precisely enough to test.

---

## 2. Thesis

**Coming to like more things, and to like things better, is a central derived good: the most robust way to get more pleasure over a life. What a person comes to like also matters.**

In one sentence: *how good a moment can feel probably has a ceiling, but the number of routes to it does not. Liking is fractal (anything liked splits into likable parts and combines into likable wholes), and other people's pleasures can become routes too. Expansion grows those routes, outward, inward and across people, so that more of a life is lived near the ceiling. It pays only when calm grows with it and once whatever is currently binding has been released. It targets activities, skills and capacities, not acquisitions or statuses.*

### Three aims and two dimensions

A pleasure-centred life has three aims: **enjoy** what one already likes, **extend** the healthy time in which to enjoy it, and **expand** what one is able to enjoy. This theory is about the third. The aims act on two dimensions:

- **Baseline:** how acceptable ordinary experience feels (ease, security, relief; what the Epicureans called *katastematic* pleasure). Baseline gains are bounded, because relief tops out when suffering reaches zero.
- **Reach:** how high and how widely pleasure can go (peaks, new sources, finer appreciation; *kinetic* pleasure). Reach is bounded in intensity per moment, but not in the number of routes to that intensity.

Enjoying uses the baseline and reach one already has. Extending multiplies both by time. Expanding is how reach grows. The two dimensions are coupled: suffering is often a bottleneck on reach, not only a weight on baseline, because threat and numbing suppress liking as well as adding pain.

### The parts of the thesis, and where each is tested

| Part | Claim | Where tested |
| --- | --- | --- |
| Ceiling per moment | Pleasure in a moment saturates. Under fixed time, breadth alone has bounded, fast-diminishing returns. | [P2](../proofs/P2_breadth_bounded.md) (proved); [hx_model.py](../model/hx_model.py) |
| Open-ended routes | Reach is open-ended only if liking strength is unbounded through depth or discovery; breadth's job is resilience and rest, not open-endedness. | [P2](../proofs/P2_breadth_bounded.md), [P3](../proofs/P3_expansion_worth_it.md) |
| Liking is fractal | Finer resolution can only add to what a moment delivers, *if* aversive parts cannot capture attention. | [Refinement lemma](../proofs/refinement_lemma.md) (proved); [hx_model_v1.py](../model/hx_model_v1.py), [hx_v1_wall.py](../model/hx_v1_wall.py) |
| Outward | New sources: acquired tastes, with spacing deciding whether a taste forms and complexity how long it takes (how long it *lasts* is assumed, see [hx_durability.py](../model/hx_durability.py)); engaged rather than passive returns, and bridges, getting one in; a leave-when-below-average rule (marginal value theorem) almost never acquires them (proved given the average), committed spaced returns or choice that anticipates growth do. Tastes must also be found, remembered and kept up as the world changes. | [hx_acquired_taste.py](../model/hx_acquired_taste.py), [hx_foraging.py](../model/hx_foraging.py), [F1](../proofs/F1_leave_rule.md), [hx_learning_forager.py](../model/hx_learning_forager.py), [hx_choice_mix.py](../model/hx_choice_mix.py), [hx_discovery.py](../model/hx_discovery.py), [hx_memory.py](../model/hx_memory.py), [hx_drift.py](../model/hx_drift.py) |
| Inward | Finer appreciation of familiar sources (resolution), which pays only with equanimity and concept release. | [hx_model_v2.py](../model/hx_model_v2.py), [hx_v2_symmetric.py](../model/hx_v2_symmetric.py) |
| Across people | Others' pleasures registering as one's own (*mudita*), and tastes transmitted through relationships. | [S1–S3](../proofs/S_social.md); [hx_social.py](../model/hx_social.py), [hx_pair.py](../model/hx_pair.py) |
| Pays only with calm | Without equanimity, more resolution reveals more aversive parts and can make life worse. | [Refinement lemma (b)](../proofs/refinement_lemma.md); [results/hx_model_v1.txt](../results/hx_model_v1.txt) |
| Once what binds is released | Effort should be weighted toward relieving suffering in proportion to how much it binds. | [P4](../proofs/P4_bottleneck.md), [P4b](../proofs/P4b_numbing_loop.md), [P4c](../proofs/P4c_pleasure_relief_crossover.md) |
| Activities, not acquisitions | Under adaptation calibrated by kind of good, skill-building and sensitizing sources keep paying; purchases and circumstances fade. | [hx_adaptation_ladder.py](../model/hx_adaptation_ladder.py); [results](../results/hx_adaptation_ladder.txt) |

The thesis has been revised as the model was built. An earlier version said "baseline is bounded and reach is open-ended." Formalizing it showed that breadth alone cannot deliver open-endedness under a fixed time budget ([P2](../proofs/P2_breadth_bounded.md)), which led to the current version: the ceiling is per moment, and open-endedness lives in the number of routes and in depth.

---

## 3. Value commitments

The theory rests on **ethical hedonism**: pleasure is the only thing good in itself and suffering the only thing bad in itself. Everything else, including expansion, matters because of its effects on pleasure and suffering. These commitments are value choices, not findings. The model takes them as inputs; see the NORMATIVE rows of [assumptions.md](assumptions.md#1-values-and-normative-choices).

### Ethical, not psychological, hedonism

Pleasure is what matters, but people do not automatically pursue it. Wanting and liking come apart (Berridge and Robinson 2016), which is why expansion takes effort, practice and design rather than happening on its own. The theory makes no claim that people are pleasure-maximizers.

### Two levels

- **Prudential (how a life goes):** a life goes well as its pleasure exceeds its suffering over its whole length. In the model this is $V = \sum_t \delta^t (P_t - \lambda S_t)$.
- **Moral (how to treat others):** causing suffering is wrong whoever suffers, and everyone's pleasure and suffering count. On hedonism, anything that can feel counts.

### Quantity, not rank

There is no hierarchy of "higher" over "lower" pleasures, unlike Mill. Intensity, duration and renewal are what count. Breadth matters because more sources, and renewing ones, yield more over a life and buffer losses, not because some tastes are more refined.

### Suffering weighting is a normative choice

The model weights suffering above pleasure ($\lambda > 1$; 1.5 or 2 depending on the script). This is a **value choice**, not a calibration. Loss aversion (about 2 in choice data; Brown et al. 2024) is a decision weight, and in experience losses hurt less than people forecast (Kermer et al. 2006; Gal and Rucker 2018). If suffering inputs are already measured in felt intensity, an extra $\lambda$ double-counts negativity bias ([evolution_cognition.md §2](../prior-art/evolution_cognition.md)). The theory's position is that honest measurement of intensity already gives suffering more weight in most real cases, and that $\lambda$ should be swept, not cited. The current scripts do not sweep it; see [assumptions.md](assumptions.md#1-values-and-normative-choices).

### Freedom is a rule-level constraint

Freedom is not a third value beside pleasure and suffering. It is the rule that reliably protects both, justified at the level of practices rather than single acts (a two-level or rule-consequentialist structure). It does three jobs: being controlled or trapped causes suffering in its own right; without real options, liking cannot be told apart from adaptation; and it fixes how goods may be pursued, by offering rather than imposing. In practice freedom means three conditions: a **floor** (basic security, so nobody likes something just to survive), a **menu** (real, visible alternatives) and an **exit** (leaving stays cheap at every point, including the internal exit of not acting on an urge). Freedom as a rule is argued, not modeled ([§8](#8-open-problems-and-falsifiers)).

### Permission, not obligation

Expansion is a good available to a person, never a standard to hold others to. This follows partly from the freedom rule and partly from the model: the condition for an expansion attempt to pay ([P3](../proofs/P3_expansion_worth_it.md)) fails whenever the horizon is short, the attempt is costly, or the person is under threat, so for many people at many times *not* expanding is correct. Guardrails that follow:

1. First person only: never a reason to pressure someone past their own boundaries.
2. Basic needs first: material security and safety come before taste work.
3. Curiosity-driven and reversible; expansion under pressure does not count.
4. "I don't like this" stays final in the moment, even if liking can change in principle.

### Other commitments

- **Expansion is derived, but special.** It matters only because it yields more pleasure, but, like health, it helps in almost any life whatever one's plans (what Rawls called a primary good). [P3](../proofs/P3_expansion_worth_it.md) makes "derived" exact.
- **Suffering is never good in itself, but choosing it can be.** People choose hardship that matters to them (grief, hard projects, sacrifice). Freedom permits the choice, and the balance counts what the hardship yields.
- **Causing is worse than allowing, but allowing still counts.** Failing to prevent suffering is bad, discounted by cost and distance. This position is provisional.

---

## 4. Sub-claims

### 4.1 Liking, not wanting

The good is expanding **liking** (the felt pleasure of having or doing something), not **wanting** (craving, the pull toward it). Wanting may be strong; the failure is when wanting, rather than liking, decides what one does.

Mechanism. Liking and wanting run on different systems: wanting on large, robust dopamine circuits that can sensitize into compulsion; liking on small, fragile "hedonic hotspots" (Berridge and Robinson 2016). The model treats wanting the way reinforcement learning does: a **cached prediction** of how good a source was, plus **incentive sensitization** that grows with use (following the form in Zhang et al. 2009).

What the model shows ([P7](../proofs/P7_wanting.md); [hx_p7.py](../model/hx_p7.py)):

- **Per-period loss (proved).** Even calibrated wanting misleads, because a cached prediction misses habituation (it overrates what was good last time) and misses renewal (it underrates what has recovered since).
- **Lock-in (proved).** With sensitization, the urge's favourite can lock in: it is chosen every period, its freshness goes to zero, and the loss approaches the full liking of the best alternative. This is addiction in the model: wanting rising while liking falls.
- **Urge surfing pays (simulated).** Letting the urge steer less often raised value in 1,499 of 1,500 random-world checks; the exception is real, where liking-greedy choice fails to rest its favourites (see [claim_types.md](claim_types.md)). The urge still arrives at full strength; it just doesn't steer. This matches Bowen and Marlatt (2009), where urge surfing left urges unchanged but reduced smoking. A general proof is open.
- **Cutting craving raises pleasure more than it evens life out (simulated).** In the combined model with an engineered feed present, going from full urge steering to none raised gross pleasure about 70% (about 45% in the default life, where value stays negative without calm) and cut suffering only slightly; about 90% of the gain was extra pleasure, from time moved off the feed onto skills that keep giving. Ups and downs stayed about the same size (pleasure varied a little *more*), while periods below zero fell from 7% to 1%. Two opt-in versions of *felt* craving extend this: if unmet urges are felt as tension, urge surfing alone keeps 70–90% of the gain and weakening the urge itself adds the rest; if sensitized wanting raises the reference point for a kind of good, craving makes pleasure fall over time and cutting it reverses the decline. Both sizes are invented. The growth figures are noisy and not monotone in steering, so the trend claims are weak ([hx_craving.py](../model/hx_craving.py)).
- **Expand or flatten? (simulated, sizes invented).** Contemplative traditions pair less craving with equanimity, which may even out liking, and some teachers claim liking grows more vivid. Coupling each to the drop in craving ([hx_equanimity.py](../model/hx_equanimity.py)): pulling liking toward its average is close to free (fewer disappointments offset lower highs, and choices shift only a little, toward curiosity-driven sources), and no amount of it cancels the gain from cutting craving. The real cost comes if indifference also makes choice careless: then full flattening gives back about two-thirds of the gain in the feed world, though it still beats craving-led choice everywhere tested, and in the default life careless choice actually helped by breaking up numbing habits. Calm (felt distress down) is the biggest addition under chronic distress (+1.1 net value, against +0.4 for 20% more vivid liking); without much distress, vividness adds slightly more. So in the model the package expands rather than flattens, but most of the expansion is from less craving and less distress, and only the untestable vividness claim makes liking itself grow.
- **Wanting's pace is the wrong pace.** Massed, urge-paced exposure keeps a new taste from forming ([hx_acquired_taste.py](../model/hx_acquired_taste.py); Galak et al. 2013 found people self-pace consumption too fast and enjoy it less).
- **Liking that only looks at now is also myopic (simulated).** In [hx_choice_mix.py](../model/hx_choice_mix.py) a forager chooses by a weighted mix of wanting (hx_combined's urge), present liking and anticipated growth (one more use's rise in liking, over a horizon). Present liking beat wanting in every habitat (98–100% of redrawn worlds), but never returned to a taste not yet liked. Adding anticipation acquired about 3.6 of 4 such tastes and more than doubled long-run pleasure (100% of worlds), even with half the "growing" candidates duds. Blending wanting into every choice collapsed past a weight of about 0.4 (sensitization compounds inside the score), while letting the urge pick some slots outright degraded gracefully. A liking log of last-felt values also misses recovery: alone, it got stuck. So the liking side of "liking, not wanting" should be read as liking *including anticipated growth*; the combined model agrees with this finding only when its anticipation hook is on ([§6b](#6b-robustness-what-survives-when-the-mechanisms-interact)).
- **Non-grasping wanting (draft; simulated, partly by construction).** The line is not wanting as such but wanting that is grasping or thirst-like. [hx_wanting.py](../model/hx_wanting.py) separates three properties: *calibration* (wanting tracks eventual liking: present value plus the growth a use brings, no lag, salience or sensitization), *no sting* (unmet wanting is not felt) and *direction* (an extra pull toward what is still growing). Liking can grow while wanting stays flat: the model's urge held level as candidate tastes gained about 1.4 in liking, and the cost was the sting of a flat urge still pointing at old favourites (35–47% of long-run pleasure, with no choice changed). Calibration was sufficient (it is the liking-plus-anticipation chooser by another name) and, when wanting decides everything, the only property that worked; direction is its forward-looking half (calibration to present liking plus direction reproduced it exactly), helps when the rest of choice is myopic, and cannot outbid a sensitized urge toward a feed; no sting matters only for wanting that is miscalibrated and overruled. So "liking, not wanting" can be refined to "wanting is fine when it is calibrated liking; what must go is lag, salience and sensitization" (finding 28).
- **Grabbing vs savoring.** The same pleasure used to escape distress (grabbing) rather than experienced when fresh (savoring) loses mainly by ignoring freshness, then turns compulsive as the urge grows ([P4c](../proofs/P4c_pleasure_relief_crossover.md); ablation in [hx_pleasure_relief_phased.py](../model/hx_pleasure_relief_phased.py)).

### 4.2 Baseline and reach

Baseline comes mostly from **conditions and relationships**: security, removal of stressors, and close, chosen company. Reach comes mostly from **skill, exposure, attention, and other people's tastes**. Solo practice (for example, training equanimity) belongs in every good plan, but in the model it is not the largest lever.

What the model shows:

- In the solo-versus-social model, some close, chosen company was optimal for 96% of simulated people, and the advantage came **mainly from shared relief** (lower suffering), with amplification, superadditive bundles and faster taste learning each adding little ([hx_social_vs_solo.py](../model/hx_social_vs_solo.py); [results](../results/hx_social_vs_solo.txt), T2). The size of shared relief is invented and decides the answer (T5: the social gain ranges from 1.8 with no shared relief to about 60 with strong relief). The direction is supported by social baseline theory (Coan and Sbarra 2015; Coan et al. 2006).
- Obligatory or non-close company was worth a fraction as much, and was optimal for far fewer people (62%). For people with low sociability, or whose relief comes from solitude, solitude was optimal ([hx_alone_vs_social.py](../model/hx_alone_vs_social.py)). This matches evidence that autonomy flips the effects of both company and solitude (Nguyen, Ryan and Deci 2018; Weinstein and Ryan 2010).
- Breadth mattered more than social versus solo: narrow lives (solitary, or dependent on one person) did worst; a broad social life beat a broad solo life on average only when ties relieve suffering *and* deepen over time, and its best size was 2–4 close people, not many ([hx_broad_social_vs_solo.py](../model/hx_broad_social_vs_solo.py)). This sits inside the innermost layer of social-network research (Dunbar 2020).

### 4.3 Weight effort by what binds

The more suffering binds, the larger the share of effort that should go to relieving it, but some effort always goes to expansion. This is a gradient, not a gate.

What the model shows:

- **Threshold (proved, myopic).** With relief that has less to do as suffering approaches zero, there is a unique distress level above which relief has the higher marginal value. The direct cost of suffering alone creates the threshold; numbing and blocked learning only lower it ([P4 Theorem 1](../proofs/P4_bottleneck.md)).
- **Gradient (proved, myopic).** With diminishing returns to each kind of effort, the optimal relief share is interior and rises smoothly with distress; splitting effort beat an all-or-nothing switch by up to 28% ([P4 Theorem 3](../proofs/P4_bottleneck.md); [hx_updates.py](../model/hx_updates.py)). This fits evidence that higher needs raise positive feeling even when lower needs are unmet (Tay and Diener 2011).
- **Three exceptions (proved, myopic).** When relief is nearly impossible (chronic pain), expansion becomes the lever. When expansion itself relieves (behavioral activation; Dimidjian et al. 2006), it can lead at every level. When stressors arrive faster than relief clears them, there is no "after the bottleneck": change the conditions, not the person ([P4 Proposition 4](../proofs/P4_bottleneck.md)). The last is the formal version of the quietism guardrail.
- **Which relief matters (proved + simulated).** Relief that preserves the capacity to like (security, rest, support, equanimity) beats numbing relief (avoidance, many drugs). Numbing is at best a bridge: one or two doses at acute distress, then clean relief. Habitual numbing locks into a loop exactly when the rebound is large relative to how fast relief and natural fading clear it, and with suffering that would fade on its own the loop is worse than doing nothing ([P4b](../proofs/P4b_numbing_loop.md)). This largely restates opponent-process theory (Solomon 1980; Koob and Le Moal 2001); the closed-form loop condition and the comparison with doing nothing are the additions.
- **Pleasure as relief (crossover proved).** Pleasure relieves suffering, but numbing stops it registering at high distress. Savoring out-relieves clean relief only below a distress level, so the simulated best policy has three phases: change conditions at high distress, relieve through savoring at moderate distress, expand at low distress ([P4c](../proofs/P4c_pleasure_relief_crossover.md)). That this three-phase policy is optimal is open.
- **Leave rules miss acquired tastes (simulated).** In [hx_foraging.py](../model/hx_foraging.py) pleasures are patches that deplete and regrow, with the acquired-taste capital as the forager's "digestion". A forager following the marginal value theorem (leave when the present value falls below the running habitat average; Charnov 1976; humans follow a learned version of this threshold, Constantino and Daw 2015) almost never acquires a complex taste. This is proved given the average ([F1](../proofs/F1_leave_rule.md)): after one try, a candidate can recover through rest only to its starting liking plus that try's learned gain, $\ell_0 + \beta_K$, so if the bar (the lower of the habitat average and the best other source) stays above that, it is never revisited. "Below average" alone is not enough, which is why the rule acquires some tastes in a poor habitat. Committed returns need at least $\lfloor\sigma_K\ln(A'_K/(A'_K-(E-\ell_0)))\rfloor$ tries to clear an average $E$: about 12 for the median candidate at the returns' own long-run average, exactly the script's trial count. Committing to spaced returns for a fixed number of tries, then judging by the same rule, acquired about 2.8 of 4 candidates and raised long-run pleasure in 90% of redrawn worlds. The acquisitions survive any assumption about whether complex tastes last longer; most of the pleasure gain doesn't (+0.66 per slot if they last longer, +0.18 with equal wear, about +0.02 if they wear out faster; [hx_durability.py](../model/hx_durability.py)). A richer familiar life shuts the leave rule's acquisitions down (95% of worlds). So does an engineered feed (always available, nothing to learn), though less strongly once the feed adapts like other sources and is chosen half the time by a wanting signal that overstates it (the mechanism of hx_combined.py): 75% of poor-habitat worlds, the rest tied. The first draft's never-wearing feed cut acquisitions in 95% of worlds, but it also raised the leave rule's pleasure and narrowed the returns' lead; the realistic feed does neither reliably. Distress shrinks the returns' edge (82% of worlds).
- **Counting growth fixes the leave rule (simulated).** A forager that also counts the skill each visit adds, and learns from noisy experience how deep a candidate goes ([hx_learning_forager.py](../model/hx_learning_forager.py); a Bayesian posterior over complexity and starting liking), returns on its own: 3.65 of 4 tastes against the leave rule's 0.05 and committed returns' 2.8, at almost no cost from learning (it matched a forager told the truth). Across worlds it beat the leave rule in 100% and tied committed returns. What stops it is a pessimistic prior: expecting new things to be shallow, it leaves after one try and never gathers the evidence that would correct it; noise and impatience barely mattered. Under distress it kept more of its edge than fixed returns (2.5 vs 0.55 of 4), assuming it knows how distressed it is.
- **Safety first for taste formation.** If distress lowers the chance of trying and of continuing after an unpleasant exposure, acquirable tastes become permanently missed, because a source filed as bad is never resampled ([hx_acquired_taste.py](../model/hx_acquired_taste.py); mechanism from Delaney, Jacobson and Moenig's "Preference Discovery").

### 4.4 Grow sensitivity and calm together

Expansion turns up the volume on everything. Without equanimity, more awareness means more pain, or numbing as a defense. Three skills matter, in order: **equanimity** (no push or pull, so aversive parts do not capture attention), then **concept release** (labels do not replace sensation), alongside **clarity** (noticing more).

What the model shows:

- **Resolution without calm backfires (simulated).** Finer resolution reveals aversive parts that averaging had hidden; without equanimity, a little resolution helps and a lot makes life worse ([results/hx_model_v1.txt](../results/hx_model_v1.txt)).
- **Which part of calm matters (proved).** Softening unpleasantness, however completely, does not protect resolution; releasing attention capture does. An aversive part that takes an attention slot costs the slot even at full equanimity ([refinement lemma (b)](../proofs/refinement_lemma.md); [hx_v1_variant.py](../model/hx_v1_variant.py)).
- **Categorizing is a numbing defense (simulated).** Expertise dulls emotional intensity because experts categorize (Rocklage et al. 2021, more than 700,000 consumers). Modeling categorization as dulling both pleasant and aversive parts reproduces this, and implies that dropping labels without equanimity makes things worse, while equanimity first and then concept release works best ([hx_v2_symmetric.py](../model/hx_v2_symmetric.py)). The "dulls both ways" assumption is weakly supported; see [§7](#7-objections-and-replies).
- **Arousal (simulated).** High arousal sharpens attention capture, so equanimity matters most when keyed up; moderate arousal was best even for people whose ideal is high; calm pleasure's longer carryover raised daily totals ([hx_arousal.py](../model/hx_arousal.py); [stimulation_challenge.md](../prior-art/stimulation_challenge.md); McManus et al. 2024).
- **When calm has to be bought (simulated, draft).** The results above compare levels of equanimity as if free. Made a skill that takes practice time, builds along a learning curve and fades without practice, with its time course set from meditation-training studies (weak evidence; one period read as a day), practice paid back in about four to five months under chronic distress, six to seven under elevated distress, and not within two years in an ordinary life. "Grow calm with sensitivity" then holds where dislikes are strong; where they are mild, noticing more pays without calm, and buying calm makes each slot given up costlier. Aimed at calm, the practice recovered its time cost far better than aimed at needing less or at expansion ([hx_equanimity_skill.py](../model/hx_equanimity_skill.py); finding 30 in the README; [prior-art §14](../prior-art/prior_art.md)).

### 4.5 Breadth and depth

Expansion goes **outward** to new things and **inward** to finer appreciation of familiar ones. Because liking is fractal, these are the same operation at different scales. It is not refinement toward one correct taste. *Qualified (simulated):* if learned capital costs upkeep from a limited capacity, the two draw on one budget and compete; see the last bullet below.

What the model shows:

- **Breadth is bounded under fixed time (proved).** With a fixed time budget, new sources mainly buy rest for old ones: the marginal gain falls like $1/n^2$ ([P2](../proofs/P2_breadth_bounded.md)). So breadth's distinctive job is **resilience and recovery time**, especially for novelty-based pleasures that recover only slowly, through forgetting ([P1, slow recovery](../proofs/P1_no_expansion.md)).
- **Depth raises the ceiling.** No amount of breadth exceeds $T \max_i \ell_i$; raising the best liking does. Depth applied to one source among many shrinks like $1/n$, so depth's edge is raising the ceiling, not escaping the time split ([P2, correction](../proofs/P2_breadth_bounded.md)).
- **Fractal liking moves the cap from time to attention.** Features of one activity do not compete for time the way activities do (one meal delivers flavour, texture, company and memory at once), so finer resolution can add routes without taking time from anything else ([hx_model_v1.py](../model/hx_model_v1.py)).
- **Under an upkeep budget, depth and breadth compete (simulated, invented parameters).** [hx_digestion_budget.py](../model/hx_digestion_budget.py) reuses the acquired-taste mechanism and adds forgetting of unused capital, a capacity (total load over capacity speeds the decay of every capital), and loss risk: each favourite can be lost, with grief convex in its share of pleasure (the P5 convention), and is replaced by an unlearned one. The capacity is motivated by Tinker, Mangel and Estes 2009, whose foragers keep complex handling skills for only a few prey types; that is an assumption of their model. With a budget, going from 2 to 8 deep sources turns from +0.6 to −0.2 (units budget) or −0.5 (skills budget), the best number of sources falls as their depth rises, and the interaction is negative in 95–100% of redrawn worlds. Losses alone already make depth and breadth compete (78% of worlds without a budget), because a lost deep taste takes its capital with it. What the budget counts decides which side it favours: a budget on units of skill treats depth and breadth alike (so "same operation" survives as "same currency", but they now compete); a budget on the number of skills makes depth cheaper. Either way, the claim that depth sidesteps the competition breadth faces does not survive a budget. Mixes of deep and shallow sources beat pure depth in 0–2% of worlds. When losses were frequent and grief heavy, pure shallow breadth won outright, which is P5's resilience result reappearing; mixes never came out best. *Second draft:* the first draft had no loss risk; adding it kept the budget result, created competition without a budget, and did not rescue mixes. *Durability exception* ([hx_durability.py](../model/hx_durability.py)): all of this assumes deep tastes wear out more slowly than shallow ones, an invented form. If they wear out at the same rate, a few deep sources lost to many shallow ones in every world without a budget, depth and breadth stopped competing without a budget (5% of worlds; they complement each other), and a mix beat pure depth (85%); if deep tastes wear out faster, these reverse further. A budget still made the competition stronger in every world. In this model, depth's advantage *is* durability; it holds only if complex tastes wear out at most about $1/\sqrt{1+K}$ as fast as simple ones.
- **Resilience needs convex grief (proved).** Breadth buffers losses *only if* losing a larger share hurts disproportionately. With linear grief breadth gives no protection; with concave grief, as prospect theory suggests, breadth *raises* expected grief and bundling wins ([P5/P6](../proofs/P5_P6_grief_and_bundles.md)). A superadditive bundle beats spreading its strands iff its bonus exceeds a closed-form threshold that rises with the suffering weight, the loss risk and the number of strands.
- **Breadth inside a region (simulated).** Liking sits in regions of features, and wear-out spreads to similar items, so varying within a liked region beats replaying one item (about 1.4× at the default spacing, 2.7× with no rest), up to a sweet spot of about one similarity width ([hx_variation.py](../model/hx_variation.py)). It pays only when satiation generalizes less widely than liking does, and comes from slow, boredom-like wear. Finer grain (expertise) raises what a region sustains only if one aims with it, and exactly cancels if discrimination and taste narrow together. This is depth and breadth as one move at a smaller scale: rotation among near neighbours.
- **Breadth across media (draft, simulated with invented parameters).** Activities done the same way (on a screen, seated, with directed attention, in words) may wear each other out. [hx_medium.py](../model/hx_medium.py) gives each activity a seven-feature medium profile (eyes, body, attention, arousal, symbolic, direction, company; from Claude, invented) and a screen workday as a non-optional load, then tests two rival mechanisms in the combined model. (A) *Shared-feature satiation* stretches the food finding that satiety spreads to similar foods (Rolls et al. 1981, 1982; Maier, Vickers and Inman 2007) to how an activity is done. (B) *A shared resource* is one directed-attention battery drained by any demanding activity, restored by detachment and offset by vigor from making (Sonnentag and Fritz 2007; Bennett et al. 2018; attention restoration's evidence is mixed, Ohly et al. 2016: 3 of 13 measures). Their fingerprints differ: under A a workday dulls screen leisure and spares demanding off-screen activity, and a day off screens restores it; under B a workday dulls everything demanding, and a soft day (even on a screen) restores it. Embodied breadth beat more screen variety under both (100% of 30 redrawn worlds), but under B only through lower demand: "twins" that differed only in eyes, body and symbolic gained nothing. Under A no single feature carried the effect (dropping any one left at least 90% of it); eyes and body tied on top, and a still, focused paper book barely helped, so "screen" stands in for the bundle rather than causing it.
- **In a changing world the liked region is upkept, not accumulated (simulated).** When sources drift, close and get replaced, and capital spreads to nearby features and fades when unused, the liked region grows fast and then holds a steady size while 23–41% of its content turns over per half-horizon ([hx_drift.py](../model/hx_drift.py)). The steady size is built in by constant forgetting; without forgetting, every policy keeps expanding. Under a budget the region about halves and returns shift liking toward acquired tastes rather than enlarging it. Roaming grows the widest region and the worst life: taste capacity and lived liking come apart.

- **Depth raises the bar (simulated, draft).** If each domain is judged against a bar that rises with its best experiences (range-frequency theory: Parducci 1965; Smith, Diener and Wedell 1989), depth's rising top makes the middle look worse, and the number of things still enjoyed shrinks ([hx_bar.py](../model/hx_bar.py), finding 25). In the model most of the shrinkage came from seeing flaws rather than from the bar; the bar's own share disappeared when things were judged per function (the effect something is for) instead of per domain or per finer feature, because depth sharpens formal judgment, not (by assumption) "does it do its job". Finer labels (Redden 2008) slowed satiation in every split. Equanimity restored most of the floor, by keeping judged gaps from capturing attention; irony restored it when amusement grew with the gap; company did not, and a cheap item spoiled a good moment whenever its gap or flaw captured attention. One bar also made depth cost more against breadth and made committed returns more necessary.

### 4.6 Capacity and content

Both the **capacity** to like (openness, sensitivity, calm) and the specific **content** liked carry weight. Investing in capacity pays more than spending on the moment because routes to reach are open-ended. Content is where the ethics lives ([§5](#5-content-constraints)).

Expansion should target **activities, skills and capacities, not acquisitions or statuses.** Hedonic adaptation is near-complete for purchases and circumstances but small for intentional, varied, attention-demanding activities (Sheldon and Lyubomirsky 2006; Kahneman and Thaler 2006; Di Tella et al. 2010; [adaptation_by_domain.md](../prior-art/adaptation_by_domain.md)). With adaptation calibrated by kind of good, an added skill-building source *grew* in value over time while an added purchase kept about 14% of its early gain; a social addition modeled as a fixed status adapted away, while the same addition modeled as varied activity kept about half ([hx_adaptation_ladder.py](../model/hx_adaptation_ladder.py); [results](../results/hx_adaptation_ladder.txt), E1 and E7). Relationships last as varied shared activity more than as a status.

Without any expansion, what happens to a fixed set of sources depends on their type: depleting sources go to zero, renewing ones settle at a positive level, and skill-building ones rise if skill growth outpaces habituation ([P1](../proofs/P1_no_expansion.md)). So "expansion is necessary for lasting well-being" is true only for a life running on depleting pleasures; for renewing ones, expansion is an improvement, not a rescue.

### 4.7 Borrow practices, not metaphysics

A practice from any tradition counts if its mechanism (attention, appraisal, state, social context) works without the belief, and it passes the content constraints. Examples: equanimity toward pain and urges (Buddhist "second arrow"); deliberate delight in others' good fortune (*mudita*); a weekly break from production; brief imagined loss to counter adaptation (mental subtraction); scheduling pleasant activities before motivation arrives (behavioral activation). Rebirth, karma, cessation as a goal, and causal claims for ritual are dropped. Evidence that ritual can survive disbelief: open-label placebo helped patients who knew the pills were inert (Kaptchuk et al. 2010). This sub-claim is argued, not modeled.

### 4.8 Meaning works mainly as quieting

Is meaning a pleasure, or a way of quieting suffering? The evidence favors quieting. In a daily-diary study (N≈1,949), purpose cut the rise in negative affect on stressor days by about 36% and left the positive-affect response unchanged (Hill et al. 2018); meaning-centered therapy reduced depression and hopelessness against an active control (Breitbart et al. 2015); and purpose relates strongly to how much pain interferes with life but weakly to its severity. In the theory's terms (suffering = pain × resistance), meaning lowers resistance, not pain. Meaning also appears to slow adaptation, by keeping attention engaged, and contributes only a small direct pleasure (King et al. 2006 show mood feeding meaning *judgments*, not the reverse). Two splits matter: having meaning quiets, while searching for it carries a small cost; and the meaning of a stimulus (harm or relief) can change pain intensity itself, a different mechanism from life purpose.

The model separates the accounts by their signatures: quieting's benefit is zero without suffering and grows with it; attention's is constant; pleasure's is small and constant; and the extra stress exposure of meaningful lives (Baumeister et al. 2013) is a cost. With all four on, the model reproduces the puzzle that meaningful lives contain *more* bad periods yet are better overall. Meaning and equanimity partly substitute, since both lower resistance. This gives "meaningful suffering" a hedonist reading: chosen hardship isn't good in itself; meaning makes it hurt less. See [hx_meaning.py](../model/hx_meaning.py) and [meaning.md](../prior-art/meaning.md).

### 4.9 Building over a finite, uncertain life

Expansion trades pleasure now for capacity later, so it depends on how a life is valued and how long it lasts. The life-span model compares four ways of aggregating a life (total; total with extra weight on the worst moments; peak-end of the whole life; peak-end of each year, summed), with and without pure time discounting, and three ways of blocking the conclusion that a long dull life beats a short intense one. Across all 24 combinations, building capacity when young and spending when old is optimal; the rule changes *when* to switch, not *whether* to build. Uncertainty about one's own hazard type barely matters (regret ≤ 2% against knowing it), except when death comes early: a policy chosen under uncertainty loses about 18% if death comes at 50 (4% under yearly peak-end). Payoff speed matters more: expansion that pays early is the hedge against a short life. Totals and yearly peak-end behave sensibly; whole-life peak-end ignores duration and isn't additive. Counting boredom and unmet needs as suffering is enough to block the long-dull conclusion (a dull life is net negative, so length makes it worse), while a calm, meaningful long life can still win. See [hx_lifespan.py](../model/hx_lifespan.py).

### 4.10 Fear of death is one more stressor, best met by practice

Fear of death fits the theory as distress by resistance: death salience hurts in proportion to how much one resists it, captures attention, and competes with pleasure for time. The model treats it that way and asks which response pays over a whole life. It is calibrated to the literature in [death.md](../prior-art/death.md): dread peaks in the 20s and declines with age (Russac et al. 2007); exposure-style therapy moves death anxiety much more than nonspecific practice (Menzies et al. 2018, from few trials, so discounted); suppression is followed by a small delayed rebound (Arndt et al. 1997; the downstream mortality-salience effects failed to replicate in Many Labs 4); and finitude raises savoring only under vivid or reflective framing (Cozzolino et al. 2004; Frias et al. 2011; O'Brien & Ellsworth 2012).

Four results, robust across suffering weights, skill decay rates and age profiles of dread:

- **Some practice usually beats none (87% of nearby settings), and a mix beats either kind alone at default settings (only 40% of nearby settings; it needs learning fast relative to skill decay, see [claim_types.md](claim_types.md)).** Alternating general equanimity with death-specific practice (death reflection, Epicurean argument, *maraṇasati*) was the best policy in 68 of 72 settings (with or without setting dread aside), against either practice alone at the same time cost. General calm covers ordinary distress too; death-specific practice learns faster on its target and, through reflection, adds some savoring.
- **Start early; practicing only during spikes barely pays.** Starting at 20 was worth roughly five times starting at 50, and an equal slot budget spent only when dread was high returned a third or less as much, because calm is hard to learn while distressed.
- **Whether death-specific practice beats general practice depends on two contested numbers:** how much of one's distress is about death, and whether facing finitude really raises savoring. With no savoring effect it loses to general practice; with a moderate one it wins clearly.
- **Setting dread aside outside practice helps only if it works.** Suppression on its own was the best policy in only 1 of 72 settings. Practicing and otherwise setting dread aside beat practicing alone when setting aside cut felt dread by about 30% or more; below that, the rebound and the loss of natural habituation made it worse. Focused distraction plausibly clears that bar; plain thought suppression probably doesn't.

This gives a hedonist reading of an old aim (Epicurus, the Stoics, Buddhist death contemplation): overcoming fear of death is worth pursuing because the fear is suffering, not because dying is unimportant; and the best route is ordinary skill-building, started early and kept up, with some deliberate contemplation of finitude in the mix. See [hx_death.py](../model/hx_death.py).

### 4.11 Finding, keeping and sharing tastes

Acquiring a taste presupposes finding it, remembering to go back, and, for many pleasures, other people showing up; and it needs a way in. Seven models add these to the foraging setting, and an eighth asks whether the advice holds for different kinds of forager:

- **Discovery costs time ([hx_discovery.py](../model/hx_discovery.py)).** Candidates must be found through noisy, time-costly looks. Returns still acquire far more than the leave rule (100% of worlds). With search sessions that run their full length (Dec 2026), steady search works through the small world and finds nearly everything knowing it for free would; finding is the limit only when search is rare or cut short (when sessions stopped at the first adoption, returns acquired about half as many as with free knowledge). Exploration has to be scheduled; a searcher that waits until everything known is below average almost never searches (90%). A recommender ranked by current taste finds far fewer acquirable tastes (98% of worlds) and buys no reliable pleasure in return, matching the direction of Holtz et al. 2020. Noisy browsing and an unbiased recommender now tie, leaning to the recommender (browsing's old edge came from the stopping rule). A friend "one step away" (overlapping on reasons and features, offset on items) ties with both.
- **Memory ([hx_memory.py](../model/hx_memory.py)).** If one chooses only among what comes to mind, forgetting costs committed returns, not the leave rule, because use refreshes memory and what is forgotten is the plan to return. A to-try list recovers most of the loss; a log of what one already likes barely helps and can make new tastes rarer. Variety recall (Galak, Redden and Kruger 2009) is a small, reliable add-on.
- **Anticipation and remembered value (draft; [hx_anticipation.py](../model/hx_anticipation.py)).** Two opt-in modules from the stimulation notes' spec: savoring and dread over the wait for a scheduled use (Loewenstein 1987), and peak-end memory of a source's last session as the value one returns by (Kahneman et al. 1993). Savoring shrank the cost of the combined model's skill schedule by 60–75% and made it pay in half of redrawn worlds (none before); dread never undid spacing; anticipating committed returns left finding 13's edge unchanged. Peak-end memory equalled session-mean memory, because committed returns keep sessions short, and weakened the to-try list's gain in finding 17 (LIKED raised in 50% of worlds vs 80% with true values) (finding 28).
- **Co-foragers ([hx_coforager.py](../model/hx_coforager.py)).** When others move time into feeds, rival pleasures get less crowded (a slope) and shared ones lose partners until they tip and collapse (an Allee effect). Relief dominates unless more than about 60% of what one enjoys needs others to show up, but the complex tastes learned with others drop out of the diet even when pleasure rises. Hosting helps before the tip; after it, little does.
- **Engagement, not exposure ([hx_engagement.py](../model/hx_engagement.py)).** "Digestion" splits into structural expertise, which generalizes along a structure axis to every item sharing it whatever its surface (Gordon and Holyoak 1983), and an engagement budget that distress drains. If passive uses teach a tenth of engaged ones and item learning spreads narrowly (Belke, Leder and Carbon 2015), a liked foothold opens 63% of a disliked region through engaged returns but 5% through passive replay (engaged beat passive in 94% of active worlds), along the anchor's structure rather than its surface. The region becomes likable before it is used: the favourite stays the best single option, so getting into the rest takes deliberate, budgeted tries, which learn most (88%) and cost pleasure meanwhile (88–94%). Distress slows all of this 2–6× and, when the budget never refills, stops it. The share reached is set by the assumed width of structural learning.
- **Bridges and blocks ([hx_bridges.py](../model/hx_bridges.py)).** At equal first-use push, a social push (Lewis, Gonzalez and Kaufman 2012; DeJesus, Shutts and Kinzler 2018) and pairing with a liked thing (evaluative conditioning, Hofmann et al. 2010) got the leave rule into tastes; a dependence-based drug bridge mostly didn't, because its pull exists only in withdrawal (Yeomans, Spetch and Rogers 1998). Committed returns with no bridge beat the best bridge (75% of worlds). What survives the bridge's removal is what exposure taught, not what the bridge conditioned. A style prejudice (Hargreaves 1984) blocks about three times as much as an equal dislike of one item, because neighbours can carry a disliked item but nothing spreads from untried ones. Anxiety costs tastes through search (fewer tries) and pleasure through learning. Sickness aversion, a very deep first dislike and pain-level doses of innately aversive things set limits (Rozin et al. 2013).
- **Contentment traps ([hx_search_inner.py](../model/hx_search_inner.py), part t; draft finding 27).** The repository author's idea: liking adapts to a mediocre situation, and the adaptation can keep one at a local maximum. Of three candidate mechanisms, only a search gate (look for new things only while life feels below good enough; Simon's satisficing) made traps: at defaults long-run pleasure settled just above the bar, 0.3–0.8 per slot below what the same world offered, while feeling fine (a trap in 30–65% of redrawn worlds, depending on durability, because depth depends on where the bar sits). Adaptation of liking toward a set point alone raised pleasure and cost no tastes (no trap in 100%); status-quo bias and trial costs alone cut lasting tastes by about 40% but barely touched pleasure (no trap in 95–100%). Adaptation turned a felt rut into a quiet trap, and at defaults moved the gated trap home, but only where it lifted the familiar life over the bar (weak across worlds). A small search share the gate can't switch off (75–85% of worlds), the growth dial of finding 22 (60–90%), and someone bringing new things to try (45–70%) each reopened the door; inner work aimed at entry and upkeep (finding 23) made the trap deeper (0–5%), because it works only on what one tries.
- **Search along named axes ([hx_axes.py](../model/hx_axes.py)).** A method for exploring art by holding one axis (audience, mood, movement, geography, lineage, form) per session and trying neighbours blind finds candidates; spaced returns to every find, whatever the first impression, are what turn them into acquired tastes (about 8× more; 85% of worlds). First impressions point away from acquirable tastes (deception in the sense of Lehman and Stanley 2011). One axis per session has no search advantage beyond saving setup time; rotating evenly insures against not knowing which axis pays. Far or linked axes beat local ones (80%), but the ranking among them is built into invented steps and links, and the Lévy prediction (long jumps win when targets are sparse; Humphries et al. 2010) did not show.
- **Temperaments ([hx_temperament.py](../model/hx_temperament.py)).** People differ stably in how they meet new things (food neophobia is heritable and goes with trait anxiety and lower openness: Cooke, Haworth and Wardle 2007; Knaapila et al. 2011; Jaeger, Chheang and Prescott 2021), how fast they tire of old ones (boredom susceptibility; Zuckerman, Eysenck and Eysenck 1978) and how they search (Lydon-Staley et al. 2021's hunters and busybodies). Built as bundles of existing parameters, six temperaments left the direction of the foraging advice unchanged: committed returns, scheduled exploration, moderate arousal and the depth-breadth verdicts held for all. What changed was the dose. A neophobe got much less from the standard ten-or-so tries and needed more, spread wider; for a seeker who searches hard when bored, boredom-driven search found more lasting tastes than the growth dial by searching more, at a cost in pleasure. The sizes are invented; the literature gives only directions.

### Limits on expansion

- **Sensors.** Genetic differences change the experience itself (bitterness sensitivity; cilantro tasting soapy). People can learn to like such things, but the experience stays different.
- **Gates, not brakes.** Disgust acts less like a brake to be released and more like a gate on what may come close. It tends to open rather than flip into liking, opens for valued people, and can close again under stress.
- **Real harm.** Benign masochism (liking chili burn, horror, sad music; Rozin et al. 2013) needs the "benign." Nausea and visceral pain are never enjoyed. "Liking" real danger means misjudging it as safe.
- **Add, don't erase.** New associations can be learned on top of old ones; attempts to remove core preferences fail and harm.
- **Return on investment.** Yield is high and cost low for activities, contexts, sensory and aesthetic tastes, genres and cuisines; yield is low and cost high for core disgust and deep aversions. Spacing matters: space exposures more widely the more aversive the start ([hx_acquired_taste.py](../model/hx_acquired_taste.py)). Complex targets are slower to acquire; that they last longer is an assumption the evidence doesn't settle ([hx_durability.py](../model/hx_durability.py)). Bridges get one to try, but what lasts is what the exposures taught; a prejudice against a whole style blocks more than a dislike of one item, a sickness-paired food stays disliked, and innately aversive things flip only below the pain point ([hx_bridges.py](../model/hx_bridges.py)).

---

## 5. Content constraints

Not every new liking is good: learning to enjoy cruelty is expansion too. These tests separate good expansion from bad. They do not assume that value exists independently of liking; content matters through its effects on pleasure and suffering, one's own and others'.

| Constraint | Test | Why it matters | What the model says |
| --- | --- | --- | --- |
| **Non-rivalrous** | Does the liking require someone else's loss? | Rules out cruelty, schadenfreude and status-taste. *Mudita* (delight in others' good) is the model case. | In a twelve-person model, envious agents ($\kappa < 0$) lowered welfare for everyone around them, not just themselves ([hx_social.py](../model/hx_social.py), S4). |
| **Renewal** | Does returning regenerate the pleasure or use it up? | Skilled pleasures deepen; novelty-based ones recover slowly, through forgetting. Moving attention from the surprise to the craft can turn a depleting pleasure into a renewing one. | Load-bearing: it decides which regime of [P1](../proofs/P1_no_expansion.md) a life is in. In the model, complex sources keep about 94% of peak liking after 600 exposures versus 49% for simple ones ([hx_acquired_taste.py](../model/hx_acquired_taste.py)), but that is an input: the invented assumption that complex sources wear out more slowly. With equal wear it is 80% vs 64%; if complex sources wear out faster, 58% vs 80% ([hx_durability.py](../model/hx_durability.py)). Whether skilled pleasures renew longer is open. |
| **Skill slope** | Does repeated engagement build capacity? | Pleasures that build skill keep paying; others plateau. | Skill pleasure ends higher than it started only if skill growth outpaces habituation, so it needs rest ([P1 sharpening](../proofs/P1_no_expansion.md)). Learning-progress sources held up best under a moving reference point ([hx_yield_reference.py](../model/hx_yield_reference.py)). |
| **Liking, not wanting** | Is there strong liking with a natural stopping point? | Separates taste from compulsion. Addiction is wanting rising while liking falls. Every pleasure also trains future desire, so ask what it teaches one to want. | Lock-in proved ([P7](../proofs/P7_wanting.md)); grabbing loses mainly by ignoring freshness ([P4c](../proofs/P4c_pleasure_relief_crossover.md)). |
| **Not adaptive** | Would one still like it if better options were available? | Elster's "sour grapes" test: learning to like what one is stuck with is adaptation, not expansion. | A related test for tastes acquired through a relationship ("does the taste outlast the relationship?") is valid, but only after grief settles; measured early, real expansion looks like adaptation ([S3](../proofs/S_social.md)). |
| **Reflective endorsement** | Would one endorse it with full information? | Mill's "competent judge" test, without his ranking of higher over lower pleasures. | Not modeled. |
| **Resolution counts** | Does it sharpen discrimination within something already liked? | Depth is expansion too, not only breadth. | Resolution pays only when aversive parts cannot capture attention ([refinement lemma](../proofs/refinement_lemma.md)). |

**Telling liking from wanting from the inside.** Collecting new experiences can feel like growth while being craving. Useful questions: does getting it bring joy, or only relief? Is there a natural stopping point? Does returning renew it? Is it still fresh, or is one going back after the liking has dropped? In the model, ignoring freshness was the largest single cost of grabbing. Riding an urge out is a working test: if it passes and nothing is missed, it was wanting or relief; if a calm wish to do the thing remains, it is liking.

**The tests cut both ways.** A dislike that tracks real harm (cruelty, manipulation) is accurate and protective. A dislike that is only resistance to an unfamiliar signal can loosen.

**Indirect harm counts.** A liking harmless in the moment can still cause suffering upstream (for example, through exploitative supply chains). That counts against it, discounted by distance like any harm allowed rather than caused.

---

## 6. Relationship to hedonism and to prior work

### Within hedonism

Hedonic expansionism is not a rival to hedonism. It is a claim about **strategy and capacity** within it: if a life goes well as pleasure exceeds suffering over its length, then the capacity to enjoy matters as much as current enjoyment, and expanding liking is the most robust way to grow that capacity.

It uses a **hybrid account of pleasure**. On the felt-quality view, pleasure is a feeling (the brain's liking response). On the attitudinal view (Feldman 2004), pleasure is taking pleasure *in* something. Expansion fits the hybrid: liking is the feeling, and expansion multiplies the objects it can attach to. The hybrid also handles the heterogeneity problem (chili, jazz and friendship feel nothing alike), which expansionism depends on.

What it **inherits** from hedonism: the experience machine (answered by judging real technologies by the same content tests rather than by thought experiments that assume away tolerance and runaway wanting), the heterogeneity of pleasures, and the measurement and interpersonal-comparison problems.

What it **adds**: capacity for pleasure as a target, not only the amount now; content tests that judge pleasures by their effects; the line between liking and wanting as the line between good and bad expansion; and expanding *whose* pleasure registers as one's own.

### Intellectual lineage

| Tradition | What expansionism takes | Where it departs |
| --- | --- | --- |
| Ancient hedonism (Cyrenaics, Epicurus) | Pleasure as the good; the katastematic/kinetic distinction | Epicurus prunes desire and peaks at relief; expansion keeps growing liking |
| Modern hedonism (Bentham, Mill, Sidgwick, Feldman) | Mill's cultivated pleasures and competent judges; Feldman's attitudinal pleasure | Mill ranks higher over lower; expansionism does not |
| Philosophy of taste (Hume, Dewey) | Hume's recipe for delicacy: practice, comparison, freedom from prejudice; Dewey's aesthetic in ordinary experience | Hume seeks a standard of correct taste; expansion goes outward, not toward correctness |
| Self-cultivation (Aristotle, Nietzsche, Hurka, Nussbaum and Sen) | Pleasure completing activity; capabilities for senses, imagination and play | Perfectionism makes cultivation a duty; here it is permission |
| Contemplative traditions (Buddhism, Stoicism, Taoism, Indian *rasa*) | Clarity plus equanimity; enjoying without grasping; *mudita* | Most aim at liberation, not more pleasure |
| Psychology of pleasure (Berlyne, Scitovsky, Zajonc, Rozin, Berridge, Bryant) | Inverted-U novelty; skilled consumption; mere exposure; acquired tastes; liking versus wanting; savoring | Descriptive; expansionism adds the normative claim |
| Growth psychology (Maslow, Aron, Fredrickson, Csikszentmihalyi) | Growth versus deficiency motivation; self-expansion; broaden-and-build; flow | Focus on the person, not on taste as such |
| Sociology of taste (Bourdieu, Peterson, Saito) | Taste as social; the cultural omnivore; everyday aesthetics | Bourdieu treats taste as distinction; expansion aims to drop the ranking |
| Critics and economics (Elster, Sen, Nussbaum; Stigler and Becker; Bowles) | Sour-grapes test; consumption capital; endogenous preferences | Supplies the guardrails rather than the thesis |

### Closest prior work on the philosophical thesis

One round of search, moderate confidence:

- **Breadth without hierarchy** is already argued in aesthetics: Irvin (2008) on everyday aesthetic experience; Lopes, Nanay and Riggle, *Aesthetic Life and Why It Matters* (2022); Riggle's "volitional openness" to new aesthetic value, the closest thing to an expansion norm. None claims more breadth is itself better *for* a person, and the leading aesthetic pluralists defend aesthetic life on non-hedonic grounds. The hedonic framing is a real point of difference.
- **Liking over wanting as the normative line** is suggested descriptively by Kringelbach and Berridge (2009) but not, as far as found, proposed as a normative principle.
- **Effects-based content constraints** are partly anticipated by adaptive-preference work (Elster, Sen, Nussbaum) and by Irvin; Kagan (2009), "Well-being as enjoying the good," is the realist rival.
- **Expanding whose pleasure counts** is argued separately for compersion (Brunning 2020) and *mudita* (Walter et al. 2024), but not tied to a theory of taste.
- Related: Callard, *Aspiration* (2018), on rationally coming to value what one does not yet value; Bykvist (2010) on the bootstrapping objection to changing one's own preferences.

### Prior work on the formal model

From [prior_art.md](../prior-art/prior_art.md) and [evolution_cognition.md](../prior-art/evolution_cognition.md). Most single components already exist:

| Model part | Status | Closest work |
| --- | --- | --- |
| Freshness decay and recovery; renewing, depleting and skill sources ([P1](../proofs/P1_no_expansion.md), [P2](../proofs/P2_breadth_bounded.md)) | Restatement | Galak, Kruger and Loewenstein 2013; Nelson, Meyvis and Galak 2009; Stigler and Becker 1977 |
| Acquired taste ([hx_acquired_taste.py](../model/hx_acquired_taste.py)) | Restatement, calibrated | Berlyne's two-factor model via Szpunar, Schellenberg and Pliner 2004; Zajonc 2001; Wardle et al. 2003 |
| Pleasure foraging: leave rule vs committed returns ([hx_foraging.py](../model/hx_foraging.py)) | Patch leaving and renewing patches are standard; applying them to *acquired* tastes, where the patch improves with visits, not found | Charnov 1976; Constantino and Daw 2015; Ohashi and Thomson 2005 (regular revisits to renewing patches); Galak, Kruger and Loewenstein 2011 (spacing reverses the taste for variety) |
| Upkeep budget on learned capital ([hx_digestion_budget.py](../model/hx_digestion_budget.py)) | Borrowed assumption | Tinker, Mangel and Estes 2009 (limited retention of complex foraging skills favours specialization) |
| Leave-rule exclusion and tries needed ([F1](../proofs/F1_leave_rule.md)) | Not found; a direct consequence of the MVT rule plus the acquired-taste curve | Charnov 1976 |
| Learning forager ([hx_learning_forager.py](../model/hx_learning_forager.py)) | Bayesian learning of patch quality is standard; the pessimistic-prior trap resembles the "hot stove" effect in learning from experience; no source checked here | — |
| Choosing by liking plus anticipated growth ([hx_choice_mix.py](../model/hx_choice_mix.py)) | Learning-progress bonuses are standard in curiosity models; applying them to acquired tastes against wanting not found | Schmidhuber 2010 (via [evolution_cognition.md](../prior-art/evolution_cognition.md)) |
| Co-foragers: crowding relief vs partner loss ([hx_coforager.py](../model/hx_coforager.py)) | Standard components (ideal free distribution, Allee effects); their combination for feed use by others not found | Fretwell and Lucas 1969; Stephens and Sutherland 1999; Giraldeau and Caraco 2000; Courchamp, Berec and Gascoigne 2008 |
| Variation within a liked region ([hx_variation.py](../model/hx_variation.py)) | Attribute-level satiation and variety seeking are established | Rolls et al. 1981, 1982; Maier, Vickers and Inman 2007; Inman 2001; McAlister 1982 |
| Memory: consideration sets and a to-try list ([hx_memory.py](../model/hx_memory.py)) | Components established; applying them to acquired tastes not found | Nedungadi 1990; Galak, Redden and Kruger 2009; Redden 2008 |
| Discovery with costly, noisy scent ([hx_discovery.py](../model/hx_discovery.py)) | Information foraging is standard; recommender narrowing has field evidence | Pirolli and Card 1999; Charnov 1976; Holtz et al. 2020 |
| A drifting world and a moving liked region ([hx_drift.py](../model/hx_drift.py)) | No source checked | — |
| Durability decoupled from complexity ([hx_durability.py](../model/hx_durability.py)) | An audit of an assumption, not a new mechanism; the evidence is mixed | Hargreaves 1984; Madison and Schiölde 2017; Szpunar, Schellenberg and Pliner 2004 |
| Engagement vs exposure; structural expertise ([hx_engagement.py](../model/hx_engagement.py)) | Each component reported; their combination for footholds not found | Belke, Leder and Carbon 2015; Gordon and Holyoak 1983 |
| Bridges into acquired tastes and their limits ([hx_bridges.py](../model/hx_bridges.py)) | Each bridge and limit reported separately; their comparison at equal push not found | Yeomans, Spetch and Rogers 1998; DeJesus, Shutts and Kinzler 2018; Hofmann et al. 2010; Walther, Weil and Langer 2011; Hargreaves 1984; Rozin et al. 2013; Jaeger, Chheang and Prescott 2021 |
| Contentment traps: adaptation, leaving costs, a satisficing search gate ([hx_search_inner.py](../model/hx_search_inner.py), part t) | Each mechanism established; competency traps and the hot stove effect are the closest prior results; the combination in a taste-acquisition setting not found (no dedicated search) | Simon 1955; Samuelson and Zeckhauser 1988; Rusbult 1983; Levitt and March 1988; Denrell and March 2001; Lucas 2007 |
| Search along named axes ([hx_axes.py](../model/hx_axes.py)) | Coordinate search, novelty search, quality-diversity maps and Lévy search are standard; applying them to acquiring tastes not found | Wright 2015; Lehman and Stanley 2011; Mouret and Clune 2015; Humphries et al. 2010 |
| Numbing loops and rebound ([P4b](../proofs/P4b_numbing_loop.md)) | Largely a restatement | Solomon 1980; Koob and Le Moal 2001; Baker et al. 2004; Hayes et al. 1996 |
| Wanting as cached value plus sensitization; lock-in ([P7](../proofs/P7_wanting.md)) | Mostly done | Zhang et al. 2009; Redish 2004; Bowen and Marlatt 2009 |
| Interdependent utility; empathy versus compassion ([S1–S2](../proofs/S_social.md)) | Standard form | Bergstrom 1999; Klimecki and Singer 2017 |
| Bottleneck ([P4](../proofs/P4_bottleneck.md)) | Partly done; strict version contradicted | Bogdan and Pizzagalli 2006; Lenow et al. 2017; Tay and Diener 2011 |
| Fractal liking ([refinement lemma](../proofs/refinement_lemma.md)) | No formal precedent; evidence pushes back | Rocklage et al. 2021; Stuppy and van den Bergh 2022 |
| **Pleasure-as-relief crossover** ([P4c](../proofs/P4c_pleasure_relief_crossover.md)) | **Not found; likely new** | Each arm supported separately: Fredrickson and Levenson 1998; Bogdan and Pizzagalli 2006 |
| **Breadth buffers only under convex grief; bundle threshold** ([P5/P6](../proofs/P5_P6_grief_and_bundles.md)) | **Conditional result not found; likely new** | Resolves the split between Thaler 1985 (concave, integrate losses) and Linville and Fischer 1991 (renewable resources, separate losses); may explain weak self-complexity findings (Rafaeli-Mor and Steinberg 2002) |
| **The integrated model** | **No combined model of acquired taste and capacity for pleasure found** | — |

### What is likely novel

1. The thesis itself as a normative claim within hedonism: that capacity to like is a central derived good, bounded per moment and open-ended in routes, with liking-not-wanting as the line between good and bad expansion.
2. The pleasure-as-relief crossover and the three-phase relief policy.
3. The result that breadth buffers loss only under convex grief, with an explicit bundle threshold.
4. The integration: one model linking adaptation, acquired taste, attention and equanimity, suffering and relief, wanting, and the social axis.

---

## 6b. Robustness: what survives when the mechanisms interact

Each result above comes from a separate toy model with its own invented parameters. [hx_combined.py](../model/hx_combined.py) puts the mechanisms into one model with a single shared parameter set (literature-calibrated where the prior-art notes allow) and retests the headline claims. Of eleven claims, six hold, four weaken, and one flips.

| Claim | In the combined model |
| --- | --- |
| Breadth has bounded returns; its job is resilience | Holds |
| Equanimity before concept release | Weakens: under ordinary distress either helps; under chronic distress the two are strongly complementary, but order barely matters |
| Relief-first gradient, three phases with savoring | Weakens: any relief beats none, but the gradient ties all-or-none and the savoring phase adds nothing |
| Habitual numbing is worse than nothing when suffering fades | Holds |
| Letting the urge steer less helps | Holds |
| Salience bias is the main cause of underuse | Flips: sensitization and cached wanting that never sees a skill's gains matter more |
| Spacing decides whether a taste is acquired | Holds |
| A few close people beat broad solo for an average person; solitude for low sociability | Holds, with smaller margins; the edge comes from close ties renewing better, not from spreading loss risk |
| Taking turns beats compromise | Holds (in a simplified two-person version) |
| Skill, sensitizing and relief expansion lasts; material fades | Holds |
| Moderate arousal best; high arousal worst without equanimity | Holds, weakly |

**A default life versus one following the recommendations together** differs by a large margin, and about 70% of that gap comes from one mechanism: avoiding numbing loops (and the engineered feed). Three interactions matter for the theory. First, liking-driven choice still numbs, because numbing's immediate relief is genuinely liked; an explicit rule against habitual numbing is needed, and it is the biggest single lever. Second, planning can backfire: scheduling skill and sensitizing sessions crowded out curiosity-driven choice, which already found those sources. Third, time spent on equanimity practice paid off only under chronic distress, where both calm skills were needed together. The combined model is itself a toy, and its gap depends heavily on including a numbing source; see its caveats in the script docstring.

**Assumption checks** ([hx_assumption_checks.py](../model/hx_assumption_checks.py)). The verdicts survive varying the suffering weight from 1 to 5 (except the small social edge, gone at 5) and letting pain adapt more slowly than pleasure, which raises relief's value as a floor by up to 45%. With the calm skills made costly to build and slow to keep, their order matters again, in opposite directions: equanimity first under chronic distress, concept release first under ordinary distress; and practicing only when distressed never pays. [hx_equanimity_skill.py](../model/hx_equanimity_skill.py) extends this check with a learning curve and decay calibrated to meditation-training studies, four starting levels of distress and horizons of 720 periods: practice pays back only under elevated or chronic distress, and the decay rate decides most of the horizon. The null result for the savoring phase is a test artifact: in the model, savoring relieves distress in every phase, so a separate savoring phase only pauses expansion.

**Fixed sizes** ([hx_sizes.py](../model/hx_sizes.py), [results](../results/hx_sizes.txt)). Varying the number of attention slots (2 to 5, falling through the day, random, narrowed by arousal) left finding 2 and "high arousal is worst, moderate best" intact; "calm matters more when keyed-up" held only with three or fewer slots. Splitting suffering into physical and worry left the direction of finding 3 intact but moved how much relief comes first, and made finding 4's "worse than nothing" depend on the suffering fading or being relieved by ordinary activity. See the README section "Are the fixed sizes load-bearing?".

**Do the isolated models agree with the combined one?** ([hx_consistency.py](../model/hx_consistency.py), [results](../results/hx_consistency.txt).) Each of eight findings was rechecked in the combined model, by direction only, with the other mechanisms off and with them on. Five agree both ways (1, 4, 6, 7, 9). Finding 5 agrees for renewing sources; for growing ones only if liking anticipates growth, so the combined model now has an opt-in anticipation hook (`ant`: liking adds the growth one more use would bring, for skill, sensitizing and acquired sources, and an acquired taste may be chosen before its scheduled trials end). With it on, finding 5 agrees in every setting ([results](../results/hx_consistency_ant.txt)). Finding 13 agrees on acquisition, but in the standard combined world the new taste displaced a source that builds with use and long-run pleasure fell slightly (−0.08); with anticipation on, the chooser weighs both growths, that loss disappears, and the stand-in for the leave rule acquires the taste by itself, so committed returns add nothing. Finding 14 cannot be checked: the combined model has no budget. The hook is off by default, so the table above is unchanged.

**Findings 13–24 in the combined model** ([hx_consistency_modules.py](../model/hx_consistency_modules.py), [results](../results/hx_consistency_modules.txt); the table reflects the full-length rerun: 3,000 slots, 100 seeds, search sessions run in full, [results](../results/hx_consistency_modules_T1000.txt); the 100-seed, 900-slot rerun of the Dec 2026 audit is [here](../results/hx_consistency_modules_seeds100.txt)). The forager mechanisms are now switchable modules in [hx_combined.py](../model/hx_combined.py), off by default (its own results above are bit-for-bit unchanged): candidate tastes with their own complexity, a leave-rule stand-in and committed returns (13), forgetting and a budget (14, 19), co-foragers (15), variation within a region (16), memory with a liking log and to-try list (17), discovery costs, search channels and schedules (18), drift (19), engagement and the social bridge (20), returns per find (21), the search dial (22) and inner work with its pleasure side (23, 24). Each finding was checked by direction with only its modules on and with all of them on.

| Finding | Every module on |
| --- | --- |
| 13 Count what a return builds | Holds on acquisition; the late-pleasure edge, reproduced alone at full length (+0.04 ± 0.02), flips with every module on (−0.46 ± 0.07) |
| 14 Depth and breadth compete under a budget | Weakens (too small to detect, also at full length); reverses if complex tastes wear out faster |
| 15 Others' feeds: crowding relief and collapse | Holds |
| 16 Return to a region | Weakens at 900 slots; over 3,000 slots not reproduced even alone; flips under a budget |
| 17 Remember what you're learning to like | Holds at 100 seeds (the to-try list's edge was only lost to seed noise at 10) |
| 18 Discovery costs; how you search | Holds at full length, including bored search and the narrowing recommender's loss (which flipped with every module on at 900 slots under full sessions) |
| 19 Expansion is upkeep | Levelling off holds; drift shrinks the returns' edge at full length (too slow to matter in 900 slots) |
| 20 Bridges and engagement | Holds: engagement, the social push (it shrinks with every module on) and distress slowing learning (its earlier tie came from sessions stopping at the first find) |
| 21 Returns matter more than the axis | Holds at 100 seeds |
| 22 Search dial | Holds on lasting tastes at 900 slots once the dial senses every use, not reproduced at full length; against the full-session fixed schedule its pleasure edge is an effort difference |
| 23 General inner work | Lasting tastes and the aim result hold; the pleasure cost holds at 900 slots and turns into a small gain at full length with every module on |
| 24 Practice's pleasure side | Holds at full length: reset still doesn't widen taste, lowers practice's cost, and its own gain holds (+0.10; it looked weak at 900 slots) |

Three interactions matter for the theory. First, a social push and committed returns substitute: each gets you past the first tries, so with both on each adds less, while general practice, which slows forgetting, makes returns pay more (leave-one-out). The routes into a taste are alternatives; what keeps a taste multiplies them. Second, refreshers overlap: reset pays back part of practice's time cost, and in a full life where each sensory pleasure is spaced out, varying within a region has little left to do. Third, a budget turns more tastes into a cost: with finding 14's skills budget added, committed returns lowered late pleasure and variation cost pleasure. The verdicts also depend on how fast the world changes: at three times hx_drift's turnover, drift dominated and committed returns no longer reliably beat the leave rule ([results](../results/hx_consistency_modules_drift3.txt)). With 10 seeds and few lasting tastes in the full world, "weakens" often means "not detectable here". A rerun with complex tastes wearing out faster ([results](../results/hx_consistency_modules_wears.txt)) gives one flip with everything on (14) and otherwise similar verdicts. Not ported: proof F1's numerical check, the learning forager's Bayesian beliefs, axis geometry, the drug and pairing bridges, prejudice, structural expertise, grain and category scent, domain practice and long-jump search ([assumptions.md](assumptions.md#forager-modules-in-the-combined-model)). Further modules would plug in through the extension points listed in hx_combined.py. Judging against a moving bar (finding 25, [hx_bar.py](../model/hx_bar.py)), contentment traps (finding 27, part t of [hx_search_inner.py](../model/hx_search_inner.py)), wanting's properties (finding 28a), body state and fixed sizes (finding 29) and temperaments (finding 31) live only in their own scripts; savoring (`savor`, finding 28b) and costly calm (`esk`, finding 30) are opt-in hooks in the combined model, not rechecked against findings 13–24.

**Medium hooks.** [hx_medium.py](../model/hx_medium.py) (finding 26) adds opt-in hooks to the combined model rather than a separate model: named, profiled sources (`acts`), a non-optional work load (`work`), forced and probed periods (`force`, `probe_at`) and the two medium mechanisms (`medA`, `medB`, parameters in `PMED`). They are off by default, so the table above is unchanged; neither the eleven claims nor findings 13–24 have been rerun with them on.

## 7. Objections and replies

### Standard objections

| Objection | Reply | What the model says |
| --- | --- | --- |
| Traditions say to contract desire (Epicurus, the Stoics, ascetics). | They target wanting and grasping, not liking. Their shared move, "enjoy without needing," is kept. | Wanting-driven choice loses value even when calibrated ([P7](../proofs/P7_wanting.md)). |
| Learning to like cruelty is expansion too. | The content constraints rule it out: non-rivalrous, trains good desire. | Envy and rivalrous liking lower group welfare ([hx_social.py](../model/hx_social.py)). |
| People learn to like deprivation (adaptive preferences). | Sour-grapes test plus basic needs first: expansion builds on secure conditions and never replaces changing bad ones. | When stressors outpace relief, the optimum is to change conditions ([P4 Prop. 4.3](../proofs/P4_bottleneck.md)). |
| Depth, not breadth, is real connoisseurship. | Resolution counts as expansion. | Depth raises the ceiling; breadth does not ([P2](../proofs/P2_breadth_bounded.md)). |
| Liking is a fixed evaluator. | The hotspots are fixed; the routes to them (appraisal, attention, association) are not. Expansion builds new routes to the same liking systems. | — |
| Equanimity would flatten taste (horror stops working). | Expert meditators rate pain as just as intense but less unpleasant (Lutz et al.): the signal stays and the added resistance goes. | Equanimity that releases capture lets resolution keep paying ([refinement lemma](../proofs/refinement_lemma.md)). |
| Some things cannot be learned (disgust, sensors). | Granted. Gates open rather than flip; handled by weighing cost against payoff. | Strong aversion was only marginally worth acquiring even over long horizons ([hx_acquired_taste.py](../model/hx_acquired_taste.py)). |
| Expansion becomes consumption. | Liking not wanting; sample rather than buy; renewal and skill slope. | Purchases adapt away ([hx_adaptation_ladder.py](../model/hx_adaptation_ladder.py)). |

### Objections where the model shows the objection partly lands

**Expertise numbs.** Rocklage et al. (2021) found, across more than 700,000 consumers, that expertise *lowers* emotional intensity, and Stuppy and van den Bergh (2022) found that sampling across quality polarizes enjoyment. The naive "finer resolution means more pleasure" is false. The theory's reply splits resolution in two: perceptual resolution while attending, and evaluative categorization. Only the first is expansion, and it needs the categorizing classifier turned off, which is what restored emotion in Rocklage's experiment. The model reproduces "expertise numbs" only by assuming categorizing dulls both pleasant and aversive parts, and the evidence that labels dampen *positive* feeling is thin and partly contrary (Lieberman et al. 2007 is about negative affect; one unreviewed poster found amplification). Explanation, not labeling, may be the better mechanism (Wilson and Gilbert 2008). The model also **failed** to reproduce Stuppy and van den Bergh's polarization under any principled judging rule, and its judging mechanism breaks the refinement lemma ([refinement lemma, notes on v2](../proofs/refinement_lemma.md)). This part of the model is probably wrong in detail. A moving-bar version over time ([hx_bar.py](../model/hx_bar.py), finding 25) gives the direction expertise-numbs predicts (depth shrinks what is still liked) but mostly through flaws capturing attention, and the bar's share vanishes when judgment is by function.

**A strict bottleneck.** The original claim was lexical: relieve suffering first, then expand. Tay and Diener (2011) found that higher needs raise positive feeling regardless of whether lower needs are met, and behavioral activation is as effective as antidepressants for depression (Dimidjian et al. 2006). The theory conceded: with diminishing returns the bottleneck is a gradient, and expansion can lead when it also relieves ([P4](../proofs/P4_bottleneck.md)). Different kinds of suffering numb and block differently (Bogdan and Pizzagalli found threat, but not negative feedback, blunted reward learning); the model still has one scalar suffering.

**Breadth and loss.** "Breadth makes you resilient" is a common intuition, but the empirical anchor is weak: a meta-analysis found a small average *negative* correlation between self-complexity and well-being (Rafaeli-Mor and Steinberg 2002), and prospect theory implies that pain is concave in loss size, so losses should be bundled (Thaler 1985). The model shows the intuition holds only under convex grief and that under concave grief breadth raises expected grief ([P5/P6](../proofs/P5_P6_grief_and_bundles.md)). Which shape holds is empirical and may differ by domain.

### The strongest objection: reference-dependent adaptation

**Objection.** Evolved pleasure is relative. Utility is scaled to the range of options an organism meets, like a voltmeter (Robson 2001), and the optimal reference point tracks expected outcomes, so happiness is mean-reverting (Rayo and Becker 2007). If so, expansion gets recalibrated away: one's reference point rises to meet whatever is added, and mean experience reverts.

**Reply.** The thesis already concedes a ceiling per moment; it never claims average experience can rise without limit. Under bounded, reference-dependent utility, expansion can still pay through (a) more time above a moving reference, (b) learning-progress pleasure that renews while learnable structure remains (Schmidhuber 2010; Gottlieb et al. 2013), (c) resilience when a source is lost, and (d) set points that can move (Diener, Lucas and Scollon 2006). Because pain adapts less than pleasure (Perez-Truglia 2012), reducing suffering is the more durable gain, which supports weighting effort toward relief when suffering binds.

**Where the model shows it partly lands.** Adding a moving reference point to the model ([hx_yield_reference.py](../model/hx_yield_reference.py); [results](../results/hx_yield_reference.txt), E2):

| Adaptation $\phi$ | No expansion | Acquire new tastes | Learning-progress source |
| --- | --- | --- | --- |
| 0 (none) | 1.10 | 1.37 | 1.58 |
| 0.5 | 0.60 | 0.73 | 0.87 |
| 0.8 | 0.27 | 0.31 | 0.42 |
| 1 (full treadmill) | 0.05 | −0.01 | 0.07 |

Expansion's value shrinks as adaptation becomes complete, and **vanishes under the full treadmill**, where acquiring tastes even costs slightly (the early unpleasant exposures). So the theory **needs adaptation to be partial**. How complete adaptation is, by kind of good, becomes the central empirical question for the whole theory. The literature suggests it is partial for exactly the goods the thesis now targets: intentional activities adapt little over 12 weeks while circumstances adapt fully (Sheldon and Lyubomirsky 2006), and adaptation runs through attention moving away (Kahneman and Thaler 2006). With per-kind adaptation calibrated from that literature, skill-building and sensitizing sources kept paying and purchases faded ([hx_adaptation_ladder.py](../model/hx_adaptation_ladder.py), E7). But the sensitivity run shows the dependence plainly: if skill and social sources adapt as fully as purchases ($\phi \to 1$), their late gain turns negative (E6). Under strong adaptation, **continuing change** (learning progress) keeps experience above the reference better than a larger stock of liked things, which reframes expansion as a process more than an accumulation. Relief stays a floor, but that result is built in by assuming relief is not adapted away.

### The strongest philosophical objection: evolutionary debunking

**Objection.** Beliefs that pleasure is good and pain bad are among the easiest evaluative beliefs to explain away in evolutionary terms (Street 2006; Kahane 2011, 2014). Pleasure was shaped as a fitness signal, not a goal; deliberately expanding liking is "hacking the gauge."

**Reply.** Several replies exist, none decisive. (1) The genetic-fallacy reply: why a capacity exists does not settle what it is worth now. (2) Introspective access: pleasure's goodness is read off the experience by a reliable process, not inferred, so it is not exposed to debunking (Sinhababu 2023). (3) Selection had no need to install a *belief* that pleasure is good, since the feeling already motivates (de Lazari-Radek and Singer 2014); Jaquet (2018) finds this reply weak, because the belief could be a by-product. (4) Retreat to a subjective or attitudinal account, which is immune to debunking but gives up objectivity (Jaquet 2018); the theory's hybrid account of pleasure leaves this route open.

The signal view also cuts the other way: decoupling liking from fitness is exactly what a hedonist who values experience over fitness should want, *provided* expansion does not disable suffering's warning function (Nesse and Berridge 1997). That adds a guardrail: an intervention that numbs warning signals carries an expected-harm cost.

**Where it lands.** The model is a normative model with descriptive dynamics. Its welfare function needs no evolutionary justification, but its suffering weight $\lambda$ cannot be justified by loss aversion either; it has to be defended as an ethical choice. The debunking objection is not modeled and remains open.

### Second-order risks

- **Quietism:** "learn to like it" replacing "change it." Guarded by basic needs first and by [P4 Proposition 4.3](../proofs/P4_bottleneck.md).
- **Coercion:** "you just haven't tried it" as pressure, including in intimate contexts. Guarded by permission, not obligation, and "I don't like this" as final in the moment.
- **Commodification:** markets selling experience-collecting as expansion.
- **Status:** breadth becoming cultural capital (Peterson's omnivore).
- **Relationship pressure:** "expand for me." A close other's invitation can be one of the best routes to new liking; a demand fails the permission rule.

---

## 8. Open problems and falsifiers

### Falsifiers

The theory should be held like a claims register. Any of these would count against it:

| Falsifier | Bears on | How it could be tested |
| --- | --- | --- |
| Cultivated likings turn out less durable or less liked than native ones. | Thesis; acquired taste | Long-run follow-up of exposure studies (persistence after Birch 1980-style interventions was not reported) |
| Expansion reliably drags wanting up with it (more craving, not more liking). | 4.1; liking-not-wanting constraint | Separate wanting and liking measures (as in Ihssen and Wadsley 2021) before and after taste acquisition |
| Broader taste predicts *lower* well-being once wealth and openness are controlled. | Thesis; 4.5 | Panel data with taste-breadth measures |
| Expanded tastes accelerate adaptation instead of renewing, or adaptation to activities is as complete as to circumstances. | 4.6; strongest objection | Experience sampling: if expansion only shifts the reference point, affect rises transiently and then reverts ([hx_yield_reference.py](../model/hx_yield_reference.py), E2) |
| Grief from loss is concave in the share of pleasure lost. | Resilience defense | Then breadth raises expected grief ([P5d](../proofs/P5_P6_grief_and_bundles.md)) |
| Pleasure relieves suffering *best* at high distress. | 4.3 | Contradicts the crossover ([P4c](../proofs/P4c_pleasure_relief_crossover.md)) |
| Shared relief from close ties is small. | 4.2 | Most of the modeled social advantage disappears ([results](../results/hx_social_vs_solo.txt), T5) |
| Liking strength is bounded through both depth and discovery. | Open-endedness | Then reach is bounded too ([P2](../proofs/P2_breadth_bounded.md)) |

### Testable predictions the model makes

- Expansion practices work better once distress is low; relief raises positive feeling most in the *most* distressed only if numbing is concave or threshold-like ([P4 Proposition 2](../proofs/P4_bottleneck.md)).
- Urge surfing reduces acting on urges before it reduces urges; urges fall later only through disuse ([P7](../proofs/P7_wanting.md)).
- Spaced exposure acquires tastes that massed exposure does not, and the best spacing widens as initial aversion rises ([hx_acquired_taste.py](../model/hx_acquired_taste.py)).
- People who commit to a fixed number of spaced tries before judging acquire more complex tastes than people who drop a source once it falls below their usual level; the gap widens in richer environments and with an always-available feed, and narrows under distress ([hx_foraging.py](../model/hx_foraging.py)).
- If skill upkeep is limited, people who take up a new deep pursuit should let an old one lapse more often than people who take up a light one ([hx_digestion_budget.py](../model/hx_digestion_budget.py)).
- People who expect new things to be shallow give up after fewer tries and acquire fewer complex tastes, independently of how noisy their experience is ([hx_learning_forager.py](../model/hx_learning_forager.py)).
- Keeping a to-try list raises the number of new tastes acquired more than keeping a list of what one already likes ([hx_memory.py](../model/hx_memory.py)).
- Heavy users of recommenders ranked by current taste acquire fewer tastes that start out disliked, without enjoying more ([hx_discovery.py](../model/hx_discovery.py)).
- As more people in a community spend time on feeds, solo and rival pleasures improve gradually while group activities hold and then collapse ([hx_coforager.py](../model/hx_coforager.py)).
- Varying within a liked style beats repeating a favourite item for frequently used pleasures, less so when uses are spaced ([hx_variation.py](../model/hx_variation.py); Galak, Kruger and Loewenstein 2011 point the same way).
- Attentive returns to one liked work in a difficult style raise liking for other works that share its structure more than background replay does, and more for structurally typical than for surface-typical anchors ([hx_engagement.py](../model/hx_engagement.py)).
- A prejudice against a whole style blocks more new tastes than an equally strong dislike of one item in it; liking acquired with a caffeine bridge mostly survives quitting caffeine ([hx_bridges.py](../model/hx_bridges.py)).
- People who look for new things only when life feels below "good enough" end up near that bar, whatever else is available, and report no dissatisfaction; people with a fixed habit of exploring end up better off at equal contentment ([hx_search_inner.py](../model/hx_search_inner.py), part t).
- Explorers who give every find a few spaced returns acquire far more tastes than those who return only to what they liked at first ([hx_axes.py](../model/hx_axes.py)).
- Whether complex acquired tastes outlast simple ones over months of spaced use decides several of the model's practical claims; no study has measured it ([hx_durability.py](../model/hx_durability.py)).
- Whether a taste learned through a relationship outlasts it can be read reliably only after grief settles ([S3](../proofs/S_social.md)). No study of this was found.
- After a screen workday, if satiation spreads by shared features, screen leisure is dulled and a demanding off-screen hobby is not, and a day away from screens (even an active one) restores screen pleasure; if a shared attention resource is drained, every demanding activity is dulled, on a screen or not, and a soft evening (even on a screen) restores it ([hx_medium.py](../model/hx_medium.py)).
- Calm pleasant episodes keep their lift longer than excited ones; enjoyment per item falls as switching rate rises ([stimulation_challenge.md](../prior-art/stimulation_challenge.md)).

### Open problems in the model

- **Optimality.** The three-phase relief policy as an optimal policy needs the full dynamic program ([P4c](../proofs/P4c_pleasure_relief_crossover.md)). The bottleneck theorems are proved only for the one-period (myopic) rule ([P4](../proofs/P4_bottleneck.md)). A general proof that letting wanting steer less always helps is open, and may be false, since a noisy urge could help by spacing uses ([P7](../proofs/P7_wanting.md)).
- **Magnitudes.** Every magnitude depends on invented parameters. Shared relief, the moving reference point's completeness, the grief shape and the suffering weight are the parameters that most change conclusions ([assumptions.md](assumptions.md)).
- **Typed suffering.** Different kinds of suffering numb and block differently. [hx_sizes.py](../model/hx_sizes.py) splits suffering into physical and worry for findings 3, 4 and 6 only: directions held, but worry called for less up-front relief, and habitual numbing beat doing nothing when suffering neither faded nor was relieved by ordinary activity. The combined model and the social scripts still use one scalar, and the relative sizes of the kinds' properties have no direct evidence.
- **Body state.** Sleep, hunger and time of day are modelled only in [hx_body_state.py](../model/hx_body_state.py), for the timing of tries at new tastes (draft finding 29). Whether sleep loss dulls or amplifies pleasure (self-report versus reward reactivity) changes how much timing matters; the other scripts treat every slot as rested and fed.
- **Model changes suggested by prior art and not yet made:** valence-specific adaptation (pain adapting more slowly than pleasure); an intensity-dependent suffering weight swept from 1 to 5; learning-progress pleasure so that "complex sources renew longer" is derived rather than assumed; a source-specific wanting–liking gap, with lock-in less likely as alternatives improve; attention capture that rises with distress; and "explanation release" in place of symmetric label dampening ([evolution_cognition.md](../prior-art/evolution_cognition.md)).
- **Freedom as a rule.** Whether floor, menu and exit rules win in a multi-agent setting where agents cannot see each other's likings is untested.
- **Equanimity's cost.** Partly addressed: [hx_equanimity_skill.py](../model/hx_equanimity_skill.py) makes calm a costly, fading skill in the combined model and retests findings 2, 6, 9 and 23 as policies. Open: the isolated models (v1, v2, arousal) still use a free $e$; arousal itself is still free, which flatters "calm down rather than build tolerance"; the decay rate, which decides most payback horizons, rests on group follow-up averages; and no study measures an individual's equanimity curve.
- **What a digestion budget counts.** Whether there is a limit on how many learned tastes one can keep, and whether it counts skills or units of skill, decides whether depth is cheaper than breadth ([hx_digestion_budget.py](../model/hx_digestion_budget.py)). With loss risk added, mixes of deep and shallow still never came out best: pure depth won at modest loss rates, pure breadth at heavy ones.
- **Fixed point or ongoing expansion.** Whether learned tastes fade when unused decides whether the liked region settles at a steady size or keeps growing ([hx_drift.py](../model/hx_drift.py)); the plateau is built into the constant-rate forgetting form.
- **The rational learner.** Whether a Bayes-optimal (Gittins-index) forager escapes the pessimistic-prior trap is bracketed between D and D+, not settled ([hx_learning_forager.py](../model/hx_learning_forager.py)).
- **Which medium mechanism, if either.** Shared-feature satiation and a shared attention resource predict opposite effects of a soft screen evening after screen work, and only the second makes demanding off-screen hobbies suffer after work ([hx_medium.py](../model/hx_medium.py)). Neither is established for media; a within-person diary of what a workday dulls, and what restores it, could separate them.
- **Integrating the forager mechanisms.** The mechanisms behind findings 13–24 are switchable modules in the combined model, as are the anticipation hook (`ant`) and the savoring hook (`savor`, finding 28); peak-end memory is a value mode of the memory forager only. Axis search, the drug and pairing bridges, prejudice, structural expertise, grain and category scent, domain practice and long-jump search are not integrated.
- **The foraging feed is still simple.** It now adapts (freshness and novelty, like any source) and is chosen half the time by cached-value-plus-sensitization wanting, but it has no reference-point adaptation and no felt craving (tension), and the urge never overrides the committed returns ([hx_foraging.py](../model/hx_foraging.py)).

### Open value questions

- **Weighing people.** A floor for everyone, designing rivalry away, and weighting suffering heavily are settled. The rule for conflicts that remain is not (fair bargaining in small groups? extra weight for the worse-off at scale?).
- **How steep the discount on allowing suffering is.**
- **Children:** how to widen a child's menu and invite expansion when they cannot yet fully choose.
- **Invitation versus manipulation:** a process rule (chosen, sampled or reversible, curiosity-driven, running on liking, routed through the real world) covers most cases; whether transparency is also required is open.
- **Self-reference:** liking is both what is expanded and what it is judged by, so transformative experiences and engineered liking need a meta-rule.

### Open empirical questions

- How complete adaptation is, by kind of good: the key question for the whole theory.
- Measurement: how to track liking, not consumption, over time, and how to compare liking across people.
- Whether the per-moment ceiling can itself be raised by training, and whether attention bandwidth is trainable.
- Whether domains really differ in "fractal dimension," and how it could be measured (for example, from how expert vocabularies grow).
- Pace: how fast expansion should go, and how it varies by person. The temperament runs ([hx_temperament.py](../model/hx_temperament.py)) suggest the dose (how many tries, how far apart, how much search) varies more than the direction; how many exposures a neophobic adult needs, and whether sensation seekers really wear pleasures out faster, are unmeasured.
- Whether complex acquired tastes wear out more slowly than simple ones. The model's depth-over-breadth results and most of the pleasure gain from committed returns depend on it ([hx_durability.py](../model/hx_durability.py)).
- What fiction and consensual intense experiences train in the people who enjoy them.
- Whether individual expansion thins traditions that depend on depth (cultural homogenization).
- Which features make engineered pleasures (companions, neurotechnology, recommendation feeds) pass or fail the content constraints.
