# Hedonic expansionism

**A theory and a set of toy formal models of how to get more out of a life by expanding what you can like.**

Most accounts of well-being, in economics and in philosophy, take a person's tastes as given and ask how to satisfy them. Hedonic expansionism asks a different question: if pleasure is what matters, how should we treat the *capacity* to enjoy, which can grow, shrink, adapt and be trained? The thesis, in one sentence:

> How good a moment can feel probably has a ceiling, but the number of routes to it does not. Liking is fractal: anything liked splits into likable parts and combines into likable wholes, and other people's pleasures can become routes too. Expansion grows those routes, outward, inward and across people, so more of a life is lived near the ceiling. It pays only when calm grows with it, once whatever is currently binding has been released, and when it targets activities, skills and capacities rather than acquisitions or statuses.

## The core idea: depth, breadth and expansion

- **Depth is where lasting growth comes from.**
  - Noticing and appreciating more in something you already like doesn't compete for your limited time the way new activities do (it may still compete for the capacity to keep skills; see below).
  - Skill-like, complex pleasures take longer to acquire but resist adaptation; in the models they were the expansion that kept paying most.
  - Depth needs calm: noticing more also reveals more to dislike, and grading everything dulls feeling.
- **Breadth is a safety net.**
  - More favorites don't keep raising how good life feels; they give each one time to recover and protect you when you lose one.
  - The robust result is that *narrow* lives do worst, whether built on one activity or one person.
- **They're the same move at different scales.** Noticing finer detail splits one thing into many likable parts, so depth is breadth inside an activity.
  - **But if keeping a learned taste costs upkeep, they compete.** In a model where skills draw on a limited capacity and fade when unused, depth and breadth spend the same budget: the deeper your pursuits, the fewer you can keep (finding 14). "Same move" then survives only as "same currency"; it no longer means depth escapes the competition breadth faces. Losing favourites now and then adds to the competition, because a lost deep taste takes its skill with it. Whether people have such a budget is untested.
- **Expansion is a process, not a stockpile.** People adapt to what they have; what keeps paying is continuing to learn and grow. So expand activities, skills and capacities, not purchases or statuses, and other people's tastes are one of the best routes in.
- **In practice:** a few deep, skill-like pursuits for growth, plus enough unrelated breadth for safety and rotation; if skills cost upkeep, keep that breadth light, and give a complex new taste a fixed number of spaced tries before judging it (findings 13–14). In the budget model, mixing shallow breadth into deep pursuits did not pay unless losses were heavy, and then pure breadth did better still, so the case for "plus breadth" rests on the resilience result (finding 1), not on this model.

This repository contains:

- **[docs/theory.md](docs/theory.md)**: the theory: motivation, thesis, value commitments, sub-claims, content constraints, relation to prior work, objections and open problems, with each claim linked to the model that tests it.
- **[docs/assumptions.md](docs/assumptions.md)**: every assumption, including implicit ones, marked as normative, evidence-backed, argued, or invented, with what changes if it's wrong.
- **[model/](model/)**: 33 small simulation scripts and a statistics helper (Python; numpy, plus scipy for the acquired-taste fit).
- **[proofs/](proofs/)**: proofs of the results that can be proved, with their limits.
- **[results/](results/)**: saved output of every script.
- **[prior-art/](prior-art/)**: literature checks (habituation and adaptation, wanting and liking, evolutionary grounding, adaptation by kind of good, stimulation and arousal, meaning), with each citation tagged by how well it was verified.

> **Read results as directions, not sizes.** Most parameters are invented; a few are calibrated from the literature (adaptation rates by kind of good, the acquired-taste curve). A result that is proved and simulated is solid *as a consequence of its assumptions*; whether the assumptions hold is a separate question, addressed (incompletely) by the prior-art notes and listed openly in [docs/assumptions.md](docs/assumptions.md). No empirical data has been collected for this model.

## What the models suggest

**Error bars.** Seed noise is small: standard errors run about 1% of the effects. The real uncertainty is the invented parameters. Redrawing them within 3× moves effect sizes a lot (cutting craving's pleasure gain: middle half 60–110% across worlds, 69% at defaults), while directions mostly hold (92–100% of worlds for the main effects). So trust the signs more than the sizes; see [results/hx_effects.txt](results/hx_effects.txt) and the helper [model/hx_stats.py](model/hx_stats.py).

What kind of claim each one is (true for all values, true when one term outweighs another, or true only in some settings) is in [docs/claim_types.md](docs/claim_types.md). How sure each one is: **proved** means it follows mathematically from the model's assumptions; **simulated** means it showed up in simulations with made-up numbers; **research-backed** means published studies point the same way. None of this has been tested on real people as a whole, so treat the "try" lines as experiments, not advice. Details are in [docs/theory.md](docs/theory.md).

1. **Variety is a safety net, not an endless boost.**
   - Time is limited, so each extra favorite adds less and less to how good life feels; variety buys resilience when you lose one, and time for each favorite to feel fresh again.
   - **Try:** keep a few unrelated sources of enjoyment, so losing one doesn't take the others with it.
   - **Exception:** only holds if bigger losses hurt more than proportionally; if not, putting more into one deep thing can be better.
   - *Proved.*
2. **Noticing more only pays if dislikes don't grab your attention.**
   - Finer attention reveals more to enjoy and more to dislike; experts who grade everything feel *less*. What protects you is calm that keeps unpleasant details from capturing attention, not just softening them; when the unpleasant parts are mild, noticing more pays even without calm.
   - **Try:** when you're getting into something, notice details without scoring them; pair it with a regular calm practice.
   - **Exception:** practicing only when things are bad didn't pay in the model; the gains need steady practice.
   - *Proved for a single moment; simulated over time; research-backed.*
3. **When you're struggling, focus on relief, but keep one small thing going.**
   - The first hours of rest help most, so a small slice of growth is worth more than one more hour of rest.
   - **Try:** in a rough week, rest and get support, but keep ten minutes for one thing you enjoy or are learning.
   - **Exception:** if relief isn't possible (e.g. chronic pain), lean into enjoyment anyway; the exact split matters less than doing some of each.
   - *Proved under its assumptions.*
4. **Numbing is fine as a bridge, dangerous as a habit.**
   - Occasional escape can help; habitual escape can lock into a loop, which can leave you worse off than doing nothing when the distress would have faded on its own. As a bridge it only helps if it relieves faster than clean relief (rest, support) would.
   - **Try:** before reaching for an escape, ask "joy, or only relief?" and set a stopping point; keep feeds out of default slots.
   - **Exception:** a short escape during acute distress came out ahead in the model; the danger is the automatic, repeated version.
   - *Proved and simulated.*
5. **Urges are a lagging guess about what you'll enjoy.**
   - Urges remember what was good last time; they miss what's gone stale and what's recovered.
   - Steering by urges less mostly *raises* pleasure, by freeing time for things that keep giving: about 70% more in a world with an engineered feed (middle half 60–110% across redrawn parameters), about 45% in the model's default life (20–60%) (where it isn't enough on its own to make life net positive). Mostly the dips go: periods below zero fell from 7% to 1%.
   - Adding calm helps most under stress. Evening out how much you like things cost almost nothing in the model, unless it also made you careless about what you pick, which gave back up to two-thirds of the gain.
   - **Try:** let an urge pass for a few minutes, then choose by what you actually enjoyed recently; a simple log of what you liked helps.
   - **Exception:** a restless urge sometimes helps you try new things; and a log that assumes everything wears out will underuse pleasures that grow with regular use. Not acting on urges you still feel keeps most of the gain but not all, since an unmet urge can itself sting.
   - *Partly proved; simulated.*
6. **New tastes need spacing and a calm mind.**
   - Too often, too fast, or while stressed, and the taste dies before it forms; complex things take longer to like but last much longer.
   - **Try:** retry something you don't like yet every few days, when you're relaxed, in small amounts.
   - **Exception:** some dislikes are about real harm or deep aversion (nausea, disgust) and don't flip; pushing them isn't worth it.
   - *Simulated, calibrated to a published music study.*
7. **Invest in activities and skills, not purchases or status.**
   - People adapt almost fully to new things and circumstances, much less to varied, engaging activities.
   - **Try:** when choosing between buying something and starting something, lean toward starting; keep regular pleasures like touch and exercise regular.
   - **Exception:** status and some circumstances (long commutes, noise) don't adapt away, for better or worse; purchases that enable an activity count as the activity.
   - *Simulated, calibrated from the adaptation research.*
8. **A few close, chosen people beat a broad solo life, when company multiplies enjoyment.**
   - The benefit is mostly shared relief; between two people, taking turns with each other's favorites beats compromising on something neither loves.
   - **Try:** invest in two to four close ties rather than many shallow ones; alternate who picks what you do together.
   - **Exception:** for people who recharge alone or find company draining, solitude is the better life; obligatory company is worth much less than chosen company.
   - *Simulated; partly research-backed. Holds in only about half of nearby settings: when company makes things roughly 1.5–2× more enjoyable than alone, or shared relief far exceeds relief alone.*
9. **Calm beats keyed-up.**
   - Arousal amplifies whatever already has your attention, good or bad; calm pleasures last longer than exciting ones.
   - **Try:** aim for moderate arousal most of the day; calm down before stressful or emotionally risky moments; end things on the best part.
   - **Exception:** people differ in their ideal level, but even high-ideal people did best at moderate arousal in the model.
   - *Research-backed; simulated.*
10. **Meaning makes hard things hurt less.**
    - It adds little pleasure directly; it lowers how much we resist and suffer from difficulty.
    - **Try:** when taking on something hard, be clear about why it matters to you.
    - **Exception:** *searching* for meaning, as opposed to having it, was linked to slightly more depression; meaningful lives also take on more stress.
    - *Research-backed; simulated. In the model, that's meaning's main channel only when stress is frequent; otherwise its direct pleasure and focus matter more.*
11. **Build capacity when young, enjoy it when old, and favor quick payoffs.**
    - This held under every way of adding up a life we tried; counting boredom as suffering explains why a long dull life isn't better than a shorter vivid one.
    - **Try:** prefer investments in enjoyment that pay off within months, not only decades.
    - **Exception:** if life is cut short early, slow investments lose a lot; that's the reason to favor quick ones.
    - *Simulated.*
12. **Meet fear of death with practice, started early, not with avoidance alone.**
    - Fear of death works like any other stressor: what hurts is resisting it. Building calm early, and keeping it up, paid best.
    - **Try:** keep a general calm practice; adding some deliberate reflection on finitude helped in default settings, but less reliably.
    - **Exception:** setting dread aside the rest of the time helps only if it actually works for you; plain suppression tends to come back and keeps you from getting used to it. Reflection on death pays mainly if it makes you savor more, and that evidence is thin.
    - *Research-backed; simulated.*
13. **Return past the point where you'd normally leave.**
    - Treat pleasures as patches that wear down with use and regrow with rest. The textbook foraging rule (leave anything once it falls below your usual average, the marginal value theorem) almost never acquires a complex taste, because a taste you don't like yet is below average at first, by definition. Committing to a set number of spaced returns before judging acquired about 2.8 of 4 candidate tastes against almost none, and raised long-run pleasure (+0.66 per slot).
    - A higher average shuts the leave rule down further. In a richer life it stopped acquiring altogether. An engineered feed (always there, nothing to learn, wears off with use like anything else, and chosen half the time by an urge that overstates it) cut the leave rule's acquisitions in a poor habitat from 0.9 to between 0.65 and 0.35, lower as the feed got stronger. Committed returns barely noticed the feed.
    - **Try:** before dropping something complex, give it a fixed number of spaced tries (around ten, every few days), then judge it; and don't judge it against your feed.
    - **Exception:** under heavy distress the returns barely paid (the edge fell from +0.66 to +0.09), so relief comes first (finding 3).
    - *Simulated with invented parameters (the acquired-taste curve is calibrated). Across worlds with parameters redrawn within 3×: returns acquired more in 85% (the rest tied) and gave more long-run pleasure in 90% (95% with a feed); a poorer habitat made the leave rule acquire more in 95%; the feed cut its acquisitions in 75% of poor-habitat worlds (the rest tied); distress shrank the edge in 82%.* [results](results/hx_foraging.txt)
    - *Changed from the first draft:* the first draft's feed never wore off and was chosen only by its true value. That feed cut the leave rule's acquisitions harder (95% of worlds, 0.9 → 0.1), but it also raised the leave rule's pleasure, which narrowed the returns' lead. The realistic feed is weaker on both counts: the leave rule takes it in at most about 45% of slots rather than up to 90%, it no longer makes the leave rule's life clearly better (62% of worlds), and the returns' lead no longer narrows (55%, a coin flip).
14. **Depth and breadth compete once skills cost upkeep.**
    - If each learned taste costs upkeep from a limited capacity and fades when unused (as foraging skills do in Tinker, Mangel and Estes's model of specialist predators), the deeper your pursuits, the fewer you can keep: for the deepest kinds the best number fell from 4–8 with no budget to 2–3.
    - Going from 2 to 8 deep pursuits went from helping (+0.6 per slot) to hurting (−0.2 to −0.5); going from 2 to 8 light, shallow ones still helped (+0.7).
    - Losing a favourite now and then, with grief that grows faster than its share (as in finding 1), adds competition even without a budget: a lost deep taste takes its skill with it and must be relearned.
    - **Try:** keep a few deep pursuits; let extra breadth be light things that need little upkeep; notice when a new deep interest is crowding out an old one.
    - **Exception:** it depends on what the budget counts. If it counts skills however deep, depth is cheaper than breadth; if it counts units of skill, they cost the same and simply compete. Whether there is a budget at all is untested. Mixing shallow breadth into deep pursuits almost never paid (0–2% of worlds). Breadth won only when losses were frequent and grief heavy (4× the default loss rate and grief), and then pure shallow breadth beat every mix.
    - *Simulated with invented parameters. With loss risk on: under a budget, depth and breadth competed in 95–100% of redrawn worlds; without one, in 78% (from losses alone); the budget made the competition stronger in 90–100%.* [results](results/hx_digestion_budget.txt)
    - *Changed from the first draft:* the first draft had no loss risk. Adding it left the budget result standing and made depth and breadth compete even without a budget (78% of worlds, was 38%). It did not rescue mixes: they still lost to pure depth at the default loss rate, and lost to pure breadth when loss was heavy.

### Putting it together: what this says about routine

Several results point the same way: **make the timing regular, keep the content varied.**

- **Routine helps** for pleasures that build with regular use (touch and exercise seem to; regular use beat on-off cycling, and no oscillating schedule beat a fixed one), for practicing calm (steady practice pays; practicing only when things are bad doesn't), for relief cycles like effort then rest, and for acquiring new tastes through spaced exposure.
- **Routine hurts** when the content is always the same (people adapt to fixed circumstances almost completely, to varied activities much less), when everything is scheduled (planned sessions crowded out curiosity, which was already finding good options), and when a habit automates numbing.
- **A good routine, by the model:** a stable frame of regular times; varied content inside it, rotating across different kinds of experience and stopping before things go stale; social time timed by energy rather than quota; some unscheduled time for curiosity; and moderate arousal for most of the day, ending on the best part.

When all the mechanisms were run together in [one combined model](model/hx_combined.py), 6 of 11 headline claims held, 4 weakened, and 1 reversed. Those verdicts mostly survived [checks of three key assumptions](model/hx_assumption_checks.py): how heavily suffering is weighted, pain adapting more slowly than pleasure, and calm being a skill that takes practice to build. See [docs/theory.md §6b](docs/theory.md).

**Likely novel** (see the prior-art notes): the pleasure-as-relief crossover, breadth-as-resilience conditional on convex grief with the bundle threshold, and the integrated model. Most single components already exist in the literature and are cited.

## Running

```bash
pip install -r requirements.txt
./run_all.sh        # regenerates results/*.txt (several minutes)
```

Each script also runs on its own from `model/`; each has a docstring describing its model and choices.

## Status

Exploratory and not peer reviewed. Open problems include the optimality of the three-phase relief policy, a general dynamic proof that liking-driven choice helps, freedom as a rule in a multi-agent setting, and every magnitude. Issues and critiques are welcome.

## License

Code: MIT ([LICENSE](LICENSE)). Docs, proofs and notes: CC BY 4.0 ([LICENSE-docs.md](LICENSE-docs.md)).

## Citation

reeswrites (2026). *Hedonic expansionism: a theory and toy formal models.* https://github.com/reeswrites/hedonic-expansionism-model
