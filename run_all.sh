#!/usr/bin/env bash
# Regenerate every saved result in results/. Run from the repo root.
set -e
cd "$(dirname "$0")/model"
OUT=../results
run() { echo "== $1 $2"; python3 "$1" $2 > "$OUT/${1%.py}${3}.txt"; }
run hx_model.py
run hx_model_v1.py
run hx_v1_variant.py
run hx_v1_wall.py
run hx_v1_middle.py "combo" ""
run hx_v1_middle.py "combo wall" "_wall"
run hx_model_v2.py
run hx_v2_symmetric.py
run hx_p4.py "" "_out"
run hx_relief_types.py
run hx_relief_types2.py
run hx_pleasure_relief.py
run hx_pleasure_relief_phased.py
run hx_p7.py
run hx_updates.py "" "_out"
run hx_social.py
run hx_social_vs_solo.py
run hx_alone_vs_social.py
run hx_broad_social_vs_solo.py
run hx_yield_reference.py
run hx_adaptation_ladder.py
run hx_arousal.py
run hx_lifespan.py
run hx_meaning.py
run hx_death.py
run hx_combined.py
run hx_craving.py
run hx_equanimity.py
run hx_effects.py
run hx_assumption_checks.py
run hx_pair.py
run hx_acquired_taste.py
run hx_foraging.py
run hx_digestion_budget.py
# Second-round forager scripts. The robustness sweeps make these slow: about 4-5 hours in all on
# one core (learning forager ~75 min, drift ~45, discovery ~40, coforager ~25, choice mix ~22,
# memory ~22, variation ~19, F1 check ~5).
run hx_f1_check.py
run hx_learning_forager.py
run hx_learning_forager.py "--liked" "_liked"
run hx_choice_mix.py
run hx_coforager.py
run hx_coforager.py "--liked" "_liked"
run hx_variation.py
run hx_memory.py
run hx_discovery.py
run hx_discovery.py "--friend" "_friend"
run hx_discovery.py "--sessions" "_sessions"   # full sessions vs stopping at the first adoption, 100 seeds (~7 min)
run hx_drift.py
run hx_consistency.py
run hx_consistency.py "--ant" "_ant"
# Third-round scripts: durability audit (~45 min on 2 cores; reruns findings 6, 7, 13, 14 and drift
# under three durability assumptions), engagement (~4 min), bridges (~9 min), axis search (~15 min,
# 2 processes; HX_SEEDS, HX_WORLDS and HX_PROCS shrink it for smoke tests).
run hx_durability.py
run hx_engagement.py
run hx_bridges.py
run hx_axes.py
# Fourth round: search dial and inner work (~12 min on 2 cores; HX_SEEDS, HX_WORLDS, HX_PROCS as above).
run hx_search_inner.py
run hx_search_inner.py "pleasure" "_pleasure"   # (b3) the practice's pleasure side (~10 min on 2 cores)
run hx_search_inner.py "traps" "_traps"         # (t) contentment traps, finding 27 (~30 min on 2 cores)
run hx_search_inner.py "sessions" "_sessions"   # finding 22 against full vs first-find sessions, 100 seeds (~11 min on one core)
# Fifth round: the forager modules inside hx_combined, and whether findings 13-24 hold with all of them on
# together (~25 min each on one core; the durability rerun ~15 min; HX_SEEDS shrinks them).
run hx_consistency_modules.py "--first-find"   # saved under the pre-Dec 2026 search sessions
run hx_consistency_modules.py "--drift 3 --first-find" "_drift3"
run hx_consistency_modules.py "--dur wears --no-budget --no-diagnose --first-find" "_wears"
(export HX_SEEDS=100; run hx_consistency_modules.py "--no-diagnose --first-find" "_seeds100")   # slow: the higher-seed rerun
(export HX_SEEDS=100; run hx_consistency_modules.py "--only 18,22 --no-diagnose" "_sessions")   # 18 and 22 under full sessions (~6 min)
(export HX_SEEDS=100 HX_PROCS=2; run hx_consistency_modules.py "--only 13,14,16,20,23,24 --no-budget --no-diagnose" "_full900")   # full sessions at 900 slots (~20 min)
(export HX_SEEDS=100 HX_PROCS=2; run hx_consistency_modules.py "--T 1000 --no-budget --no-diagnose" "_T1000")   # the reference: 3,000 slots (~2.5 h on 2 busy cores)
# Sixth round: the bar (~16 min on one core; HX_SEEDS and HX_WORLDS shrink it for smoke tests).
run hx_bar.py
run hx_bar.py "revision" "_revision"   # capped bar and company-raised tau (~4 min)
# Seventh round: medium (shared-feature satiation vs a shared attention resource; ~10 min on 2 free
# cores, mostly the 30-world robustness check; HX_SEEDS, HX_WORLDS, HX_PROCS as above).
run hx_medium.py
# Eighth round: wanting's properties (~3 min of CPU) and anticipation and remembered value (~5 min of CPU).
run hx_wanting.py
run hx_anticipation.py
# Ninth round: body state (~2 min) and fixed sizes (~1 min): attention slots and two kinds of suffering.
run hx_body_state.py
run hx_sizes.py
# Tenth round: equanimity as a costly skill (~25 min on 2 cores; HX_SEEDS, HX_FSEEDS, HX_PROCS shrink it).
run hx_equanimity_skill.py
# Eleventh round: advice by temperament (~50 min on one core under load; HX_WORLDS shrinks the robustness sweep).
run hx_temperament.py
run hx_temperament.py "parts" "_parts"   # which part of a bundle does it; search effort by policy
echo done
