Product - L6 AI Engineer
Module 10: Deploying ML & AI Products
Workshop 10.1 · Template — Production Maturity Ledger
[DECODED logo]

---

## Why this document exists

"Are we production-ready?" is a question every team answers differently, which makes it
almost impossible to compare progress or spot the gap that actually matters. This ledger
gives AuraWell — and, for your own workplace relevance, you — a shared L1→L3 scale across
four axes of production maturity, so a rating means the same thing whoever gives it.

**This is a standalone artefact — keep it.** It's yours to carry forward: after Workshop 10.1 you
rate the deploy axis against the release work you did in it; Workshop 10.2 asks you to come back and
rate monitoring; the module Challenge (your work-based activity) is where you complete the rest.
One file, added to three times — not three half-artefacts you have to remember to read together.
Each time you return to it, it should already make sense on its own, without needing that session
replayed for you.

## How to use it

Rate each axis you've been asked to complete against the L1–L3 descriptor that best matches
the evidence you actually produced in the workshop — not the evidence you *could* produce with more
time. Cite that evidence in the row. Log one concrete gap per axis: the thing that's true
right now, that would need to change to move up a level.

---

## The ledger

Every axis and its descriptors are here from the start, so this stays one document you keep
adding to. Rate **Deploy** after Workshop 10.1, and push it before 10.2; the two **Monitor** rows are what you come back and fill in
during Workshop 10.2, and **Secure** and **Govern** are completed in the module Challenge.

| Axis | L1 | L2 | L3 | Your rating | Evidence | One concrete gap |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| **Deploy** *(rate after 10.1)* | Manual, ad-hoc release — someone runs a command by hand, with no gate and no record of why | Registry-gated release — a version is promoted through the registry with a quality check in front of it | Progressive delivery + an automated retrain gate — traffic shifts by policy, not by hand, and a new model is only promoted when it clears a check with no human step | | | |
| **Monitor — drift & data quality** *(rate in 10.2)* | Nobody's watching until a user or colleague says something looks wrong — no metric is computed, no threshold exists, and no one is named as the person who'd respond if it did. | Drift and quality metrics (PSI/KS/KL, missingness, schema checks) exist and get run — but by a person, on demand, in a notebook. The check is trustworthy; whether it happens this week depends on someone remembering to run it. | The same checks run on a schedule and page a named owner when a tuned threshold is crossed — tuned deliberately against alert fatigue, with the cost of that monitoring weighed against the cost of missing the next drift. | | | |
| **Monitor — agent/LLM telemetry** *(rate in 10.2)* | Calls aren't traced at all — the only signal the agent broke is a user complaint. | Every call is traced (latency, tokens, structured-output validity) and someone can open a trace *after* being told something's wrong — but nobody watches the aggregate proactively, and nothing distinguishes "my code is broken" from "the shared tier is under load." | Validity rate, latency and token cost are rolled up as an ongoing signal with a threshold and a named owner, read alongside the shared tier's own load signals — so a slow call gets correctly blamed on the agent or the tier, not guessed at. | | | |
| **Secure** *(module Challenge)* | | | | | | |
| **Govern** *(module Challenge)* | | | | | | |

> **Why monitoring gets two rows and deployment gets one.** Watching a feature distribution and
> watching an agent's call chain are genuinely different disciplines — one is a statistical
> question about data, the other an operational question about a shared inference tier. Rating
> them together would hide whichever one you're actually weaker at.

---

## Worked example — Deploy axis, filled

> A completed example, so you can see what "citing the evidence" actually looks like before
> you rate your own. This is the *shape* to match, not the rating to copy — your own
> evidence (which strategy, which gate, what promotion you actually carried out) may put you
> at a different point on the scale.

| Axis | L1 | L2 | L3 | Your rating | Evidence | One concrete gap |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| **Deploy** | Manual, ad-hoc release — someone runs a command by hand, with no gate and no record of why | Registry-gated release — a version is promoted through the registry with a quality check in front of it | Progressive delivery + an automated retrain gate — traffic shifts by policy, not by hand, and a new model is only promoted when it clears a check with no human step | **Between L2 and L3** | We promote through the MLflow registry by alias (`staging` → `production`), not by hand-copying a file, and a batch that fails the Pandera gate never reaches `promote_model.py` — that's solidly L2. We're not at L3 yet: CT's gate assigns `staging` on its own, but the workshop's move to `production` was still a person deciding to move the alias, and our traffic-shift strategy (blue-green) is an instant full cutover, not a policy-driven gradual shift. | Nothing tells us a release has gone bad *after* it ships. The gate protects us on the way out: `promote_model.py` scores each retrain beside the model serving users on the same holdout rows and refuses it unless it wins by more than the noise and clears an absolute floor, and CT runs it automatically after every retrain. But once a version is serving, the only detector is a person noticing: in A1 that was support tickets, and the rollback was a human moving an alias by hand. Until degradation is spotted automatically, L3's "no human step" can't hold. |

---

## 🚀 Stretch

If you completed Stretch C (the canary on ministack), additionally rate a **cloud-native maturity**
axis reflecting that work (e.g. is your infrastructure defined as code and reproducible, or
was it clicked together once?). Same L1–L3 scale; same rule — cite what you actually built.
