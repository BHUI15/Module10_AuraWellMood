Product - L6 AI Engineer
Module 10: Deploying ML & AI Products
Workshop 10.1 · Template — Deployment Runbook
[DECODED logo]

---

## Why this document exists

A model that's good in a notebook isn't automatically safe to run in front of AuraWell's
users — that gap is what today's four activities close. This runbook is the
single place all four land: the next person on shift (or you, in six months) should be able
to read it and know exactly what's live, why it's trusted, and what to do if it breaks —
without re-running your afternoon.

**One document, filled as you go.** Your working copy, `deployment_runbook.md`, is already in your
repo root: setup made it from this file. Add to it after each activity — each section names the activity that feeds it,
so you're never writing from a blank page and never writing the same fact twice. A completed
example of every section is at the foot of this file.

---

## 0. Header

| Field | Value |
| :-- | :-- |
| Model | AuraWell_Mood_Regressor |
| Version under review | |
| Date | |
| Owner | |
| Reviewed with | |

---

## 1. Incident / rollback log — *feeds from A1*

One row per incident, timestamped. Terse on purpose: this gets written *during* the fire,
not after it.

> **The load-bearing column is "How you knew."** Without it, this is a record that something
> was changed by somebody. With it, it's a record of a *diagnosis* — which is what makes the
> next person able to tell "we shipped a bad version" apart from "our data changed", instead
> of guessing at 4:45pm on a Friday.

| When (UTC) | What broke | How you knew | Action taken | Result |
| :-- | :-- | :-- | :-- | :-- |
| | | | | |

**Two habits worth keeping from this row**

- **Name the version, not "the old one."** "Rolled back" is not reproducible six months later;
  "moved `production` onto v1" is.
- **Write the timestamp you noticed, not the time you finished.** The gap between the two is
  the number your team will actually want to reduce.

---

## 2. Deployment strategy & promotion — *feeds from A2*

Choosing canary, blue-green, a feature flag or a dark launch isn't a coin toss — it's a
trade-off between AuraWell's risk tolerance and how fast you want to move. Writing the
reasoning down (not just picking a strategy in your head) is what lets someone else check it
later. Fill this in **after** you've actually implemented something: the SLOs and the
promotion evidence have to describe what you built, not what you planned to.

**Strategy chosen:** ☐ Blue-green ☐ Feature flag ☐ Dark launch ☐ Canary (reverse proxy) ☐ Other:

**Why this one, for AuraWell specifically** (what's the cost of this strategy going wrong,
versus the cost of moving slower?):

**Rung reached:**
☐ **Rung 1 — the app decides.** Two versions on two ports, no proxy in the request path.
☐ **Rung 2 — the platform decides.** A reverse proxy splits live traffic by weight.
☐ **🚀 Stretch C — ministack.** Same decision, defined as code.

*A canary strategy commits you to Rung 2 — a weighted split needs a per-request decision that
can't be made from inside the app. If you argued for canary, this is where that consequence
shows up.*

**SLOs used to size the choice.** Define these for the model you're actually serving — a
small, CPU-served tabular regressor, not the GPU inference-server world M08 covered for LLMs.

| SLO | Target | How you'd check it |
| :-- | :-- | :-- |
| p95 latency | | |
| Throughput | | |

> **On the numbers.** One illustrative pairing for a model like this is *p95 latency < 200 ms,
> plus a throughput target*. It is there to show the scale, not to hand you an answer.
> It doesn't fix a throughput figure. State your own for both, and be ready to say what it's
> based on (AuraWell's actual expected concurrent users, not a guess pulled from an
> LLM-serving context).

**Registry promotion evidence** — the version `staging` already pointed at when you started
(CT's gate put it there; you read it, you don't move it), then the alias move you carried out:

| Step | Alias | Version | Verified how |
| :-- | :-- | :-- | :-- |
| 1 — read | `staging` (set by CT's gate) | | |
| 2 — moved | `production` → | | |

**Rollback path if this version needs pulling:** (which alias moves back, to which version)

**What would change your mind:** one thing that, if it happened in production, would make you
reconsider this strategy next time.

---

## 3. Data-quality gate evidence — *feeds from A3*

**What the gate checks (batch-level, Pandera):**

**Evidence — one green run, one red-at-the-gate run:**

| Run | Batch used | CI result | What it caught (if red) |
| :-- | :-- | :-- | :-- |
| Green | | | — |
| Red | | | |

---

## 4. Lifecycle & asset register — *feeds from the `Explain` activity, extended in A4*

A production model is never just the model file — it's the model, the container it ships in,
the data pipeline that feeds it, and the CI/CD that builds and promotes it, each with its own
owner and its own dependencies. If nobody writes that down, "what does this actually depend
on?" only gets answered by whoever remembers, and they eventually leave.

**You are extending the table below, not starting from a blank one.** It already tracks the
assets behind Friday's release, half-filled. Some cells are deliberately blank — decide what
belongs there before you add your own rows in A4.

| Field | What it captures |
| :-- | :-- |
| Artefact | The thing itself — a model version, a container image, a dataset, a pipeline step |
| Owner | Who is accountable for it — not just who built it |
| Dependency | What it needs to run, and/or what depends on it |
| Status / stage | Where it currently sits in its lifecycle |
| Retirement / retention note | *(left blank on purpose — see the note below the table)* |

| Artefact | Owner | Dependency | Status / stage | Retirement / retention note |
| :-- | :-- | :-- | :-- | :-- |
| `AuraWell_Mood_Regressor` v1 (`champion` alias) | Priya Sharma | Trained on the M07 telemetry batch; needs the MLflow registry to be resolvable | Serving (rolled back into `production` on Friday afternoon) | |
| `AuraWell_Mood_Regressor` v2 (Friday afternoon's release) | Priya Sharma | Same training pipeline as v1; introduced the units bug that caused Friday's incident | Not serving — rolled back, still registered | |
| Mood-predictor container image | | Built on the Gitea runner (never on your VM) from the repo's `mlflow-dockerfile/Dockerfile`, packaging whichever version the promotion alias points at, and tagged with that alias (`:staging`, `:production`) — by `ct.yaml` after the gate passes, or by `build-image.yaml` on demand | Rebuilt after every promotion | |
| Wearable-telemetry data-quality gate (`src/data_validation.py` + the `ct.yaml` step) | Priya Sharma | Depends on: the incoming telemetry batch. Blocked by: a failed check stops `run_experiment.py` and `promote_model.py` from running at all | | |
| CI/CD workflows (`ci.yaml`, `ct.yaml`, `build-image.yaml`) | | `ci.yaml` runs on every push, `ct.yaml` on its weekly schedule or on demand, `build-image.yaml` on demand; all three depend on a registered Gitea Actions runner | | |
| *(A4 — add your rows here)* | | | | |

> **Two blanks worth pausing on before you fill them.** Who owns a container image once it's
> built and running — the person who built it, or whoever's on call when it fails? And what
> "status/stage" even means for a *workflow file* rather than a model version — is a `.yaml`
> ever "in production," or just always running? There's no single right answer; write down the
> one your group actually agrees on, because that's the decision an auditor will ask about.

> **On the last column.** It's here because a production asset eventually gets replaced or
> decommissioned, and this register is where that gets recorded when it happens — not today.
> Leave it blank for now; you'll meet what belongs there later in the module.

---

## 5. Handover documentation — *feeds from A4*

**Handover paragraph for a non-technical stakeholder** (paste or link the plain-language
paragraph you produced — the one someone else read aloud without stumbling):

**Repaired prompt that produced it** (the reusable artefact; next month's handover starts here):

---

## 6. Sign-off

| Field | Value |
| :-- | :-- |
| Is this version safe to leave serving? | ☐ Yes ☐ No — see §1 |
| Outstanding gaps (carry to the Production Maturity Ledger) | |

---
---

# Worked example — every section, filled

> **What this is.** One group's completed runbook, to show what "citing the evidence" looks
> like. This is the *shape* to match, not the answers to copy — a Rung-2 canary group's §2
> reads completely differently, and that's expected. §1 and §3 reuse the exact evidence from
> the built A1 and A3 solutions, so you can check your own entries read the same way. §2's SLO
> numbers are an **illustrative** example for a small CPU-served tabular model,
> not a measurement. §5 is illustrative too — your real paragraph comes out of A4.

## 0. Header

| Field | Value |
| :-- | :-- |
| Model | AuraWell_Mood_Regressor |
| Version under review | v3 (the retrain that followed the rollback) |
| Date | 2026-01-16 |
| Owner | Priya Sharma |
| Reviewed with | On-call teammate |

## 1. Incident / rollback log

| When (UTC) | What broke | How you knew | Action taken | Result |
| :-- | :-- | :-- | :-- | :-- |
| 2026-01-16 16:52 | `production` served mood ~607; the scale is 1–10 | read the registry: the version `production` pointed at came from a retrain tagged `seed_fault=units_x100`, and the same input row scored 6.07 on the version `champion` pointed at — so the inputs weren't the problem, the version was | moved the `production` alias v2 → v1; restarted the server | scores back on the 1–10 scale; support told |

## 2. Deployment strategy & promotion

**Strategy chosen:** ☑ Blue-green

**Why this one, for AuraWell specifically:** Mood scores feed a wellbeing coach — a wrong score
for even a slice of users, for the length of a canary ramp, is a worse outcome for a
health-adjacent app than briefly doubling infrastructure cost. Blue-green gives us an instant,
instantly-reversible cutover: users are always talking to exactly one version, never a
statistically-averaged mix of two.

**Rung reached:** ☑ Rung 1 — two versions on two ports (5001 stable, 5101 candidate), no proxy
in the request path; the dashboard's `MOOD_ENDPOINT` env var is what actually flips.

| SLO | Target | How you'd check it |
| :-- | :-- | :-- |
| p95 latency | **< 200 ms** *(illustrative, not measured)* | Time the `/invocations` call across a batch of repeated requests. This is a CPU-served scikit-learn pipeline, not a GPU-served LLM, so the bar is much tighter than the vLLM SLOs from M08. |
| Throughput | **Sized to AuraWell's own load, not a fixed figure** — we assumed a few concurrent requests at any moment, since this is a single low-traffic wellness app checking one user's mood after a telemetry sync, not a shared inference tier | Load-test locally with a small burst of concurrent `curl` calls and confirm p95 latency still holds under that burst. |

**Registry promotion evidence:**

| Step | Alias | Version | Verified how |
| :-- | :-- | :-- | :-- |
| 1 — read | `staging` (set by CT's gate) | v3 (the retrained candidate, pulled as `:staging` and served on port 5101) | Read the alias map with `get_registered_model(...).aliases`; `curl`'d `/invocations` on 5101 directly; scores sat in the 1–10 range |
| 2 — moved | `production` → v3 | v3 | Set `MOOD_ENDPOINT=http://127.0.0.1:5101/invocations`, restarted the dashboard, re-checked a live prediction in the UI |

> **Why v3 and not v2.** v2 is the broken units-bug model — the one that caused A1's incident
> and predicts in the hundreds. It is never the thing you promote. The candidate behind
> `staging` is Priya's retrain *after* the rollback, which CT's gate put there: v3.

**Rollback path:** move `production` back to the `champion` alias (v1) and flip `MOOD_ENDPOINT`
back to `http://127.0.0.1:5001/invocations` — the same move A1 already rehearsed under incident
conditions, now available as a deliberate, non-incident rollback too.

**What would change your mind:** if AuraWell's traffic grew enough that doubling infrastructure
for every release became expensive, we'd reconsider — a reverse-proxy canary trades our instant
cutover for a cheaper, gradual one, at the cost of a slice of users briefly seeing the candidate.

## 3. Data-quality gate evidence

**What the gate checks (batch-level, Pandera):** column presence (catches schema drift, e.g.
`heart_rate_avg` renamed), the `mood_score` range (catches the units bug that caused Friday's
incident), and a null-rate ceiling per column (catches a sensor outage, not the batch's normal
~5% missingness).

| Run | Batch used | CI result | What it caught (if red) |
| :-- | :-- | :-- | :-- |
| Green | `smart_watch_telemetry.csv` | PASSED, exit 0 — `ct.yaml` proceeded to retrain + gate | — |
| Red | `smart_watch_telemetry_nullspike.csv` | FAILED, exit 1 — `ct.yaml` stopped before retrain | `heart_rate_avg: failed 'null_rate<=15%'` — ~30% of readings missing |

## 4. Lifecycle & asset register

Rows added in A4: the `staging`→`production` promotion recorded as a status change on the
model-version row, and the container-image row's owner filled in (Platform, per this session's
discussion — the on-call team, not the person who ran the build).

## 5. Handover documentation

**Handover paragraph:** *"AuraWell's mood-prediction feature is back to normal after Friday
afternoon's fault. The fault was in the new version we built, not in anything users' watches sent
us. We switched back to the version that was already working, and added an automatic check so
that this same mistake cannot reach users twice."*
(Illustrative shape only — your real paragraph comes from A4 and has to survive being read
aloud to someone outside engineering.)

## 6. Sign-off

| Field | Value |
| :-- | :-- |
| Is this version safe to leave serving? | ☑ Yes |
| Outstanding gaps (carry to the Production Maturity Ledger) | Promotion to `production` is still a manual alias move. CT's gate assigns `staging` itself when a retrain outscores the serving model, but no quality signal moves `production`, and nothing yet detects a bad release after it ships. |
