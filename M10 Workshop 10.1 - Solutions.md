Product - L6 AI Engineer

<img src="https://brand-assets.decoded.com/logos/decoded_round.svg" alt="Decoded logo" width="120">

# Module 10: Deploying ML & AI Products — Workshop 10.1 Example Solutions

- [A1 — "Launch-Day Meltdown": worked solution](#a1--launch-day-meltdown-worked-solution)
- [A2 — Deployment strategy: worked solution](#a2--deployment-strategy-worked-solution)
- [A3 — Data-quality gate: worked solution](#a3--data-quality-gate-worked-solution)
- [A4 — "Prompt Rescue": worked solution](#a4--prompt-rescue-worked-solution)
- [A4 — the plain-language handover: a finished exemplar](#a4--the-plain-language-handover-a-finished-exemplar)

---

## A1 — "Launch-Day Meltdown": worked solution

Make sure you can explain the order you worked in: **you
worked out what had happened first, and only then moved an alias.** The diagnosis is what told
you which fix was right.

### The diagnosis, in one paragraph

A healthy endpoint returning nonsense has three plausible causes, and you can eliminate two of
them from what's already recorded. The version `production` was pointing at came from a retrain
whose own record says it was trained against a target 100× too large. Send an identical input row
through both aliased versions and you get **606.96** from one and **6.07** from the other — same
input, two answers, a factor of 100 apart. Because the input was identical, a change in
the input data cannot explain the difference: **the data had not changed, but the model had.** So
the fault is in _the model itself_: a bad training run that was then released. The fix is to move an
alias to another version, but the cause was not a versioning mix-up. No alias had been pointed at
the wrong version by mistake. The version `production` pointed at was itself broken, and it was
released anyway.

The distinction matters because the two diagnoses need different follow-up work. A versioning mix-up ends when
you re-point the alias. A bad training run ends when something stops that model being built —
which is why **A3** exists.

### 1.5 — read what's on record

```python
from mlflow.tracking import MlflowClient

c = MlflowClient()
model = c.get_registered_model("AuraWell_Mood_Regressor")
print("aliases:", model.aliases)

for v in c.search_model_versions("name='AuraWell_Mood_Regressor'"):
    run = c.get_run(v.run_id)
    print(f"v{v.version}  seed_fault={v.tags.get('seed_fault')}  from run '{run.info.run_name}'")
    print(f"      {v.description}")
```

```
aliases: {'production': 2, 'champion': 1}
v2  seed_fault=units_x100  from run 'v2_units_bug'
      Retrain with a units bug: target ×100, predicts in the hundreds. DO NOT SERVE.
v1  seed_fault=none  from run 'v1_known_good'
      Known-good mood-predictor carried over from M07. Predicts on the 1–10 scale.
```

Three separate things to take from that output:

- **The alias map lives on the registered model, not on each version** — so read it with
  `get_registered_model(...).aliases`, which is new-ish if you last used MLflow 2.
- **`production` is on the version whose own description says DO NOT SERVE.** Someone released it
  anyway. Incidents like this, where the warning was on record and the release went ahead anyway,
  are typical rather than rare.
- **Your version numbers may not be 1 and 2.** If the registry already held a version before your
  VM was seeded, these come through as v2 and v3 — the aliases and the descriptions tell you which
  version is which, and the numbers do not. The steps in this activity find each version through
  its alias, so they work whatever your numbers are.

### 1.6–1.7 — the check that rules drift out

```python
import mlflow
import pandas as pd

row = pd.DataFrame([{"user_id": "user_001", "date": "2024-01-01", "steps": 7420.0,
                     "activity_level": "Active", "sleep_hours": 8.2, "sleep_score": 98.0,
                     "heart_rate_avg": 55.49}])

for alias in ("production", "champion"):
    m = mlflow.pyfunc.load_model(f"models:/AuraWell_Mood_Regressor@{alias}")
    print(f"{alias:11s} -> {m.predict(row)[0]:.2f}")
```

```
production  -> 606.96
champion    -> 6.07
```

`606.9571…` ÷ `6.0695…` = **exactly 100**. The prediction is wrong by a
clean factor, not by a varying amount. A clean factor like 100 points to a units mistake; a model
that had got worse over time would not be off by such a round number.

**On drift, briefly:** drift means the _incoming data_ has shifted away from what the model was
trained on. It is a common cause of a model's predictions getting worse, and it was reasonable to
suspect it here, but the identical-row check in 1.6 rules it out for this incident. Workshop
10.2 spends its first hour measuring drift properly, rather than ruling it out with one row.

### 1.8–1.9 — move the alias, then restart the server

```python
from mlflow.tracking import MlflowClient

c = MlflowClient()
NAME = "AuraWell_Mood_Regressor"
good = c.get_model_version_by_alias(NAME, "champion").version
c.set_registered_model_alias(NAME, "production", good)
print(f"production now -> v{good}")
print("aliases:", c.get_registered_model(NAME).aliases)
```

```
production now -> v1
aliases: {'production': 1, 'champion': 1}
```

Now curl the still-running server **before** you restart it:

```
{"predictions": [606.9571004268283]}
```

Still broken. The alias moved and production didn't change, because the server resolved the alias
**once, at startup**. Moving the alias and shipping the change are
two separate steps. If you were to treat the first as if it were the second, users would keep
getting the broken model while you believed the fix was live. Restart:

```bash
mlflow models serve -m "models:/AuraWell_Mood_Regressor@production" -p 5001 --env-manager local
```

> `--env-manager local` serves inside your currently-active environment instead of building a fresh conda
> environment — right for the lab, and far faster. If the restart won't bind to the port, the old
> worker processes are still holding it: `lsof -ti :5001 | xargs -r kill -9`.

### 1.10 — check the fix

```
{"predictions": [6.069571004268282]}
```

Back on the 1–10 scale. _Now_ the incident is over.

### 1.11 — the log row

| When (UTC)       | What broke                               | How you knew                                                                                                                                                         | Action taken                                                              | Result                                                    |
| :--------------- | :--------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------ | :-------------------------------------------------------- |
| 2026-01-16 16:52 | live mood scores ~607; the scale is 1–10 | registry: the version on `production` came from a retrain tagged `seed_fault=units_x100`; the same input row scored 6.07 on `champion`, so the inputs hadn't changed | moved `production` onto the `champion` version (v1); restarted the server | scores back to 1–10 (6.07 on the check row); support told |

### What you should be able to say in shareback

- **The diagnosis came first, and it chose the fix.** "The model we shipped is broken" pointed at a
  specific known-good version; "the data has changed" would have pointed somewhere else entirely.
- **Rollback was a pointer move** — no retrain, no rebuild — and it was only that cheap _because_
  the previous version was still in the registry, still serveable, and still labelled.
- **The promotion gate would have refused v2, but v2 never went through it.** The CT gate in
  `promote_model.py` scores the candidate and the model serving users on the same held-back rows
  (the holdout), at the moment it decides, and refuses anything below an absolute floor of
  r² 0.05. Scored that way against the real 1–10 moods, v2's r² is about **−136,600**: it misses
  every answer by a factor of 100, so the gate would stop it at the floor. v2 reached users because
  someone released it by hand, around the gate. A gate only protects the releases that are routed
  through it.
- **The promotion gate assumes the batch's labels are correct; checking them is A3's job.**
  The holdout is cut from the batch CT trains on. If the _batch_ had arrived with every mood ×100, rather than the target being scaled
  inside training as it was for v2, the holdout would be ×100 too. The correctly trained serving model
  would then score **−13.4** and a ×100 retrain **0.2813** (r² is unchanged when the target and the
  predictions scale together), and the gate would promote the broken model by a margin of about
  +13.7. A tight range check on `mood_score` catches that before anything trains, and **A3** is where
  you build it. Separately, AuraWell found out about this incident from support tickets rather
  than from a monitor. Record that gap in **A5**'s Ledger.

_(The endpoint transcripts above were captured against the seeded registry on the authoring
machine; your prediction values will match, since seeding is deterministic.)_

---

## A2 — Deployment strategy: worked solution

Files: `release_router.py` (rung 1, completed — drop it over `dashboard/release_router.py`) and
`nginx.conf` (rung 2, completed — over `deploy/nginx.conf`). A filled-in §2 of the runbook is the
"Worked example" section at the foot of `templates/deployment_runbook_template.md`. Make sure you
can explain the three decisions below. They are what A2 teaches.

> **About the numbers here.** Every figure was captured against two real versions serving at
> once. Predictions are deterministic, so yours should match if your pinned versions do — but
> nothing in the activity depends on that. What matters is that _your_ two versions give two
> different numbers and that you can say which one answered.

### Decision 1 — the rungs differ in _who decides which version answers_, not in how hard the tools are

| Strategy     | Who decides which version answers           | Rung  |
| :----------- | :------------------------------------------ | :---- |
| blue-green   | a deployment-wide setting (`MOOD_ENDPOINT`) | 1     |
| feature flag | the app, per user                           | 1     |
| dark launch  | the app — it calls both, shows one          | 1     |
| **canary**   | **the platform, per request**               | **2** |

The first three need to know something the app already knows (which deployment this is, who
the user is). A canary needs a decision made _for every request as it arrives_, and code
running inside the app cannot make that decision without becoming the router itself. That is
why a weighted coin flip in the client is not a canary: it puts the release decision back in
the application, which is the thing rung 2 removes.

### Decision 2 — the alias is an input to the release, not a label added afterwards

Nobody in this activity typed a version number: every stage found the version through the
alias instead. Trace what the alias touched, from gate to container:

| Stage                         | What reads the alias                                                                                                                                 |
| :---------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------- |
| CT gate (`promote_model.py`)  | **assigns** it to the retrain it just scored, and only when that retrain outscores the serving model by more than the noise on the same holdout rows |
| CT export (`export_model.py`) | downloads `models:/AuraWell_Mood_Regressor@staging` into `model_dir`                                                                                 |
| CD build (`ct.yaml`)          | tags the pushed image `…:staging`                                                                                                                    |
| you, in 2.2                   | `podman pull $IMG:staging`                                                                                                                           |

All four stages use the same alias name, so nobody edits a command, copies a version number or
rebuilds anything by hand. `production` is read the same way, which is why moving _that_ alias is
how the promotion is recorded.

Moving an alias does not, on its own, ship anything. Two limits apply:

- **A server reads the alias once, when it starts.** A release is the alias move _plus_ a restart
  or redeploy of whatever serves it. A1's step 1.9 showed this, and 2.8 here is the same act.
- **Moving an alias in your registry does not steer CT.** CT runs on the runner against a
  tracking store built fresh for the job, where the only thing that assigns the alias is CT's own
  gate. And once CT has promoted, if you were to re-run it on unchanged data, the retrain would
  be identical to the model that run committed, so the gate would refuse it at a margin of
  `+0.0000` and nothing new would be packaged.

It follows that a version with **no** alias on it has no route
into an image at all. That is why the broken v2 from Friday needed a `:v2` tag published
separately, during setup before the session, for the containment drill — the pipeline would never
package it, because nothing points at it.

Two gotchas both come from the same fact — **a process reads its inputs once, at startup**:

- `mlflow models serve` resolves the alias when it starts. Move an alias under a running
  server and nothing changes until you restart it.
- `MOOD_ENDPOINT` is read when the dashboard starts. A blue-green cutover is an env change
  **plus a restart**. Restarting a caller to point it at a
  different backend is an ordinary release operation, not a shortcut taken for the lab.

### Decision 3 — a strategy is only real if you can see which version answered

You cannot manage a release you cannot observe. Two ways to see it, and rung 2 needs both:

1. **Fingerprint the prediction.** Same reading to both versions, two different numbers.
2. **Ask the platform.** `add_header X-Mood-Upstream $upstream_addr always;` in the proxy
   config makes every response name the container that produced it. Once routing is the
   platform's job, reporting on routing is the platform's job too.

### The load-bearing lines

```python
if _bucket(user_id) < rollout_percent:      # strictly `<`: 0 means nobody, 100 means everybody
    return CANDIDATE_ENDPOINT
```

```python
digest = hashlib.sha256(user_id.encode()).hexdigest()   # hash, don't roll a die —
return int(digest, 16) % 100                            # the same user, the same version, always
```

```python
try:                                        # dark launch: the candidate's failure must never
    shadow = predict(CANDIDATE_ENDPOINT, payload)   # become the user's failure, so it gets
except requests.RequestException:                  # its own try/except and its own slot
    shadow = None
```

```nginx
server mood-stable:8080    weight=9;        # relative weights, so 9:1 IS the release dial
server mood-candidate:8080 weight=1;        # -> roll back: candidate `down` (and stable's weight back if you had cut over)
```

### What it looks like when it works

**2.4 — the fingerprint.** Same reading, two versions:

```
$ curl -s http://127.0.0.1:5001/invocations -H 'Content-Type: application/json' -d "$PROBE"   # v1, the incumbent
{"predictions": [3.6306919285393895]}
$ curl -s http://127.0.0.1:5101/invocations -H 'Content-Type: application/json' -d "$PROBE"   # the retrain, the candidate
{"predictions": [3.1433674715976423]}
```

**Rung 1 — all three strategies, from `python dashboard/release_router.py`:**

```
user_048 -- incumbent says 3.6307, candidate says 3.1434

blue-green  -> this deployment is pointed at http://127.0.0.1:5001/invocations

feature flag, across all 50 AuraWell users:
   rollout   0% ->  0 users []
   rollout  10% ->  1 users ['user_027']
   rollout  20% ->  8 users ['user_012', 'user_027', 'user_033', 'user_035', ...]
   rollout 100% -> 50 users [...]
   0% is nobody and 100% is everybody — the two ends a release must get right.
   Re-run this: the same users, every time. That stickiness is the whole point.
   sanity check on 10,000 ids: 986 at a 10% rollout — the hash is fair.
   But 10% of AuraWell's 50 users is one person. At this size, name the cohort.

dark launch:
[dark-launch] served=3.6307 candidate=3.1434
   the user was shown 3.6307 — the incumbent's answer, as promised
   the candidate's answer, 3.1433674715976423, went to the log and nowhere near a user
```

That output shows two things. First, the hash is fair: over 10,000 ids a 10% rollout lands on 986. But AuraWell has **50 users**, so "10%" is one person. A low-traffic app cannot set exposure
as a percentage; it has to name the users it wants in the cohort. Put that finding about AuraWell
in your justification.

Second, the dark launch keeps the user safe when the candidate fails. The run below tests that by
stopping the candidate, rather than taking it on trust:

```
$ podman stop mood-candidate      # the candidate is now dead
$ python -c "from dashboard.release_router import dark_launch, PROBE; print(dark_launch(PROBE))"
[dark-launch] candidate unavailable, user unaffected: HTTPConnectionPool(host='127.0.0.1',
  port=5101): Max retries exceeded ... Connection refused
(3.6307…, None)                   # the incumbent's answer, printed in full, and no shadow
$ podman start mood-candidate     # bring it back: rung 2's proxy won't start without it
```

**Rung 1 — the blue-green cutover, through the real dashboard.** Nothing but the environment
variable changed between these two runs:

```
BLUE  (incumbent)  MOOD_ENDPOINT=http://127.0.0.1:5001/invocations
   dashboard rendered: ### Predicted Mood Score: 3.63/10
GREEN (candidate)  MOOD_ENDPOINT=http://127.0.0.1:5101/invocations
   dashboard rendered: ### Predicted Mood Score: 3.14/10
```

**Rung 2 — the canary.** The app is pointed at the proxy on `:8000` and never at a version:

```
$ curl -sD- http://127.0.0.1:8000/invocations -H 'Content-Type: application/json' -d "$PROBE" | grep -i 'X-Mood\|predictions'
X-Mood-Upstream: 10.89.0.2:8080
{"predictions": [3.6306919285393895]}

100 requests at weight 9:1  ->  stable=89  candidate=11
 60 requests at weight 5:5  ->  stable=33  candidate=27
```

One way to produce those counts. It asks each version for its fingerprint first, on its own port,
so it works with your two numbers rather than the ones above. Then it sends the same reading
through the proxy and sorts every answer into stable, candidate or other:

```bash
# Send the same reading through the proxy 50 times and count which version answered each time.
PROBE='{"dataframe_split": {"columns": ["user_id","date","steps","activity_level","sleep_hours","sleep_score","heart_rate_avg"],
        "data": [["user_048","2024-01-30",6960.0,"Active",4.7,39.0,75.03]]}}'
ask() { curl -s "$1" -H 'Content-Type: application/json' -d "$PROBE" | sed -E 's/.*\[([^]]*)\].*/\1/'; }

# Each version's fingerprint: its own answer to this reading, asked directly on its own port.
STABLE=$(ask http://127.0.0.1:5001/invocations)
CANDIDATE=$(ask http://127.0.0.1:5101/invocations)
echo "fingerprints: stable=$STABLE  candidate=$CANDIDATE"

# Counting only means something if both versions answered and gave different numbers.
if [ -z "$STABLE" ] || [ -z "$CANDIDATE" ] || [ "$STABLE" = "$CANDIDATE" ]; then
  echo "Can't tell the versions apart: check both containers are running (podman ps) and see 2.4."
else
  N=50; stable=0; candidate=0; other=0
  for i in $(seq "$N"); do
    case "$(ask http://127.0.0.1:8000/invocations)" in
      "$STABLE")    stable=$((stable + 1)) ;;
      "$CANDIDATE") candidate=$((candidate + 1)) ;;
      *)            other=$((other + 1)) ;;   # an error, or an answer from neither version: should stay 0
    esac
  done
  echo "$N requests through :8000 -> stable=$stable ($((100 * stable / N))%)  candidate=$candidate ($((100 * candidate / N))%)  other=$other"
fi
```

Change `N=50` to count more requests, and re-run it after each weight change and reload. The
guard matters: if the candidate were stopped, its fingerprint and every failed request would both
come back empty, and without the check those failures would be counted as the candidate answering.

**89/11 rather than exactly 90/10 is the expected result.** nginx runs several worker processes,
each doing its own weighted round-robin, so the split is a _statistical_ target that gets closer
to 90/10 as requests accumulate. That is why 10 requests would have told you nothing: over 10
requests, how many reach the candidate is mostly chance, so the count cannot show whether the
weighting works.

**2.8 — the promotion, read back out of the registry:**

```
A2 start (A1's rollback done; CT's gate already set staging):
                                   aliases={'production': 1, 'champion': 1, 'staging': 3}

promote what you verified -- the one alias you move
   after production move:          aliases={'production': 3, 'champion': 1, 'staging': 3}
```

The promotion also changes what any new server would serve. You don't need to run this: in 2.8
the `mood-candidate` container is still holding port 5101, so these lines would stop with
"address already in use". If you were to start a server after the move, it would resolve the
alias to the new version:

```
$ mlflow models serve -m "models:/AuraWell_Mood_Regressor@production" -p 5101 --env-manager local
$ curl -s http://127.0.0.1:5101/invocations -H 'Content-Type: application/json' -d "$PROBE"
{"predictions": [3.1433674715976423]}      # the candidate. Before the move: 3.6306919...
```

**2.9 — the rollback, both rungs.** Rung 1 is `MOOD_ENDPOINT` back to `:5001` and a
restart. Rung 2 is two lines and a reload (the stable line gets its weight back, the candidate goes `down`), with no container stopped and no request dropped:

```
   server mood-stable:8080    weight=9;
   server mood-candidate:8080 down;
$ podman exec mood-endpoint nginx -t && podman exec mood-endpoint nginx -s reload
   30 requests after the rollback: stable=30 candidate=0
```

Run `nginx -t` before `-s reload` every time. A bad config fails the test, and the endpoint keeps
serving the last good config. The test does for a config change what A3's data gate does for a
batch of data:

```
$ podman exec mood-endpoint nginx -t
nginx: [emerg] invalid parameter "weight=nine" in /etc/nginx/conf.d/default.conf:2
nginx: configuration file test failed          (exit 1)
   endpoint still serving the OLD good config: stable=9 candidate=1
```

### The containment drill — how much a canary limits the damage

Put the **known-broken v2** behind a 90/10 canary and count who gets hurt:

```
candidate direct: {"predictions": [363.06919285393894]}     # the units bug, still there

50 requests at a 90/10 canary:  sane=45  nonsense=5
   req 11 -> 363.069...   <-- a real user just saw this
   req 21 -> 363.069...
   req 27 -> 363.069...

contain it: one weight change + `nginx -s reload`
30 requests after the rollback:  sane=30  nonsense=0
```

At a 90/10 canary, 5 of the 50 requests (five users) got the broken score, and only until someone
noticed. On Friday **every** user got it for an hour, and the fix was a redeploy. The model was the
same in both cases. What differed was where the release decision was made and what share of users
it could reach.

### On the SLOs

These latencies were measured on a different machine from your VM, so measure your own — but for scale:
p95 was ~12 ms straight to the container and ~12 ms through the proxy. The extra hop
costs almost nothing here. That answers the worry that "a proxy will slow us down": for a small
CPU-served scikit-learn pipeline the proxy is not the bottleneck, and both sit comfortably inside an
illustrative target of < 200 ms. Say what you measured and what you assumed; a target with
no method behind it is not an SLO.

---

## A3 — Data-quality gate: worked solution

Files, all in `Example Solutions/`: `data_validation.py` (the completed gate — drop it over
`src/data_validation.py`), `test_data_validation.py` (goes in `tests/`) and `ct.yaml` (over
`.gitea/workflows/ct.yaml`). Make sure you can explain the two decisions below. They are what A3
teaches.

### Decision 1 — why Pandera for the batch, not pydantic

You already know pydantic (the coach's `ActionPlan`). It's the right tool for **one record**.
But the faults here are properties of a **whole column**:

| Fault                                      | Why one-record-at-a-time can't see it                          |
| :----------------------------------------- | :------------------------------------------------------------- |
| null spike (30% of heart-rate missing)     | each cell is just "null or not" — the _rate_ is a column fact  |
| schema drift (`heart_rate_avg` → `hr_bpm`) | a record can't tell you a column is _missing across the batch_ |

So: **Pandera guards the batch, pydantic guards the record.** Match the validator to the boundary.

### Decision 2 — a gate is not a second cleaner

The clean batch is _deliberately messy_: negative steps, `sleep_hours` up to 47.7, ~5% nulls.
The M07 `TelemetryCleaner` handles all of that. If your gate re-checks it, you'll fail clean data.
Keep ranges **wide**; aim only at what the cleaner can't safely absorb. The one tight contract is
the **target** (`mood_score` 1–10) — a wrong-scale label is A1's units bug arriving through the
data instead of the training code, and it is the one form of that bug the promotion gate cannot
see (see A1's shareback points).

### The load-bearing lines

```python
def _null_rate_ok(series):
    return series.isna().mean() <= MAX_NULL_RATE     # a RATE, not a per-cell test
```

```python
Check(_null_rate_ok, element_wise=False, ignore_na=False)   # ignore_na=False so the check SEES the nulls
```

```python
DataFrameSchema(columns={...}, strict=False)   # missing required column -> error (catches drift)
```

### Verified behaviour

```
$ python src/data_validation.py Data/smart_watch_telemetry.csv
=> DATA QUALITY GATE PASSED for smart_watch_telemetry.csv — safe to retrain.        (exit 0)

$ python src/data_validation.py Data/smart_watch_telemetry_nullspike.csv
=> DATA QUALITY GATE FAILED for smart_watch_telemetry_nullspike.csv — pipeline BLOCKED:
   - heart_rate_avg: failed 'null_rate<=15%' (e.g. False)                            (exit 1)

$ python src/data_validation.py Data/smart_watch_telemetry_schemadrift.csv
=> DATA QUALITY GATE FAILED for smart_watch_telemetry_schemadrift.csv — pipeline BLOCKED:
   - (schema): failed 'column_in_dataframe' (e.g. heart_rate_avg)                    (exit 1)
```

The `(e.g. …)` slot shows one value that broke the check. The null-rate check judges the whole
column at once, so its only answer is `False`; the schema check's answer is the name of the
column that is missing.

### The CI gate (why it blocks promotion)

In `ct.yaml` the validation step runs **before** retrain. A non-zero exit fails the job, so
every step below it is skipped — retrain, gate, package, build, push. A bad batch can't produce
a model, let alone promote one or get one into an image anybody could pull:

```yaml
- name: Validate incoming data quality
  run: python src/data_validation.py Data/smart_watch_telemetry.csv
- name: Retrain the model
  run: python run_experiment.py
- name: Evaluate and gate (promote only if better)
  run: python promote_model.py
```

Locally you can prove the ordering the same way CI does — the chain stops at the gate:

```bash
python src/data_validation.py Data/smart_watch_telemetry_nullspike.csv \
  && python run_experiment.py && python promote_model.py
# gate fails -> retrain & promote never run -> no new version reaches your registry
```

### The two CT runs, as they should look

**The green run** is the first clean dispatch of the session. Every step passes, and the
promotion gate's log reads:

```
Holdout: 590 rows no model in this comparison has trained on.
Serving now (mlflow-dockerfile/model_dir, committed by the last promotion) test_r2: 0.1924
Retrained candidate (v1) test_r2: 0.2813
=> IMPROVEMENT: 0.2813 vs 0.1924, a margin of +0.0889 on the same rows, measured just now.
Decision recorded in mlflow-dockerfile/promotions.log.
=> PROMOTED v1 to '@staging'.
```

The model serving users is the older one committed in `model_dir` before this workshop; the retrain outscores it by about
seven times the noise on those rows. The run's last steps then commit the promoted model and a
`PROMOTED` line in `promotions.log` back to `main`.

**Between the runs,** that commit is why your push of the faulty-batch edit is rejected
(`! [rejected] main -> main (fetch first)`). `git pull --rebase`, then push. Rebase replays your
edit on top of CT's commit rather than adding a merge commit.

**The red run** stops at **Validate incoming data quality**, with the Pandera reason in the log:

```
=> DATA QUALITY GATE FAILED for smart_watch_telemetry_nullspike.csv — pipeline BLOCKED:
   - heart_rate_avg: failed 'null_rate<=15%' (e.g. False)
```

Retrain, promotion gate, package, build and push are all skipped. No retrain happened, so the
promotion gate wrote nothing and this run commits nothing back.

**A red run that isn't from the data gate.** A second clean dispatch goes red too, but at **Evaluate and
gate**: the retrain is identical to the model the first run committed, so the gate prints
`=> NO IMPROVEMENT: 0.2813 vs 0.2813 is a margin of +0.0000 …` and exits 1. That is the promotion
gate doing its job, not the data gate. If a CT dispatch earlier in the session already did the
promoting, that refusal is the best clean run you can get. Record it as green evidence for the
batch (its data-quality step passed) alongside the earlier `PROMOTED` line in `promotions.log`,
and say so in the row.

### Tests

`test_data_validation.py` asserts the four behaviours (clean passes; null-spike, schema-drift and
corrupted-target each blocked) plus the pydantic record boundary. Once it is in `tests/`, it runs
under CI via `ci.yaml`, so the gate's own logic is proven on every push — CI proves the code, the
gate proves the data. Put it there beside the unfinished starter and 4 of its 6 tests fail, by
design: the four batch tests need the checks you haven't written yet, while the two record tests
pass because `TelemetryRecord` ships complete. So add it once your gate is finished, or CI goes red.

---

## A4 — "Prompt Rescue": worked solution

The repaired prompt at the bottom is one good answer
among several. The diagnosis above it is what you can reuse when you write other prompts.

### The four faults, and the missing instruction behind each

| Fault in the output                                                                                                                                                                                                  | The instruction the prompt never gave                                                                                                                                                    |
| :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Wrong reader.** It opens by explaining what AuraWell is, then talks about `ColumnTransformer` branches. Nobody is served: the newcomer doesn't need the product pitch, and the product manager can't use the rest. | _Who_ is reading it, and _what decision they have to make_. "Professional" is not an audience.                                                                                           |
| **No decisions, no reasons.** It describes a system. It never says "we did X because Y", so a reader can't judge whether anything was a good call — which is the only thing a handover is for.                       | The **structure**: for each decision we made, state the decision, then the reason.                                                                                                       |
| **Confidently wrong facts.** It invented a system. See the table below — a third of the technical detail describes something AuraWell doesn't run.                                                                   | The **facts to use**, and an explicit _don't add any others_. Given no facts, a language model describes the most typical ML platform from its training data, not the one AuraWell runs. |
| **No limits, so it ran to a manual.** "Comprehensive", "detailed" and "best practices" are all instructions to write _more_. A handover note came back as seven sections and a glossary.                             | A **length and format** limit, and a list of words that are banned for this reader.                                                                                                      |

### What it made up — check these against your own repo

Every row below is a claim in the output that is false about the repo on your VM. This is the part
that makes a weak prompt dangerous rather than merely unhelpful: it's fluent, so it doesn't read
like a guess.

| The output says                                                          | Your repo actually                                                                                                                          |
| :----------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------ |
| the estimator is **gradient-boosted trees**                              | uses `RandomForestRegressor` (`run_experiment.py`)                                                                                          |
| the numeric branch does **imputation → scaling**                         | imputes the median and does no scaling at all                                                                                               |
| the split is **time-ordered**, cross-validation **grouped by `user_id`** | uses a plain random `train_test_split(..., random_state=42)` and an ungrouped 3-fold grid search                                            |
| failing rows are **quarantined to a separate location**                  | A3's gate blocks the batch (exit 1) and writes no quarantine file anywhere                                                                  |
| there is a **staging environment** fed an **anonymised recent slice**    | is one VM. `staging` here is an alias in MLflow's model registry, which A2 uses to find the candidate, not an environment with its own data |

**Some of the output is right**, and that makes it harder to check. The single-pipeline-object
argument, the `random_state=42` determinism point, "CI proves the code, CT proves the model", and a
promotion gate that must pass before a retrain can ship are all true of your repo. Even there it
made one error: it claimed the gate _registers and promotes_ the candidate. It does promote:
`promote_model.py` assigns the `staging` alias itself when the retrain outscores the serving model.
But it registers nothing. `run_experiment.py` registered the version before the gate ran, and the
gate only decides whether that version gets the alias. Fluent output that is
70% correct costs you more review time than output that is obviously wrong, because you have to
check all of it.

### The repaired prompt

```text
Write a short handover note about AuraWell's mood-prediction feature.

AUDIENCE — write for two people, neither of whom writes code: our product manager and our
compliance lead. They have to decide whether the feature stays switched on for users this week.

FACTS — use only these. Do not add any others, and do not invent names, dates or numbers.
- Friday 15:45: we released a new version of the mood-prediction model.
- Within the hour, users reported mood scores of around 607. The scale only goes from 1 to 10.
- We checked our records for that release. The new version had been trained against scores 100
  times too large, so it had learned the wrong scale. The information arriving from users'
  watches had not changed — the fault was ours, in the release.
- We put the previous version back — the one that had been serving correctly since the feature
  launched — and confirmed a normal score of 6.1 before we told support it was fixed.
- We have since added an automatic check that inspects each batch of incoming data before any
  retraining happens, and stops it if the scores fall outside 1 to 10.
- Still open: nothing watches the live feature after a release, so users noticed this before
  we did.

STRUCTURE — we made two decisions (putting the previous version back; adding the check). For
each, state the decision first and then the reason for it.

CONSTRAINTS
- 150 to 200 words, in three short paragraphs. No headings, no bullet points.
- No engineering jargon. Specifically do not use: registry, alias, rollback, deploy,
  deployment, pipeline, CI/CD, endpoint, container, model drift.
- Plain past tense. Say "we", not "the team".
- End with the one thing we want each reader to do or watch for next.
```

Five things it does that the weak one didn't: names the **reader**, names their **decision**,
supplies the **facts** and forbids others, fixes the **structure**, and sets **limits** — including
a literal list of banned words, which is the cheapest way to stop jargon coming back.

The facts in the prompt are your A1 incident-log row and your A3 gate, rewritten as plain
sentences. You are translating evidence you already produced, not writing new content. If the facts
are hard to assemble, the log entry was probably too thin, and no change to the prompt will fix
that.

### What that prompt produced (verbatim, first attempt)

```text
On Friday at 15:45 we released a new version of the mood-prediction model. Within the hour,
users were reporting mood scores of around 607, on a scale that only runs from 1 to 10. When we
checked our records for that release, we found the new version had been trained against scores
100 times too large, so it had learned the wrong scale. The information arriving from users'
watches had not changed. The fault was ours, in the release.

We put the previous version back — the one that had been serving correctly since the feature
launched. We did that because it was the fastest way to return users to accurate scores, and
because we knew that version worked. We confirmed a normal score of 6.1 before we told support
the problem was fixed. We have also added an automatic check that inspects each batch of
incoming data before any retraining happens and stops it if the scores fall outside 1 to 10. We
added it because this was a fault we introduced ourselves, and the check catches that same
mistake before it can reach users again.

One thing remains open: nothing watches the live feature after a release, so users noticed this
before we did. For the product manager, please decide whether the feature stays switched on this
week knowing we would again learn of a problem from users rather than from our own systems. For
the compliance lead, please note that the wrong scores came from our release, not from users'
data, and watch for whether that distinction needs recording.
```

The output is usable but not finished. **It came back at 262 words against a 150–200 limit**,
about 30% over. Language models often overrun a length limit without saying so, which is why you
read the output as an editor, checking it against the brief, rather than as a proofreader checking
the wording.

The weak prompt's output fails harder, and in three ways at once. Even the excerpt in Exhibit A
runs to 260 words, and it is a fraction of a reply that ran to seven sections and a glossary.
There is **not one stated reason** for any decision AuraWell actually took (the reasons it does
give are for choices it invented), and there are five words the reader won't have —
_artefact, deployment, pipeline, promotion, staging_. Every one of those faults gets worse with length, not better.

The finished, human-edited version — 187 words — is the handover exemplar below. The edit took
under two minutes: cut the restatement of the fault, merge two sentences, and give each reader one
thing to do instead of two.

### What you should be able to say in the workshop's closing discussion

- **The one thing wrong with the starter prompt** (pick your strongest: no audience, no reasons,
  no facts, or no limits) — and the instruction that would fix it.
- **One thing the tool invented**, and how you would catch it. The table above lists five to check.

### What to keep after you finish

- **The repaired prompt is a reusable artefact.** Hand it over with the documentation; next month's
  handover starts from it rather than from a blank box.

---

## A4 — the plain-language handover: a finished exemplar

This is what "fit for a non-technical reader" looks like when it's done: 187 words, no engineering
words at all, and every claim traceable to something you actually produced in the workshop (A1's incident-log
row, A3's gate). It is the GenAI draft **after** a two-minute human edit — not raw output.

> Read **the paragraph alone** aloud, not the notes underneath it — those are written for you,
> not for the reader.

---

### The handover paragraph

AuraWell's mood-prediction feature is working normally again. On Friday at 15:45 we put out a new
version of it. Within the hour, users were telling support that their mood score read around 607,
on a scale that only goes from 1 to 10.

We switched the feature back to the previous version, the one that had been running correctly since
we launched, because that was the quickest way to give users accurate scores again and we already
knew it worked. We confirmed a normal score of 6.1 before telling support the problem was over. The
wrong scores came from the new version we built, not from anything users' watches sent us. We have
since added an automatic check that reads each new batch of user information before any new version
is trained, and stops the work if the scores fall outside 1 to 10, so that this same mistake cannot
reach users twice.

One gap is still open: nothing watches the feature once it is live, so users noticed this before we
did. We would like a decision this week on whether that is acceptable for now.

---

### Why it works

- **It answers the reader's question, not ours.** The product manager needs to know whether to
  leave the feature switched on; the compliance lead needs to know whose fault the wrong data was.
  Both answers are in there, in the first line and the second paragraph.
- **Every decision carries its reason.** "We switched back **because** it was the quickest way…";
  "we added the check **so that** this mistake cannot reach users twice." Strip the reasons out and
  the reader has no way to tell a good call from a lucky one.
- **It's specific.** 15:45, 607, 1 to 10, 6.1. Numbers are what make a handover evidence instead of
  reassurance — and none of them needed a technical word to say.
- **It admits the gap.** "Nothing watches the feature once it is live" is the sentence a reader
  will actually act on, and leaving it out would be the
  most unprofessional thing the note could do. It's also the line that becomes a Ledger entry in A5.
- **It ends with an ask.** A handover that doesn't say what you want from the reader gets read and put away, and nothing
  happens.

### What we translated

Nothing in the left-hand column goes anywhere near this reader. It's here so you can see that
translation means **saying what a thing does**, not finding a softer synonym.

| What an engineer would have written                            | What the reader gets                                                                          |
| :------------------------------------------------------------- | :-------------------------------------------------------------------------------------------- |
| moved the `production` alias back onto v1 and redeployed       | switched the feature back to the previous version                                             |
| the retrain was fit against a target scaled ×100               | the new version we built had learned the wrong scale                                          |
| no observability on the serving endpoint post-release          | nothing watches the feature once it is live                                                   |
| added a Pandera batch contract gating `ct.yaml` before retrain | added an automatic check that reads each new batch before any new version is trained          |
| the incident was a release defect, not an input-data defect    | the wrong scores came from the new version we built, not from anything users' watches sent us |

Two of those are longer in plain English than in jargon. Plain English sometimes
costs extra words, and the cost is usually worth paying: a reader who has to stop and look a word
up has stopped reading the note.

### Where it goes

Into **§5 of your deployment runbook**, together with the repaired prompt. (The extended
lifecycle/asset register goes in §4, the section just above.) It is also what your reader hears
in step 4.4, so it is worth the two minutes of editing. Push the runbook before Workshop 10.2.
