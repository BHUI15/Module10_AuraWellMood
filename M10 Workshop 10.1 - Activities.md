L6 AI Engineer · Module 10 · Workshop 10.1

<img src="https://brand-assets.decoded.com/logos/decoded_round.svg" alt="Decoded logo" width="120">

# Workshop 10.1 - Activity Sheet

*Deploying ML & AI products*

Today you take AuraWell's mood predictor from a broken release to a controlled one. In the workshop, you diagnose a bad release and roll it back, release a fixed version so fewer users are exposed if it's wrong, and stop faulty data before it is trained into a model. After the workshop, you write a handover a non-technical reader can act on, and rate how mature the release process now is.

The activities run in order. Each one starts where the last one finished. Activities 0 to 3 happen in the workshop. Activities 4 and 5 are yours to complete after it, and must be pushed before Workshop 10.2 starts.

Keep one idea in mind all day: **diagnose before you change anything, and write down how you knew.**

> **BEFORE YOU START**
>
> - **Work in your own Gitea repo**, `learnerXXXX-workshop` (`XXXX` is your learner number).
>   - Your facilitator has already loaded today's starting point into it. Activity 0 checks it.
> - **Keep two files up to date all day**, both in your repo root.
>   - `deployment_runbook.md`: Activities 1 to 4 fill its sections, §1 to §5. Activity 4 fills two.
>   - `production_maturity_ledger.md`: you rate one row after the workshop, in Activity 5, then return to it in 10.2 and the module Challenge.
> - **Run every command from your repo root** unless a step says otherwise.
> - **Each step has a tag** telling you how to work.
>   - **GUIDED**: every command is given. Copy, run, check the result.
>   - **GROUP** or **PAIRS**: agree it together before you move on.
>   - **SOLO**: you write or decide it yourself.
> - **Every activity ends with a check.** If yours doesn't pass, work through the "If you're stuck" box, then ask.
> - **Answers** are in `M10 Workshop 10.1 - Solutions.md`, with code in `Example Solutions/`.

## Activities

**PART 1: SETUP AND INCIDENT RESPONSE**

- **0** [Check your starting point](#activity-0--check-your-starting-point)
- **1** [Launch-day meltdown: diagnose before you roll back](#activity-1--launch-day-meltdown-diagnose-before-you-roll-back)

**PART 2: RELEASE STRATEGY**

- **2** [Choose and implement a deployment strategy](#activity-2--choose-and-implement-a-deployment-strategy)

**PART 3: DATA QUALITY**

- **3** [Data-quality gates on the telemetry pipeline](#activity-3--data-quality-gates-on-the-telemetry-pipeline)

**PART 4: HANDOVER AND RATING** (after the workshop)

- **4** [Prompt rescue: lifecycle documentation with GenAI](#activity-4--prompt-rescue-lifecycle-documentation-with-genai)
- **5** [Production Maturity Ledger: the Deploy row](#activity-5--production-maturity-ledger-the-deploy-row)

**APPENDIX**

- [Exhibit A: the weak starter prompt](#exhibit-a-the-weak-starter-prompt) (for Activity 4)
- [Stretch activities](#stretch-activities)
- [Reference: what setup changed in your repo](#reference-what-setup-changed-in-your-repo)
- [Before you finish: checklist](#before-you-finish-checklist)
- [Glossary](#glossary)

---

# Part 1: Setup and incident response

Check your repo is ready, then find out why the live model is giving impossible answers and roll it back safely.

## Activity 0 — Check your starting point

*Before Activity 1*

In this activity, you'll confirm your repo, Python environment and model registry are ready. By the end, `pytest` will be green and you'll know where your lab pages are.

### Steps

#### 0.1 Go to your repo · GUIDED

A new terminal opens in `~/Documents`, not in your repo. Start every new terminal today with this line:

```bash
cd "$(find ~ -maxdepth 5 -type d -name 'learner*-workshop' 2>/dev/null)" && pwd
```

- It should print one folder: `learner<your number>-workshop`.

#### 0.2 Check the starting point is in · GUIDED

Run these three checks:

```bash
git log --oneline -1 --grep="M10 10.1 starting state"   # prints one line
grep runs-on .gitea/workflows/*.yaml                    # every line shows your number
pytest                                                  # all tests pass
```

- A `runs-on:` line that names no real runner doesn't fail. The job just waits forever, which you would only notice in Activity 3.

#### 0.3 Check your library versions match the pins · GUIDED

Compare the two outputs:

```bash
python -c "import sklearn, mlflow; print('scikit-learn', sklearn.__version__, '| mlflow', mlflow.__version__)"
grep -E '^(scikit-learn|mlflow)==' requirements.txt
```

- If the versions differ, run the line below and tell your facilitator:

  ```bash
  python -m pip install --user -r requirements.txt
  ```

- Keep `--user`. The lab's conda environment belongs to the system, so a plain install can fail with `Permission denied`.

#### 0.4 Check your two working files exist · GUIDED

`deployment_runbook.md` and `production_maturity_ledger.md` should be in your repo root. If either is missing, copy it from its template:

```bash
cp templates/deployment_runbook_template.md deployment_runbook.md
cp templates/production_maturity_ledger_template.md production_maturity_ledger.md
```

#### 0.5 Note your lab address · GUIDED

Your lab pages are at `https://code-labXXXX.labs.decoded.com/`, using the same number as your repo. You need it in Activities 1 and 2.

> **DON'T**
>
> - **Don't create a venv.** Your lab logs you into a conda environment with everything installed. A venv breaks `mlflow models serve --env-manager local` in new terminals (it fails with `return code 127`).
> - **Don't delete `mlflow.db` or `mlruns/`.** They hold the model versions Activity 1 investigates. Only your facilitator can recreate them.

### Check you are done

- 0.1 prints one folder, your own.
- 0.2: the `git log` line prints one line, every `runs-on:` shows your number, and `pytest` is green.
- 0.3: your scikit-learn and mlflow versions match `requirements.txt`.
- Both working files are in your repo root.

> **IF YOU'RE STUCK — TRY THESE IN ORDER**
>
> 1. Any check in 0.1 or 0.2 fails before you have changed anything? That is a setup problem, not yours. Tell your facilitator.
> 2. Looking for your M07 work? It is saved in the `end-of-m07` tag. `git show end-of-m07:<path>` prints any file from it.
> 3. More detail on what setup changed is in the Appendix, under "[Reference: what setup changed in your repo](#reference-what-setup-changed-in-your-repo)".

---

## Activity 1 — Launch-day meltdown: diagnose before you roll back

*Runbook §1*

In this activity, you'll find out why the live model returns mood scores of about 607 on a 1–10 scale, then roll it back. By the end, you'll have one incident-log entry that records how you knew which version was safe.

The server is healthy and fast. The problem is **what it answers**. Diagnose first: until you know the cause, you don't know which version is safe to roll back to.

### What you have

- An MLflow registry with two versions of `AuraWell_Mood_Regressor`:
  - alias `production`: the live version, giving wrong answers
  - alias `champion`: the last version the team recorded as good.
- Check the version numbers in the registry. Don't assume they are v1 and v2.
- §1 of `deployment_runbook.md`: the incident log.

### Steps

#### 1.1 Open three terminals · GUIDED

Give each one a job, and start each with the `cd` line from 0.1:

- **Server**: runs the model.
- **UI**: runs the MLflow UI.
- **Work**: everything else.
- A server keeps its terminal busy while it runs. `Ctrl+C` stops it.

#### 1.2 Serve the live model · GUIDED

In the **server** terminal:

```bash
mlflow models serve -m "models:/AuraWell_Mood_Regressor@production" -p 5001 --env-manager local
```

- Wait until it reports that it is listening.

#### 1.3 Confirm the problem · GUIDED

In the **work** terminal:

```bash
curl -s http://127.0.0.1:5001/invocations \
  -H 'Content-Type: application/json' \
  -d '{"dataframe_split": {"columns": ["user_id","date","steps","activity_level","sleep_hours","sleep_score","heart_rate_avg"],
        "data": [["user_001","2024-01-01",7420.0,"Active",8.2,98.0,55.49]]}}'
# expect: {"predictions": [606.9571004268283]}
```

- This confirms the problem is real. It doesn't tell you why.

#### 1.4 Start the MLflow UI · GUIDED

In the **UI** terminal:

```bash
ls mlflow.db && mlflow ui --backend-store-uri sqlite:///mlflow.db \
  --cors-allowed-origins "https://*.labs.decoded.com" \
  --allowed-hosts "*.labs.decoded.com"
```

- `ls mlflow.db` stops the command if you are in the wrong folder. Without it, the UI silently creates an empty registry and shows no models.
- Open `https://code-labXXXX.labs.decoded.com/proxy/5000/` in your browser.

#### 1.5 Read the release record · GROUP

Open **Models → `AuraWell_Mood_Regressor`** and find:

- which version `production` points at, and which version `champion` points at
- what each version says about itself: its description, and a `seed_fault` tag if it has one
- the run behind the live version. Click through to it: that is where the training decision is recorded.

#### 1.6 Send the same row to both versions · GUIDED

In the **work** terminal, type `python` and keep it open until 1.8. Paste this, then press Enter twice:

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

#### 1.7 Name the diagnosis · GROUP

Decide which of these it is, and what rules out the other two. Say it in one sentence: *"This is \_\_\_, because \_\_\_."*

| Candidate | What it means | How you would tell |
| :-- | :-- | :-- |
| **Drift**: the data moved | Live readings are unlike anything the model was trained on. | Both versions give sensible answers to the same row. The live inputs are what is unusual. |
| **Versioning problem**: the wrong model is live | A good model exists, but `production` points at the wrong one. | Nothing in the live version's own record shows it was built wrong. It just shouldn't be live. |
| **Bad training run**: the model itself | The live version was built wrong. Releasing it worked exactly as designed. | The live version's own record (its run, description or tags) shows a fault in how it was built. |

**Don't move any alias until your group has agreed the diagnosis.**

#### 1.8 Roll back · GUIDED

In the same Python session, point `production` at the version you showed is safe. Replace `N` with its version number:

```python
from mlflow.tracking import MlflowClient

c = MlflowClient()
c.set_registered_model_alias("AuraWell_Mood_Regressor", "production", "N")
```

- Moving the alias is the rollback decision, and the registry records it.

#### 1.9 Restart the server · GUIDED

The server reads the alias only when it starts, so users still get the broken version until you restart. In the **server** terminal, press `Ctrl+C`, then run:

```bash
mlflow models serve -m "models:/AuraWell_Mood_Regressor@production" -p 5001 --env-manager local
# "address already in use"? Some workers outlived Ctrl+C. Run this, then try again:
lsof -ti :5001 | xargs -r kill -9
```

#### 1.10 Check the fix · GUIDED

In the **work** terminal, press `Ctrl+D` to leave Python, then re-run the `curl` from 1.3. The score should now be between 1 and 10.

#### 1.11 Log it · SOLO

Add one row to §1 of `deployment_runbook.md`: the time, what broke, **how you knew**, and what you did. "How you knew" is the column that matters.

#### 1.12 Think about

When something last broke in your own team's production, was the diagnosis written down, or only the fix?

### Check you are done

- Your group named the diagnosis, and what ruled out the other two, **before** any alias moved. (Fixed it first? Go back and do the diagnosis. The fix is not the evidence.)
- `/invocations` returns a score between 1 and 10.
- `production` points at the safe version, and you can say which one and why.
- Runbook §1 has one row with a time, and "How you knew" filled in.

> **IF YOU'RE STUCK — TRY THESE IN ORDER**
>
> 1. **What changed?** A new version was released an hour ago, and the release is recorded. Read the registry and the run before you change anything.
> 2. **Drift is about the inputs.** If the same row gives two wildly different answers, the input isn't the problem.
> 3. **`champion`** is the team's record of the last version known to be good.
> 4. **Answer:** the A1 section of the Solutions file. It also shows how to do 1.5 from the terminal with `MlflowClient`. Make sure you can explain why the diagnosis had to come first.

---

# Part 2: Release strategy

Release the fixed retrain so that, if it turns out to be wrong, fewer users see it. One question runs through this part: **where is the decision about who sees the new version made?**

## Activity 2 — Choose and implement a deployment strategy

*Runbook §2*

In this activity, you'll run the stable version and the fixed retrain side by side, choose a release strategy and build it. By the end, you'll have promoted the retrain and proved you can roll it back.

### What you have

- The registry as Activity 1 left it:
  - `production` and `champion` both point at the known-good version.
  - `staging` points at the fixed retrain. CT's promotion gate put it there because it scored better than the live model on the same held-back rows.
  - The broken version (tagged `seed_fault=units_x100`) has no alias.
- Two images in your Gitea registry, tagged by **alias name**, not version number:
  - `:production` is the stable version. `:staging` is the fixed retrain.
  - Both serve `/invocations` on port 8080 inside the container.
- Starter files, already in your repo: `dashboard/release_router.py` (rung 1) and `deploy/nginx.conf` (rung 2).
- Ports: **5001** stable · **5101** candidate · **8000** proxy (rung 2 only).
- §2 of `deployment_runbook.md`.

### The ladder

| Rung | Who decides who sees the new version | Strategies | What you build |
| :-- | :-- | :-- | :-- |
| **1** | The **app** | Blue-green, feature flag, dark launch | Two versions on two ports. App code (or a restart) chooses. |
| **2** | The **platform** | Canary | An nginx proxy that splits traffic by weight, per request. |

- A canary only exists at rung 2: a percentage of live traffic has to be decided per request. If you argue for a canary, you build rung 2.
- A weighted coin flip in the app is **not** a canary. It puts the decision back in the app.
- A feature flag belongs at rung 1 in real systems too: only the app knows who the user is.
- Moving up a rung changes where the decision is made. It doesn't mean harder Podman work.

### Steps

#### 2.1 Stop Activity 1's server · GUIDED

A release runs from a container image, not a terminal. In the **work** terminal:

```bash
lsof -ti :5001 | xargs -r kill -9
```

#### 2.2 Pull and run both versions · GUIDED

Stay in this terminal: the `IMG` variable only exists here. You don't build the images: CT built and pushed them.

```bash
podman network create aurawell-net   # lets the containers find each other by name

# Your image path comes from your git remote, so you don't type it
IMG=$(git remote get-url origin | sed -E 's#^https?://##; s#\.git$##' | tr 'A-Z' 'a-z')/aurawell-mood-regressor
echo "$IMG"                          # check it before you pull

podman pull $IMG:production
podman pull $IMG:staging
podman run -d --name mood-stable    --network aurawell-net -p 5001:8080 $IMG:production
podman run -d --name mood-candidate --network aurawell-net -p 5101:8080 $IMG:staging
```

#### 2.3 Check which versions you pulled · GUIDED

Type `python`, run this, and note the version number for each alias:

```python
from mlflow.tracking import MlflowClient

c = MlflowClient()
print(c.get_registered_model("AuraWell_Mood_Regressor").aliases)   # alias -> version
```

- Follow the chain once: CT chose the version by alias, CD tagged the image with the alias name, and you pulled by alias. Nobody typed a version number, so **moving an alias is the release decision**.
- A server reads the alias only when it starts. Moving an alias changes nothing users see until your routing or a restart puts the new version in front of them.
- Press `Ctrl+D` to leave Python.

#### 2.4 Fingerprint both versions · GUIDED

Send the same reading to both versions and write down each number next to its port:

```bash
PROBE='{"dataframe_split": {"columns": ["user_id","date","steps","activity_level","sleep_hours","sleep_score","heart_rate_avg"],
        "data": [["user_048","2024-01-30",6960.0,"Active",4.7,39.0,75.03]]}}'
curl -s http://127.0.0.1:5001/invocations -H 'Content-Type: application/json' -d "$PROBE"
curl -s http://127.0.0.1:5101/invocations -H 'Content-Type: application/json' -d "$PROBE"
```

- You should get two **different** numbers, both between 1 and 10. The worked solution got 3.63 on 5001 and 3.14 on 5101. Yours may differ.
- From now on, the number that comes back tells you which version answered.

#### 2.5 Choose your strategy and set your SLOs · GROUP

Before you build anything, agree and note down for §2:

- which strategy you'll use, and which rung that puts you on
- why it limits how many users a bad version can reach
- two **SLOs** (service level objectives, the levels of service you commit to). For example: every score is between 1 and 10; at most 10% of requests go to an unproven version; 95% of responses arrive within a time limit you choose.

#### 2.6 Build it at rung 1 · SOLO

Skip this if you chose a canary. Open `dashboard/release_router.py`, fill in the two `# TODO`s, then run:

```bash
python dashboard/release_router.py
```

- The readout shows what each version answers for the same reading, which users your flag sends to the candidate at 0%, 20% and 100%, and what a dark launch shows the user.
- Then prove the strategy you chose:

**Blue-green** (nothing to write). Start the dashboard on the stable version:

```bash
MOOD_ENDPOINT=http://127.0.0.1:5001/invocations streamlit run dashboard/streamlit_dash.py
```

- Open `https://code-labXXXX.labs.decoded.com/proxy/8501/`. Keep the final slash, or the page loads blank.
- To switch, stop the dashboard and restart it with port 5101. Restarting on 5001 is the rollback.

**Feature flag**: `endpoint_for_user()`.

- In the readout, 0% must send nobody to the candidate and 100% must send everybody.
- Run it twice and confirm the **same** users get the candidate both times. That is what makes it a flag, not a coin flip.

**Dark launch**: `dark_launch()`. Both versions run, but the user only sees the stable answer. Prove it still works with the candidate down:

```bash
podman stop mood-candidate
python -c "from dashboard.release_router import dark_launch, PROBE; print(dark_launch(PROBE))"
# expect: the stable version's number, and None
podman start mood-candidate   # everything after this needs both running
```

#### 2.7 Build it at rung 2 · SOLO

Skip this if you chose a rung 1 strategy.

**a.** In `deploy/nginx.conf`, set a starting split of 90/10:

```nginx
server mood-stable:8080    weight=9;
server mood-candidate:8080 weight=1;
```

**b.** Start the proxy. Both versions must already be running. Then point the app at the proxy:

```bash
podman run -d --name mood-endpoint --network aurawell-net -p 8000:8080 \
  -v ./deploy/nginx.conf:/etc/nginx/conf.d/default.conf:ro docker.io/nginxinc/nginx-unprivileged:1.27-alpine
export MOOD_ENDPOINT=http://127.0.0.1:8000/invocations
```

- The proxy runs no model. It forwards each request to one of your two versions, so every answer is one of your two fingerprints.
- `--network aurawell-net` lets nginx find `mood-stable` and `mood-candidate` by name. It looks them up once, when it starts.
- `-v ...:ro` shares your config file, read-only, so editing it and reloading changes the split without a restart.
- `export` only affects programs started afterwards from this terminal. Start the dashboard from here.
- The lab uses `nginx-unprivileged` because its Podman blocks stock nginx (`setgid(101) failed`).

**c.** Prove the split. Send at least 50 requests and count each answer:

```bash
for i in $(seq 50); do
  curl -s http://127.0.0.1:8000/invocations -H 'Content-Type: application/json' -d "$PROBE"; echo
done | sort | uniq -c
```

- At 90/10, expect roughly 45 stable and 5 candidate. With only 10 requests, a 10% canary sends about one to the candidate, which proves nothing.

**d.** Ramp up by editing the weights, then check and reload. Nothing restarts and no request is dropped:

```bash
podman exec mood-endpoint nginx -t          # always check before you reload
podman exec mood-endpoint nginx -s reload
```

#### 2.8 Promote the candidate · GUIDED

Move `production` onto the version `staging` points at. In `python`:

```python
from mlflow.tracking import MlflowClient

c = MlflowClient()
v = c.get_registered_model("AuraWell_Mood_Regressor").aliases["staging"]
c.set_registered_model_alias("AuraWell_Mood_Regressor", "production", v)
print(c.get_registered_model("AuraWell_Mood_Regressor").aliases)
```

- Then send all users to the candidate. **Rung 1:** restart the dashboard on port 5101, or set the flag to 100%. **Rung 2:** change the stable line to `server mood-stable:8080 down;` Then check and reload.
- A release is only done when the alias and the routing agree.

> **DON'T RUN CT YET**
>
> - The `:production` image on Gitea still holds the old model. Moving the alias did not rebuild it. Users get the new model because of your routing, not the image tag.
> - Don't dispatch CT to rebuild it now. Only the first clean CT run of the session promotes a model, and Activity 3 needs that run.

#### 2.9 Roll back and time it · SOLO

Put the stable version back in front of users and confirm its fingerprint returns. Time how long it takes.

- **Rung 1:** restart the dashboard on port 5001, or set the flag to 0%.
- **Rung 2:** give the stable line a weight again, change the candidate line to `server mood-candidate:8080 down;` Then check and reload.
- Your time answers the question "how long would the incident have lasted?"
- This is a drill. Afterwards, send users back to the candidate so the routing matches the `production` alias again.

#### 2.10 Write up §2 · SOLO

In `deployment_runbook.md` §2, record your strategy and why, the rung you reached, your SLOs, each alias move (from which version to which), and your rollback path and time.

#### 2.11 Think about

Which rung is your own team on today, and what would it cost to climb one?

### Check you are done

- Stable (5001) and candidate (5101) ran at the same time, with two different numbers recorded.
- One strategy is **demonstrated**, not described: you can show which version answered a request, and why.
- `staging` traced from the registry to the image tag you pulled, and `production` moved onto that version. You can read the move back from the registry.
- Rollback performed, checked and timed.
- Runbook §2 filled in, including SLOs and alias moves.

> **IF YOU'RE STUCK — TRY THESE IN ORDER**
>
> 1. **Can't tell which version answered?** You have no evidence yet. Go back to 2.4 and get your two fingerprints.
> 2. **Nothing changed after a move?** The alias map is on the registered model: `get_registered_model(...).aliases`. Servers read aliases, and processes read `MOOD_ENDPOINT`, only when they start. Restart after changing either.
> 3. **Rung 2 problems:**
>    - Names not resolving: all three containers must be on `--network aurawell-net`.
>    - Proxy exits straight away and `podman logs mood-endpoint` says `host not found in upstream`: a version isn't running. Run `podman start mood-candidate` (or `mood-stable`), then `podman start mood-endpoint`.
>    - Requests failing: check `podman logs mood-endpoint`, then `podman exec mood-endpoint nginx -t`.
>    - Permission denied reading the config: add `,Z` to the end of the `-v` flag (`...:ro,Z`).
> 4. **Answer:** the A2 section of the Solutions file, plus the completed `release_router.py` and `nginx.conf`. Make sure you can say why a canary can't be built at rung 1.

---

# Part 3: Data quality

Stop a faulty batch of telemetry from ever being trained into a model.

## Activity 3 — Data-quality gates on the telemetry pipeline

*Runbook §3*

In this activity, you'll complete a Pandera contract for telemetry batches and run it in CT before retraining. By the end, CT will go green on a clean batch and red at the data-quality step on a faulty one.

### Key ideas

- **A gate is not a cleaner.** M07's `TelemetryCleaner` fixes expected mess, such as negative step counts and impossible sleep values. The gate catches signs that something upstream broke: a missing column, a spike in missing values, a corrupted label.
- **It checks training data, not live inputs.** That is different from the drift you ruled out in Activity 1.
- **It only catches data that is wrong**, never data that is merely different from what the model was trained on, because it never sees the training data. Workshop 10.2 starts from this limit.
- **Two tools, two jobs.** Pandera checks a whole batch (for example, the share of missing values in a column). The small pydantic `TelemetryRecord` in the starter checks one record.

### What you have

- `src/data_validation.py`: a starter with the `steps` column worked for you and `# TODO`s for the rest. Leave it where it is: CT runs it from there.
- `.gitea/workflows/ct.yaml`, and your registered runner.
- §3 of `deployment_runbook.md`: a two-row table for your green and red runs.
- Three batches in `Data/`:

| File | What's in it | Should |
| :-- | :-- | :-- |
| `smart_watch_telemetry.csv` | The clean batch | **PASS** |
| `smart_watch_telemetry_nullspike.csv` | About 30% of heart-rate readings missing | **FAIL** |
| `smart_watch_telemetry_schemadrift.csv` | Heart rate sent as `hr_bpm` instead of `heart_rate_avg` | **FAIL** |

### Steps

#### 3.1 Complete the contract · GUIDED

In `src/data_validation.py`, follow the worked `steps` column and fill in the `# TODO`s:

- `sleep_hours`, `sleep_score`: wide ranges. The clean batch is legitimately messy.
- `heart_rate_avg`: a wide range, plus the null-rate guard.
- `mood_score` (the target): **tight**, the 1–10 scale. A corrupted label is one of the faults this gate exists to catch.
- `_null_rate_ok`: write its one-line body.

#### 3.2 Test it locally · GUIDED

From the repo root:

```bash
python src/data_validation.py Data/smart_watch_telemetry.csv               # => PASSED, exit 0
python src/data_validation.py Data/smart_watch_telemetry_nullspike.csv     # => FAILED, exit 1
python src/data_validation.py Data/smart_watch_telemetry_schemadrift.csv   # => FAILED, exit 1
```

- Until `_null_rate_ok` is written, **every** batch fails with `steps: failed 'null_rate<=15%' (e.g. NotImplementedError())`. That is expected.
- Clean batch fails? Your ranges are too tight. A faulty batch passes? A check is missing.
- The null-spike reason ends `(e.g. False)`. That is normal: a null-rate check judges the whole column, so there is no single bad value to show.

#### 3.3 Add the gate to CT · SOLO

In `.gitea/workflows/ct.yaml`, add this step directly **above** the step that runs `run_experiment.py`. Match the indentation of the steps around it:

```yaml
      - name: Validate incoming data quality
        run: python src/data_validation.py Data/smart_watch_telemetry.csv
```

- If the batch fails, the job stops here, so `run_experiment.py` and `promote_model.py` never run.

#### 3.4 Run CT on the clean batch · SOLO

Commit and push:

```bash
git add .gitea/workflows/ct.yaml && git commit -m "A3: add data-quality gate"
git push
```

- In Gitea, open your repo's **Actions** tab, choose the CT workflow and click **Run workflow**.
- Leave **Where a passing model gets promoted to** set to `staging`.
- Expect green. This run promotes the retrain and commits the result back to `main`.

#### 3.5 Point the gate at the null-spike batch · SOLO

Change the `run:` line to use `Data/smart_watch_telemetry_nullspike.csv`. Then commit, **pull first**, and push:

```bash
git add .gitea/workflows/ct.yaml && git commit -m "A3: point CT at the null-spike batch"
git pull --rebase      # take CT's commit from 3.4 first, then replay yours on top
git push
```

- Skip the pull and the push is rejected with `! [rejected] main -> main (fetch first)`, because CT committed to `main` in 3.4.

#### 3.6 Run CT on the faulty batch · SOLO

Click **Run workflow** again, still with `staging`.

- Expect red at the step **Validate incoming data quality**, with `heart_rate_avg: failed 'null_rate<=15%'` in the log.
- Check **which** step went red before you record it. Red at **Evaluate and gate** is a different failure (see "If you're stuck").

#### 3.7 Record both runs · SOLO

In §3 of `deployment_runbook.md`, record each run: which batch, which result, and what the red run caught.

#### 3.8 Think about

What arrives in your own pipelines that nobody checks? Would you find out before or after it trained something?

### Check you are done

- Locally, the clean batch passes and both faulty batches fail, each with a readable reason.
- `ct.yaml` runs the gate **before** retraining, and a failing batch blocks retraining and promotion.
- One green CT run and one run red at the data-quality step, both recorded in runbook §3.

> **IF YOU'RE STUCK — TRY THESE IN ORDER**
>
> 1. The clean batch already has about 5% missing values and some negative step counts. Those are **fine**. What kind of change is not?
> 2. A null **spike** is a property of the whole column, not of one cell. `ignore_na=False` (already set) is what lets the check see the nulls.
> 3. **Triggered CT and nothing happens?** It is waiting, not failing. Check that `runs-on:` in `ct.yaml` shows your number, not `learnerXXXX`. If it does, your runner may be down: tell your facilitator.
> 4. **Red at Evaluate and gate, not at data quality?** The promotion gate refused the model. Only the first clean run promotes. A second clean run trains an identical model and is refused with `NO IMPROVEMENT: 0.2813 vs 0.2813`.
>    - If CT had already run earlier today, your clean run in 3.4 will be refused this way. Still do 3.5–3.6 exactly as written.
>    - For the green row, record that **Validate incoming data quality** was green in that run, and the earlier `PROMOTED` line in `mlflow-dockerfile/promotions.log` (after `git pull`). Say in the row that this is what they are.
> 5. **Answer:** `Example Solutions/data_validation.py` and the A3 section of the Solutions file. Be ready to explain why Pandera, not pydantic, is the right tool for a batch.

---

# Part 4: Handover and rating

Explain the workshop's work to people who don't write code, then rate how far the release process has come.

- **You complete both activities after the workshop, on your own.** The workshop's last discussion starts Activity 4 with you: together you diagnose Exhibit A's prompt, which is step 4.1.
- **Push both files before Workshop 10.2 starts.** 10.2 opens by checking your ledger has its Deploy row.
- **Stuck after the workshop?** Work through the activity's "If you're stuck" box, then ask through the Help Centre.

## Activity 4 — Prompt rescue: lifecycle documentation with GenAI

*After the workshop · Runbook §4 and §5*

In this activity, you'll work out why a GenAI prompt produced unusable documentation, repair the prompt and edit what it produces. By the end, you'll have a repaired prompt and a jargon-free handover paragraph that a non-technical reader can act on.

### What you have

- **[Exhibit A](#exhibit-a-the-weak-starter-prompt)** (in the Appendix): the weak starter prompt and an excerpt of what it produced. This is what you diagnose.
- Your notes from the workshop's last discussion: the faults your group found in Exhibit A's prompt.
- Two readers, neither of whom writes code:
  - the **product manager**, who decides whether the mood feature stays switched on for users this week
  - the **compliance lead**, who needs to know whether health data was handled properly.
- A GenAI tool, and the documentation frame from the workshop: **the decision, the reason for it, and whatever a reader needs so they don't repeat a mistake.**
- §4 of `deployment_runbook.md`: the half-completed lifecycle and asset register your facilitator showed in the workshop. You extend it.

### Steps

#### 4.1 Diagnose the prompt, not the output · GROUP, in the workshop

In the workshop's last discussion, read Exhibit A's prompt and output side by side. Find at least **three** reasons the output is unusable. For each one, name the missing instruction that caused it. Write them down: the rest of this activity starts from them.

- Don't edit the output yet. If the prompt is wrong, every regeneration brings the same faults back.

#### 4.2 Repair the prompt · SOLO

Your prompt must state five things the weak one didn't:

- **Reader:** pick **one**, the product manager or the compliance lead.
- **Decision:** what that reader is deciding.
- **Facts:** the facts to use, and only those. This is the part people skip, and the part that stops the tool inventing.
- **Structure:** the decision first, then the reason.
- **Limits:** for example, one paragraph of no more than 150 words, and a list of banned words.

#### 4.3 Regenerate, then edit · SOLO

Read the new output as an editor, not a proofreader. Is every fact one you supplied? Did it keep to your word limit? Fix the rest by hand. The edit is part of the deliverable.

- Replace jargon. Start from this list and add any words your draft got caught on: *alias, artefact, blue-green, canary, CI/CD, container, dark launch, deploy, drift, endpoint, feature flag, inference, latency, MLflow, pipeline, promote, registry, roll back, schema, staging.*
- "The GenAI already said it that way" is not a defence.

#### 4.4 Read it aloud · PAIRS

Ask someone who didn't write your paragraph to read it aloud. Another learner works. A colleague who doesn't write code is a better test. Listen for:

- **a stumble on a word**: that word is jargon, however ordinary it feels to you
- **they can't say back the decision**: the paragraph reports what happened but doesn't hand them the decision
- **"…but why?"**: a decision is missing its reason.
- Revise, and read it again if you need to.

#### 4.5 Save to §5 · SOLO

Paste your repaired prompt and your final paragraph into §5 of `deployment_runbook.md`.

#### 4.6 Extend the register · SOLO

In §4, add rows for what you built in the workshop: the version now serving, the data-quality gate and your release strategy. Fill in **owner** and **dependency**: they are the columns people leave blank and later need.

Then commit and push `deployment_runbook.md`.

#### 4.7 Think about

Who is your own product manager or compliance lead, and could they have acted on your last handover?

### Check you are done

- You can name three distinct faults in the starter prompt, and the missing instruction behind each.
- Your repaired prompt states the reader, the decision, the facts to use, the structure and at least one hard limit.
- Someone who didn't write your paragraph read it aloud without stumbling, and said back the decision it asks for.
- Runbook §4 has your rows with owner and dependency filled in, and §5 has your prompt and paragraph. The prompt is the reusable part: next month's handover starts from it.
- `deployment_runbook.md` is pushed.

### How your paragraph is reviewed

No tool checks it. Your reader in 4.4 is its first review, so ask them to listen for three failures: jargon that has leaked in, a decision with no reason attached, and a paragraph that sounds reassuring but says nothing.

> **IF YOU'RE STUCK — TRY THESE IN ORDER**
>
> 1. **Who is it for?** Which reader does the output's first paragraph serve? If it is "an engineer joining the team", that is a fault, and the prompt never said otherwise.
> 2. **Where's the why?** Find any decision in the output, then look for its reason. The prompt asked for "documentation", not for decisions and reasons.
> 3. **What was it allowed to make up?** Check three technical claims against your own repo. Some will be flatly wrong: the prompt gave no facts, so the tool invented a typical ML system.
> 4. **What stops it running on?** "Comprehensive" and "detailed" are instructions to write more.
> 5. **Answer:** the A4 sections of the Solutions file.

---

## Activity 5 — Production Maturity Ledger: the Deploy row

*After the workshop · Ledger*

In this activity, you'll rate how mature AuraWell's release process is, using only evidence you produced in the workshop. By the end, the Deploy row of your ledger will have a rating, evidence and one gap.

Rate the evidence you produced in the workshop, not the system you now know how to build.

### What you have

- `production_maturity_ledger.md` in your repo, with all four axes and their L1–L3 descriptors already written.
- A worked Deploy row at the bottom of the template.
- You rate **Deploy** only. Monitor comes in 10.2. Secure and Govern are for the module Challenge: leave them blank.

### Steps

#### 5.1 Rate it · SOLO

Choose the descriptor that matches what you built in the workshop. "Between Lx and Ly" is fine if you can say which half sits where.

- Rate the two halves separately first: how a **version** gets promoted (an alias, with or without a gate in front) and how **traffic** reaches it (instant switch or a shifted percentage). Then commit to one rating.

#### 5.2 Add the evidence · SOLO

Name specifics from the workshop: the strategy you implemented in Activity 2, whether your gate actually blocked a batch in Activity 3, and how the version now serving was promoted. A rating with no evidence is an opinion.

#### 5.3 Name one gap · SOLO

What is true right now that would have to change to move up a level? Describe the system, not your schedule: "we ran out of time" is not a gap.

#### 5.4 Save it · SOLO

Commit and push `production_maturity_ledger.md` before Workshop 10.2 starts. 10.2 opens by checking this row is there, and the Challenge comes back to the file too.

#### 5.5 Think about

Where would your own team's release process sit on this row today?

### Check you are done

- The Deploy row has a rating, evidence and one gap, pushed to your repo.
- Every evidence claim names something from the workshop: an alias you moved, a run that went red, a proxy weight you set.
- Your gap describes your system, not your calendar.
- You can say in one sentence why you are not at L3.

> **IF YOU'RE STUCK — TRY THESE IN ORDER**
>
> 1. If your evidence could have been written before the workshop, it isn't evidence from the workshop. What changed?
> 2. The L2 to L3 line is "a person remembered" versus "it happens whether anyone remembers or not". Who did the remembering in the workshop?
> 3. **Answer:** the worked Deploy row at the bottom of the template. If your rating matches it exactly, check that your evidence cites your own work, not the example's.

---

# Exhibit A: the weak starter prompt

For Activity 4. Read the two halves side by side: the prompt that was typed, then what came back. Your job is to explain the second from the first.

### The prompt

```text
You are an expert technical writer. Write professional, comprehensive documentation for our
machine learning deployment at AuraWell. Cover the model, the data pipeline and the CI/CD
setup. Make it detailed and follow industry best practices.
```

It isn't a lazy prompt. It has a role, a subject, a scope and a quality bar. Plenty of real prompts look like this, and they fail the same way.

### What came back (excerpt, word for word)

The full reply ran to seven numbered sections, with an architecture diagram, more than ten tables, a runbook, a governance section and a glossary. The rest follows the same pattern.

```markdown
# AuraWell Machine Learning Platform — Deployment Documentation

**Service:** Mood Prediction & Wellness Coach
**Owner:** AuraWell Data & ML Engineering
**Status:** Production
**Document version:** 1.0

## 1. Overview

AuraWell is a health and wellness application that helps users understand the relationship
between their daily activity, sleep, and how they feel. This document describes the production
deployment of two coupled ML capabilities: a Mood Prediction Model and a Wellness Coach Agent.

### 2.3 Model architecture

The production model is a single scikit-learn Pipeline containing all preprocessing and the
estimator.

    Pipeline
    ├── ColumnTransformer
    │   ├── numeric branch    → imputation → scaling
    │   ├── categorical branch → imputation → one-hot encoding
    │   └── engineered branch  → custom transformers
    └── Estimator (gradient-boosted trees)

### 2.4 Validation strategy

Telemetry is a time series per user, so naive random splitting leaks the future into the past
and inflates scores.

- Split: time-ordered. The most recent contiguous window is held out as the test set.
- Cross-validation during tuning: grouped by user_id so a single user's days cannot appear in
  both folds.

### 3.3 Validation

Quarantined rows are written to a separate location with the failing rule attached, rather than
dropped. A silent drop is an invisible bias; a quarantine file is a reviewable artefact.

### 4.4 Environments and promotion path

| Environment | Purpose | Data | Gate to enter |
|---|---|---|---|
| Staging | Integration + smoke | Anonymised recent slice | Green CI + successful image verify |
| Production | Live traffic | Live | Green staging smoke + passed promotion gate |
```

### Two questions to hold while you read it

- **Who is this written for?** Then re-read who has to act on it by the end of the day.
- **How much of it is true?** Pick any three technical claims and check them against the repo on your own VM.

*This is a real first reply to the prompt above, from a GenAI assistant given no other context about AuraWell. Your tool will word it differently and invent different details, but it will fail in the same ways.*

---

# Stretch activities

> **BEFORE YOU START A STRETCH**
>
> - Ask your facilitator first. The ministack emulator (Stretches A, C and D) may not be set up for your cohort. If it isn't, treat them as Challenge work.
> - Finish the activity's "Check you are done" list before starting its stretch.

## Stretch A — Incident evidence somewhere durable

*After Activity 1*

Send your §1 incident entry to an emulated **S3** bucket instead of a local file. The point is where incident evidence is kept: somewhere durable and shared, not on the machine that just had the incident. No commands are given, because the exact call depends on your cohort's setup.

## Stretch B — The containment drill

*After Activity 2*

#### B.1 Pull the broken version · SOLO

The `:v2` tag was published during setup. No alias points at v2, so no pipeline would package it.

Run this in the work terminal from 2.2, where `IMG` is set. In a new terminal, re-run the `IMG=...` line from 2.2 first.

```bash
podman pull $IMG:v2
```

#### B.2 Run your strategy with v2 as the candidate · SOLO

Use the same routing you built in Activity 2.

#### B.3 Measure the damage · SOLO

How many requests got nonsense before you caught it, and how fast could you stop it? Compare with the incident: every user, for an hour. Add the comparison to §2. It is your strongest argument.

## Stretch C — The same canary on ministack

*After Activity 2*

Define the same routing decision as code on the ministack emulator: the image goes to emulated **ECR**, it is served through **Lambda and API Gateway**, and the canary is Lambda alias weighted routing. Same decision, higher fidelity.

## Stretch D — Gate a cloud deployment

*After Activity 3*

Put your data-quality gate in front of a cloud deployment. If the gate passes, push the image to emulated ECR and deploy through infrastructure as code to your Stretch C endpoint. If it fails, the deploy never happens.

## Stretch E — The cold read

*After Activity 4*

Give your handover paragraph to someone who doesn't write code and hasn't seen this workshop. Can they tell you what decision you are asking them to make?

## Stretch F — The cloud-native maturity axis

*After Activity 5*

If you completed Stretch C, add the **cloud-native maturity** axis from the template's Stretch section. Use the same L1–L3 scale and the same rule about citing what you actually built. The question: is your infrastructure defined as code and reproducible, or was it set up by hand once?

---

# Reference: what setup changed in your repo

Read this if you need it. You don't need it to complete the activities.

### Nothing is lost

- Your repo as it stood at the end of M07, including files you never committed, is saved in the `End of M07` commit, tagged `end-of-m07`. The tag exists only in your repo on the VM, not on Gitea. If you were working on a branch, that commit is on that branch. Today's starting point is on `main`.
- Your MLflow registry is untouched. `mlflow.db` and `mlruns/` are ignored by git, so replacing the repo's files left them in place.
- The starting point was pushed straight away because the runner builds and tests what is on Gitea, not what is in your folder.
- `requirements.txt` still matters: CI installs from it on the runner, a different machine from yours. The pins keep the two in step.

### New files today

| File | Used for |
| :-- | :-- |
| `src/data_validation.py` | **Activity 3**: the Pandera data-quality gate |
| `Data/smart_watch_telemetry_nullspike.csv`, `Data/smart_watch_telemetry_schemadrift.csv` | **Activity 3**: the two faulty batches |
| `dashboard/release_router.py` | **Activity 2**, rung 1: the release decision, made in the app |
| `deploy/nginx.conf` | **Activity 2**, rung 2: the release decision, made in the platform |
| `src/holdout.py` | The frozen holdout: the fixed held-back rows the promotion gate scores every model on |
| `export_model.py` | The CT step that packages the promoted version into `mlflow-dockerfile/model_dir` |
| `tests/test_promote_model.py` | Tests for the promotion gate |
| `mlflow-dockerfile/promotions.log` | The gate's record of every promote-or-refuse decision. CT adds to it. |
| `mlflow-dockerfile/model_dir/code/src/data_validation.py`, `.../holdout.py` | Copies of the two new modules, packaged inside the committed model |

Most other files are updated versions of M07's: the three workflows, the dashboard and coach, the training and gate scripts, `requirements.txt`, `pytest.ini`, some tests, and the committed `model_dir`.

---

# Before you finish: checklist

**Activity 0 and 1**

- [ ] Every check in 0.1–0.3 passes
- [ ] Diagnosis named, with what ruled out the other two, before any alias moved
- [ ] `/invocations` returns scores between 1 and 10
- [ ] Runbook §1: one row with a time and "How you knew"

**Activity 2**

- [ ] Stable and candidate running at once, with two recorded fingerprints
- [ ] One strategy demonstrated, not described
- [ ] `production` moved onto the `staging` version, and read back from the registry
- [ ] Rollback performed, checked and timed
- [ ] Runbook §2: strategy, rung, SLOs, alias moves, rollback path

**Activity 3**

- [ ] Gate passes the clean batch and fails both faulty batches locally
- [ ] Gate runs in `ct.yaml` before retraining
- [ ] One green CT run and one red at the data-quality step
- [ ] Runbook §3: both runs recorded

**In the workshop's last discussion**

- [ ] Three prompt faults named, each with its missing instruction (Activity 4, step 4.1)

**Activity 4, after the workshop**

- [ ] Repaired prompt states reader, decision, facts, structure and a limit
- [ ] Paragraph read aloud by someone else, who said back the decision
- [ ] Runbook §4 rows with owner and dependency; §5 has the prompt and paragraph
- [ ] Runbook committed and pushed

**Activity 5, after the workshop**

- [ ] Ledger Deploy row: rating, evidence from the workshop, one gap
- [ ] Ledger committed and pushed before Workshop 10.2

---

# Glossary

| Term | What it means |
| :-- | :-- |
| **Alias** | A named pointer, such as `production`, to one version of a registered model in MLflow. Servers read it when they start. |
| **Blue-green** | Two complete versions running at once. All traffic switches from one to the other, and switching back is the rollback. |
| **Canary** | A small, adjustable share of live requests goes to the new version, decided per request by the platform. |
| **Champion** | The alias marking the last version the team recorded as good. |
| **CT (Continuous Training)** | The workflow that checks incoming data, retrains, and promotes the new model only if it beats the live one. |
| **Dark launch** | The new version receives real requests and runs, but users only ever see the stable version's answer. |
| **Data-quality gate** | A check on an incoming batch that stops the pipeline before training if the batch breaks the rules. |
| **Drift** | Live input data that has moved away from what the model was trained on. |
| **Feature flag** | App code that decides, per user, which version they get. The same user always gets the same version. |
| **Fingerprint** | The score each version returns for the same probe reading. It tells you which version answered. |
| **Frozen holdout** | A fixed set of held-back rows that every model is scored on, so comparisons are fair. |
| **Promotion gate** | The CT step (`promote_model.py`) that promotes a retrain only if it beats the live model on the holdout. |
| **Reverse proxy** | A server in front of your versions that forwards each request to one of them. Here, nginx. |
| **Rung** | Where the release decision is made: rung 1 in the app, rung 2 in the platform. |
| **SLO** | Service level objective: a measurable level of service you commit to, such as "every score is between 1 and 10". |
