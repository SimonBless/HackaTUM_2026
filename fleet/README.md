# fleet/

Running the pipeline with a fleet of agents. **One YAML = one pipeline run = one agent = one folder.**

```
fleet/configs/<run>.yaml     what to run: audio (dataset, window, model), text (bag of words, model), validation benchmarks
fleet/runs/<run>/            that run's state: state.json, log.jsonl, NOTES.md, align.yaml, sbatch/, logs/, RESULT.md
```

An agent takes one run through the four steps and records everything in the run's folder. If the agent dies, a new
one is started on the same run and continues: what is done is read from the shared stores, what was tried is in
the folder. One orchestrator session starts the agents, watches all runs and repairs what breaks. The pipeline is
not an automatic program (every step submits Slurm jobs that must be followed and sometimes fixed), which is why
each run has an agent.

1. Embed the training audio. 2. Embed the bag of words. 3. Align 1 and 2. 4. Test on validation.

Validation uses its own recordings and class names; they are **not** meant to match the training audio or the bag
of words. That is the out-of-distribution test the stage was built for (PIPELINE.md, section 1; AGENTS.md D7).

| File | What |
|---|---|
| [`PIPELINE.md`](PIPELINE.md) | **The one file an agent reads**: the four steps, commands, done criteria, failures and fixes |
| [`configs/README.md`](configs/README.md) | The run YAML format; every `*.yaml` there is a run |
| [`roles/runner.md`](roles/runner.md), [`roles/orchestrator.md`](roles/orchestrator.md) | Brief of a run agent; brief of the orchestrator |
| [`scripts/fleet.py`](scripts/fleet.py) | The `fleet` command: `run`, `take`, `log`, `note`, `block`, `claim`, `status`, `doctor`, `publish`, `watch` |
| [`scripts/env.sh`](scripts/env.sh), [`scripts/preflight.sh`](scripts/preflight.sh) | The one environment (paths, Hugging Face cache, envs, umask); the check that a shell can run the pipeline |
| [`scripts/launch.sh`](scripts/launch.sh) | Start an agent on a run in tmux |
| [`clusters/atcremers.md`](clusters/atcremers.md), [`clusters/mcml.md`](clusters/mcml.md) | How to run jobs on each cluster (practice on top of AGENTS.md D2) |
| [`dashboard/`](dashboard/README.md) | The dashboard app (`~/dashboard/fleet/`, http://<dashboard-host>:8766/) and the snapshot `fleet publish` writes for it: per agent, progress along the four steps |
| [`NAMING.md`](NAMING.md) | Names, store paths, "is it finished?" markers, job names, envs |
| [`PLAN.md`](PLAN.md) | What must be unblocked before the fleet can run everything; open decisions |
| [`reports/`](reports/) | Fleet-level reports; the storage audit of 2026-11-28 |
| `state/` | Fleet-wide working files written by the tool: shared-job claims, the last status, progress history |

Claude Code agents also get three project skills that point here: `hk-fleet`, `hk-atcremers`, `hk-mcml`
(`.claude/skills/`). Other agents read the same files.

## Define runs

Add one YAML per run to `configs/` ([format](configs/README.md)):

```yaml
audio: {dataset: zebra_finch, window: whole, model: birdmae_huge, layer: default}
text:  {dataset: zebra_finch, list: words_50, model: qwen3_8b_mean, layer: default}
validation: [zebra_finch_call_types, meerkat_call_types, egyptian_fruit_bat_context, dolphinfree_behaviour]
```

`fleet run <run>` shows at once where it would stand (most audio is already embedded) and what is missing.

## Run the fleet

```bash
source fleet/scripts/env.sh
fleet/scripts/preflight.sh --fetch --mcml     # fix every FAIL first; read the WARNs
fleet status                                  # all runs
fleet/scripts/launch.sh <run>                 # an agent on one run (tmux), or
fleet/scripts/launch.sh --all                 # on every run that can move and has no agent
```

or the orchestrator session spawns one sub-agent per run with the prompt in `roles/orchestrator.md`. All agents
submit under the account that started them and share its Slurm limits, so more agents do not mean more GPUs.

## Watch

```bash
fleet status              # per run: the four steps (✓ … → · ✗), progress, agent, last heard, where it stands; results
fleet doctor              # only the problems, each with its fix; exit 1 if one needs a person
fleet watch --every 600 --publish             # the scan in a loop, publishing the dashboard snapshot each time
fleet run <run>           # one run in full, with the next commands (what its agent sees)
tail -f fleet/runs/<run>/log.jsonl; cat fleet/runs/<run>/NOTES.md      # what its agent did and wrote down
```

Progress is read from local files (the run folders, the shared stores, `squeue`) and from what agents report; no
service has to run for the fleet itself. `fleet publish` writes the snapshot that the dashboard app shows
([`dashboard/`](dashboard/README.md)).

What `fleet doctor` flags: open blockers; a run whose agent is silent for 30 minutes; a run that can move but has
no agent; store entries that are blocked and by what; your Slurm jobs that failed in the last 2 hours; shared-job
claims older than 6 hours; a checkout behind `origin/main`; a broken run YAML.

## Fix

| Situation | Fix |
|---|---|
| Agent silent or gone | Start a new agent on the same run (`launch.sh <run>`; it does `fleet take`, `--force` if the old name is still fresh but the session is provably gone). It continues from `fleet/runs/<run>/`; submitted jobs keep running and are found in the queue |
| Run blocked | `fleet run <run>` shows the blocker and who is needed. Resolve it, `fleet unblock <run> <id> --note "…"`, make sure the run has an agent |
| A step is `blocked` by a store (read-only folder, missing webdataset, missing benchmark file) | The detail names the owner; the commands for the known ones are in `reports/2026-11-28_storage-audit.md` |
| The same job failed twice | Stop resubmitting. Log in `fleet/runs/<run>/logs/`, cause in PIPELINE.md (the step's table, section 9) |
| Two runs wait for each other's shared job | `cat fleet/state/claims/*.json`: the run holding the claim makes it. No job in the queue and the claim is stale → `fleet unclaim <resource>` |
| CPU alignment jobs starve behind audio parts | Lower the audio feeder's `MAX_QUEUED` and restart it (`clusters/atcremers.md`) |
| A run's YAML was wrong | Do not edit it after the run started. Move it away, add the corrected one under a new name |
| The folder `fleet/runs/<run>/` is lost | Nothing is lost but the log and notes: `fleet run <run>` rebuilds the state from the stores |

What agents may never do alone (`--overwrite`, cancel running jobs, change a plan, a YAML or another stage's code,
commit or push) is in `roles/runner.md`; those go through the orchestrator and the person who owns the fleet.

## Stop

Agents: ask each to `fleet note` where it stands and `fleet release <run>`, then end its session
(`tmux kill-session -t hk-<run>`). Submitted Slurm jobs keep running and finish on their own; the next agent on the
run picks them up. To stop the work as well, `scancel` the jobs you no longer want (yours only).
