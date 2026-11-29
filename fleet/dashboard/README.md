# fleet/dashboard: the fleet dashboard and how it gets its data

The dashboard is a standalone web app that lives on shared storage, in `~/dashboard/fleet/`
(`HK_FLEET_PUBLISH`). It is not part of any other tool. It shows, per pipeline run (= per agent), the progress
along the four steps: embed training audio, embed bag of words, align, test on validation.

```
http://<dashboard-host>:8766/         (CVG network; the host is whichever workstation it was started on)

~/dashboard/fleet/
  server.py, run.sh    the app: a read-only web server for this folder (standard library only, port 8766)
  index.html           the page
  fleet.json           the snapshot the page shows
  STATUS.md            the same as text
  server.pid, server.log, host
```

**How it is populated.** No realtime: the app computes nothing and looks at no store. The orchestrator writes a
snapshot, the app serves whatever snapshot is there:

```
fleet publish          (or: fleet status --publish, fleet watch --every 600 --publish)
   scans every run in fleet/configs/ (stores, squeue, the run folders)
   -> replaces fleet.json, index.html and STATUS.md in the dashboard folder, atomically (the shared group)
```

The page re-reads `fleet.json` every two minutes, so a new snapshot appears without reloading and without
restarting the app. Its header says how old the snapshot is. To publish on a schedule without an orchestrator
session: `*/10 * * * * cd <checkout> && . fleet/scripts/env.sh && fleet publish >/dev/null 2>&1`.

**Running the app.**

```bash
cd ~/dashboard/fleet
./run.sh status          # is it running here, and how old is the snapshot
./run.sh start           # nohup; writes server.pid, server.log and the host name it runs on
./run.sh restart         # after server.py changed
./run.sh stop            # only the user who started it can stop it
```

`FLEET_DASH_PORT` changes the port (default 8766; the audio dashboard next door uses 8765 on atcremers115).
The source of the app and the page is this folder in the repo (`server.py`, `run.sh`, `index.html`);
`fleet publish` keeps the deployed copies equal to it, so edit here, publish, and `./run.sh restart` if
`server.py` changed. The page also opens straight from the folder (`index.html` carries its last snapshot).

The folder `~/dashboard/` also holds the audio pipeline's dashboard (its own `server.py`,
`static/`, run by its owner). The fleet dashboard does not touch it. Linking the two pages or merging them into one
app is a decision for the two owners.

## `fleet.json` (schema 1)

```jsonc
{
  "schema": 1,
  "generated": "2026-11-28T17:25:00+00:00",          // UTC; show its age: the data is not live
  "host": "atcremers120",
  "checkout": {"branch": "...", "head": "...", "behind_origin_main": 0},
  "steps": [{"key": "audio", "title": "1 Embed training audio"}, {"key": "text", "title": "2 Embed bag of words"},
            {"key": "align", "title": "3 Align 1 and 2"}, {"key": "validate", "title": "4 Test on validation"}],
  "summary": {"runs": 12, "done": 3, "running": 4, "todo": 4, "blocked": 1},
  "agents": [                                          // one per run config
    {
      "run": "zf_whole_birdmae_huge__zf_words_50_qwen3_8b",
      "config": "fleet/configs/<run>.yaml",
      "inputs": {"audio": {"datasets": ["zebra_finch"], "unit": "whole", "model": "birdmae_huge", "layer": "default"},
                 "text":  {"datasets": ["zebra_finch"], "unit": "words_50", "model": "qwen3_8b_mean", "layer": "default"},
                 "validation": ["zebra_finch_call_types", "meerkat_call_types"], "note": ""},
      "overall": "todo",                               // done | running | todo | blocked
      "percent": 25,                                   // mean of the four steps' done/total
      "agent": {"name": "...", "user": "a teammate", "host": "atcremers120", "since": "...", "heartbeat": "...",
                "silent_min": 3.2, "alive": true},     // null: no agent on the run
      "steps": [                                       // always the four steps, in order
        {"key": "audio", "title": "1 Embed training audio",
         "state": "done",                              // done | running | todo | waiting | blocked
         "done": 1, "total": 1,                        // audio/text: store entries; align: seeds; validate: benchmarks
         "detail": "",                                 // one line: why it is in this state (job ids, what is missing, who is needed)
         "items": [{"entry": "audio/zebra_finch/whole/birdmae_huge", "state": "done", "detail": ""}],
         "next": ["embed dolphinfree x birdmae_huge ..."]   // what the agent can do now, as text
        }
        // ... text, align, validate
      ],
      "blockers": [{"id": "1128-1822-62", "text": "...", "needs": "a teammate", "step": "text", "opened": "...", "by": "..."}],
      "events": [{"time": "...", "agent": "...", "kind": "log", "text": "...", "step": "align", "jobs": "2054001"}],  // last 8
      "notes": ["- 2026-11-28 18:22 <agent>: ..."],                                                                   // last 5
      "result": [{"benchmark": "...", "mode": "whole", "seeds": 5, "top1": 0.107, "top1_std": 0.012, "top5": 0.313,
                  "top5_std": 0.006, "chance_top1": 0.091, "chance_top5": 0.455, "control_top1": 0.089,
                  "control_top1_std": 0.041, "n_scored": 3433, "n_classes": 11, "in_fit_share": 1.0}],  // when step 4 is done
      "projection": "birdmae_huge.L32....",            // the stored alignment's name, once known
      "error": null,                                   // a broken run YAML
      "updated": "..."
    }
  ],
  "problems": [{"severity": "high" | "warn", "what": "...", "fix": "..."}],
  "slurm": {"a teammate:emb": {"R": 18, "PD": 22}},        // queue by user and job kind (emb, fin, ann, text, align, val)
  "claims": [{"resource": "text/qwen3_8b_mean", "run": "...", "agent": "...", "since": "..."}],
  "history": [{"time": "...", "runs": {"done": 3, "todo": 4}, "problems": 2}]      // one line per scan, last 300
}
```

Step states: `done` (outputs are in the store), `running` (a job is queued or running), `todo` (the agent can act
now), `waiting` (needs an earlier step), `blocked` (needs a person; `detail` says who). Fields are only added
within a schema number; a change of meaning bumps `schema`.

Where the numbers come from: each run's `fleet/runs/<run>/state.json` is rebuilt by the scan from the stores and
`squeue` (never from what an agent claims); `agent`, `blockers`, `events` and `notes` come from the run's folder.
