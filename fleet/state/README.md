# fleet/state: the tool's own working files

Written by `fleet` (never by hand), local to this checkout, not committed:

| File | What |
|---|---|
| `claims/<resource>.json` | a shared job one run is making (`fleet claim audio/<dataset>/<model> --run <run>`), so no other run submits it too; released with `fleet unclaim`, stale after 6 hours |
| `status.json`, `STATUS.md` | the last `fleet status` scan over all runs |
| `progress.jsonl` | one line of counts per scan (progress over time; goes into the dashboard snapshot) |

A run's own state is in `fleet/runs/<run>/` (PIPELINE.md, section 3). The copy for the dashboard is written by
`fleet publish` into `~/dashboard/fleet/`, where the dashboard app serves it (`fleet/dashboard/README.md`).

None of this is the truth about outputs: whether an embedding, an alignment or a benchmark score exists is read
from the shared stores on every scan (`fleet/NAMING.md`, "Is it finished?"). Deleting this folder loses nothing.
