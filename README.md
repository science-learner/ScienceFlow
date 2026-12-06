# ScienceFlow Experiment Traces: MLE-bench Lite (12h Budget)

Raw execution traces of **ScienceFlow** on MLE-bench Lite: 22 tasks x 3 seeds
= 66 runs, each given a **12-hour wall-clock budget** on NVIDIA RTX 4090 GPUs.
The budget is an upper bound, not a target: runs terminate early once a final
submission is validated, so easy tasks finish in tens of minutes while hard
ones (e.g. dog-breed, siim, jigsaw) use nearly the full 12 hours.

Backbone: the official DeepSeek API model **`deepseek-flash`** (serving
**DeepSeek-V4.1-Flash-1017** at the time of the experiments). The model name
in the traces is the real API model ID, not an anonymized placeholder.

## Directory layout

```
iclr/
└── seed_{0,1,2}/<task>/          # replication index 0/1/2, 22 tasks each
    ├── events.jsonl              # key framework events (see below)
    ├── w00/traj_interaction/traj_interaction.log   # trajectory of worker 0
    └── w01/traj_interaction/traj_interaction.log   # trajectory of worker 1
```

ScienceFlow runs **two parallel search workers** per task (`w00`, `w01`).
`traj_interaction.log` records the worker's full conversation in chronological
order: system/user prompts, assistant messages (including reasoning), tool
calls and tool results.

## Event filtering

`events.jsonl` is a **key-event subset** of the raw event stream: stage
transitions and commits, ESTRA decisions, validation metrics
(`evaluator_metric_event`), candidate archiving, submission and worker
lifecycle events. High-frequency monitoring records (GPU sampling, heartbeats,
resource bookkeeping) are filtered out for readability; the complete
unfiltered streams are archived and available upon request.

## Scores

`results_summary.csv` lists the **official MLE-bench private-evaluation
results**, one row per run (66 rows): task, seed index, medal, medal flag,
final private-test score, metric direction, charged runtime hours,
time-to-first-medal, total API cost, and allocated GPU/CPU budget hours.
Aggregate results:

| Seed | Runs | Gold / Silver / Bronze | Medal rate | Runtime h (total / avg) | API cost $ (total / avg) |
|------|------|------------------------|------------|--------------------------|---------------------------|
| 0    | 22   | 6 / 6 / 5              | 77.3%      | 76.1 / 3.46              | 10.39 / 0.47              |
| 1    | 22   | 8 / 5 / 5              | 81.8%      | 81.4 / 3.70              | 12.31 / 0.56              |
| 2    | 22   | 8 / 5 / 3              | 72.7%      | 84.7 / 3.85              | 13.97 / 0.63              |
| **All** | **66** | **22 / 16 / 13**   | **77.3%**  | **242.3 / 3.67**         | **36.67 / 0.56**          |

Medal rate follows MLE-bench convention; raw scores are not averaged across
tasks (different metric directions and scales) — per-run scores are in the
CSV. Per-run token usage is not included: end-of-run token summaries survive
the event filtering for only a subset of runs, so the billed API cost above
serves as the cost measure.

## Anonymization

For public release, server paths were replaced with neutral placeholders
(`/scienceflow/runs/...`, `/home/<USER>/...`, `<host-path:...>`) and API
credentials were redacted (`[REDACTED_CREDENTIAL]`). These edits do not affect
the conversational or experimental content of the traces.
