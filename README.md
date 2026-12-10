# release-gate

[![GitHub Marketplace](https://img.shields.io/badge/GitHub%20Marketplace-Release%20Gate%20for%20Model%20Evals-blue?logo=github)](https://github.com/marketplace/actions/release-gate-for-model-evals)
[![ci](https://github.com/zuhalsicim/release-gate/actions/workflows/ci.yml/badge.svg)](https://github.com/zuhalsicim/release-gate/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**GitHub Action:** [GitHub Marketplace](https://github.com/marketplace/actions/release-gate-for-model-evals) · **Live demo:** [HF Space](https://huggingface.co/spaces/ZuhalSicim/release-gate) · **Project page & proof:** [zuhalsicimkaradavut.com/projects/release-gate](https://zuhalsicimkaradavut.com/projects/release-gate/) · **Author:** [Zuhal Karadavut (Zuhal Sicim · @zuhalsicim)](https://zuhalsicimkaradavut.com)

A zero-dependency CLI, composite **GitHub Action (`zuhalsicim/release-gate@v1`)**, and web app that answers one question for a model release:

**May this candidate replace the current release, and if not, why?**

![release-gate: Paired Statistical CI Gate (Ship / Hold / Cannot Tell)](assets/release_gate_decisions.png)

## GitHub Action (CI Gate in 1 Minute)

Drop this step into any pull-request workflow to gate model, prompt, or quantization changes using an exact two-sided sign test and paired Tango score intervals (outputs `ship`, `hold`, or `cannot tell` plus a `$GITHUB_STEP_SUMMARY` report):

```yaml
- name: Gate candidate model against baseline
  uses: zuhalsicim/release-gate@v1
  with:
    baseline-file: evals/baseline.jsonl
    candidate-file: evals/candidate.jsonl
    max-accuracy-loss-points: "1.0"
    min-speedup: "1.2"
    max-peak-memory-gb: "4.0"
    significance-level: "0.05"
```

Or run the zero-dependency CLI locally with Python 3.12+:

```bash
python -m release_gate.cli --data-dir data --candidate q4_k_m
```

On the real results of [sql-under-compression](https://github.com/zuhalsicim/sql-under-compression) it says hold for the 4-bit q4_k_m: it answers 33 fewer of 1,034 Spider questions than f16 (59 lost, 26 gained, p = 0.00045), more than the 1-point policy allows, although it is 2.6 times as fast. q8_0 ships. q5_k_m gets "cannot tell": no loss is shown, but a 1-point loss could hide in that run.
The paired numbers are in [`data/`](data/), the tests in [`tests/`](tests/) check them against the benchmark, and CI starts the app with `docker compose` on every push and asks it for the q4_k_m decision.

It reads benchmark result files, compares a candidate with the current release question by question, applies a release policy, and answers "ship", "hold" or "cannot tell" with its reasons in plain sentences. It keeps a release history with promote and rollback.

The data is real. It comes from [sql-under-compression](https://github.com/zuhalsicim/sql-under-compression), a benchmark of one language model (Qwen2.5-Coder-1.5B-Instruct) at four precisions: `f16`, `q8_0`, `q5_k_m` and `q4_k_m`. That benchmark measures the model. This app turns the measurements into a release decision. See [`data/PROVENANCE.md`](data/PROVENANCE.md).

## Quick start

With Docker, from a clean clone:

```
git clone https://github.com/zuhalsicim/release-gate.git
cd release-gate
docker compose up --build
```

On a fresh GitHub runner the build and start take about 25 seconds. Open <http://localhost:8000>. The page shows the current release (f16), the three candidates and the gate's decision for each. In a second terminal:

```
curl -s localhost:8000/readyz
curl -s -X POST localhost:8000/api/gate -H 'content-type: application/json' \
  -d '{"candidate":"q4_k_m","policy":{"max_accuracy_loss_points":1,"min_speedup":1.2,"max_peak_memory_gb":4,"significance_level":0.05}}'
```

The first says `{"status":"ready","problems":[]}`, the second `"decision":"hold"` with one reason per check. Ctrl+C stops the app; the release history stays in a Docker volume for the next start. `pytest` runs the tests (see [Tests](#tests)).

## The three decisions

Each candidate passes three checks against the current release: accuracy, speed and memory. The overall decision is the worst of the three ("hold" before "cannot tell" before "ship").

The accuracy check is the one that needs care. The benchmark asked all 1034 questions of the Spider development set to every precision. For each question we know whether the current release and the candidate answered it correctly. Only the questions where they differ say anything about a difference: "lost" (current right, candidate wrong) and "gained" (the reverse). The exact two-sided sign test says how likely a split this uneven would be if both versions were equally good.

- **hold**: the test shows a loss (p below the significance level), and the loss is larger than the policy allows.
- **cannot tell**: no loss is shown, but the run could not have shown a loss of the allowed size either. With the number of questions that differ, the smallest net loss the test would call significant is larger than the allowed loss. A loss of the allowed size could hide in this run.
- **ship**: everything else. Either no loss is shown and the run was fine enough to show one of the allowed size, or a loss is shown that stays within the allowance, or so few questions differ that even losing all of them would stay within the allowance.

Speed and memory are single measurements without an interval, so they only give "ship" or "hold".

### The real example

Current release `f16`. Policy: at most 1 point of accuracy loss, at least 1.2 times the speed, at most 4 GB of peak memory, significance level 0.05.

| Candidate | Correct of 1034 | Lost / gained | p | Smallest net loss the run could see | Decision |
|---|---|---|---|---|---|
| q8_0 | 646 | 6 / 5 | 1.000 | 9 questions (0.9 points) | **ship** |
| q5_k_m | 653 | 14 / 20 | 0.392 | 14 questions (1.4 points) | **cannot tell** |
| q4_k_m | 614 | 59 / 26 | 0.00045 | 21 questions (2.0 points) | **hold** |

(`f16` itself answered 647 correctly.)

- **q4_k_m: hold.** It answers 33 fewer questions correctly (3.2 points). Fair coin tosses split 59 to 26 or more unevenly with p = 0.00045. The loss is shown, and it is more than the 1 point allowed. It is 2.6 times as fast as f16; the gate still holds it.
- **q8_0: ship.** No loss is shown (6 lost, 5 gained). With 11 differing questions, a net loss of 9 questions (0.9 points) would already have been significant, within the 1-point threshold (paired 95 % score upper bound: 0.8 points).
- **q5_k_m: cannot tell.** No loss is shown either; it even gained more than it lost. But with 34 differing questions, the test needs a net loss of 14 questions (1.4 points) before it can call a loss significant. A loss of 1 point could hide in this run. Under a 1.5-point policy the gate says "ship".

This is the point of the three-way answer: "no loss seen" is not the same as "no loss". The benchmark's own history shows why. A first run with 200 questions saw no significant loss for q4_k_m at all; the run with 1034 questions shows 3.2 points.

### An additional non-inferiority decision

Ship, hold and cannot tell stay as they are, and the exit code follows only those three. Beside them, two exact one-sided tests on the paired disagreements (the questions the two versions answered differently) return a separate decision: **non-inferior**, **inferior** or **inconclusive**. One test asks whether the true loss is at least the allowance, and the other asks whether it is at most the allowance. Rejecting the first gives non-inferior, rejecting the second gives inferior, and when neither is rejected the result is inconclusive. Both tests assume that paired disagreements are independent with the same loss probability. Correlated or repeated questions break that assumption, leaving the non-inferiority result uncalibrated while ship, hold, cannot tell and the exit code stay unaffected.

On the committed results, with the 1-point policy, that additional decision is non-inferior for q8_0, non-inferior for q5_k_m, and inferior for q4_k_m. q5_k_m is "cannot tell" and "non-inferior" together. "Cannot tell" means the sign test could not have detected a 1-point loss. "Non-inferior" means the one-sided test rejects a true loss of 1 point or more, using the observed gain. A shown loss of 0.8 points can still be "ship" and "inconclusive" together: on 1,000 questions, 8 losses and no gains are significant and inside a 1-point allowance, and the exact tests still do not show that the true loss is below 1 point.

The page keeps showing ship, hold or cannot tell. The additional decision is in the API answer (`non_inferiority`) and in the command-line report. It is not a regulatory non-inferiority claim. The margin and the level are the release policy, not a pre-registered analysis.

## Architecture

```text
the React page, curl, Docker's health check, Prometheus
  -> ObservabilityMiddleware      request id, one JSON log line, metrics, the 500 for a bug
  -> api.py                       routes, validation, error answers
       -> compare.py, gate.py,    the decision: plain functions, no I/O
          stats.py
       -> releases.py             the release history: a lock, a temporary file, one replace
            -> state/releases.json (a Docker volume)
       <- data.py                 the eight result files, read and checked once at start
  -> frontend/dist                the built page, served as static files
```

One process. At start it reads the eight result files, checks that they add up, and keeps them in memory; it calls nothing over the network after that. The decision is plain functions over those numbers. The only thing it writes is the release history: one JSON file, written under a lock to a temporary file that then replaces the old one. The API also serves the built page from `frontend/dist`, so page and API share one origin.

## Run it without Docker

Python 3.12 and Node 24:

```
python -m venv .venv
.venv/bin/pip install -r requirements-dev.txt        # on Windows: .venv\Scripts\pip
cd frontend && npm ci && npm run build && cd ..
.venv/bin/python -m release_gate
```

It listens on <http://127.0.0.1:8000>. For frontend work, run the API as above and `npm run dev` in `frontend/`; Vite forwards `/api` to port 8000.

## Command line and GitHub Action

`python -m release_gate.cli` runs the same paired sign-test and Tango score-interval gate without FastAPI or uvicorn (Python 3.12 standard library only). Exit codes: `0` for `ship`, `1` for `hold` or bad input, `2` for `cannot tell` (`0` with `--allow-cannot-tell`).

On the committed benchmark folder, or on any two JSON / JSONL per-question files:

```bash
python -m release_gate.cli --data-dir data --candidate q4_k_m
python -m release_gate.cli --baseline-file base.jsonl --candidate-file cand.jsonl --max-accuracy-loss-points 1.0
```

In GitHub Actions, `action.yml` runs directly on the runner's Python, exposes `decision`, `lost`, `gained`, `net-loss-points`, `p-value`, `loss-ci-low-points`, `loss-ci-high-points` and `non-inferiority`, and appends the Markdown report to `$GITHUB_STEP_SUMMARY`:

```yaml
- uses: zuhalsicim/release-gate@v1
  with:
    baseline-file: results/f16.json
    candidate-file: results/q4_k_m.json
    max-accuracy-loss-points: "1.0"
```

## Configuration

All optional, all environment variables.

| Variable | Default | What it sets |
|---|---|---|
| `RELEASE_GATE_DATA` | `data/` | The folder with the result files. |
| `RELEASE_GATE_STATE` | `state/releases.json`; in the image `/app/state/releases.json` | The release history. Its folder is created if it is missing. |
| `RELEASE_GATE_STATIC` | `frontend/dist` | The built page. If the folder does not exist, the API runs alone. |
| `RELEASE_GATE_HOST` | `127.0.0.1`; in the image `0.0.0.0` | The address to listen on. The port is 8000. |

The first release is `f16`. The fixed values (5 s to shut down, the disk space readiness asks for) and their reasons are in [DECISIONS.md](DECISIONS.md).

## The API

| Route | What it does |
|---|---|
| `GET /api/candidates` | Every variant: file size, peak memory, tokens per second, correct / total, accuracy with its Wilson 95 % interval. |
| `GET /api/compare?baseline=&candidate=&level=0.05` | The paired comparison: lost, gained, sign test p, the smallest net loss the run could have seen at `level`, and every lost question with both SQL answers. |
| `POST /api/gate` | Body: `candidate`, optional `baseline` (default: the current release) and `policy` (`max_accuracy_loss_points`, `min_speedup`, `max_peak_memory_gb`, `significance_level`). Answer: the decision, one reason per check, and `non_inferiority` (`non-inferior`, `inferior` or `inconclusive`). The additional label does not change `decision`. |
| `GET /api/releases` | The current release, the previous one, and the whole history, newest first. |
| `POST /api/releases/promote` | Body: `variant`, `policy`, optional `override_reason`. Runs the gate against the current release. Refuses (409) anything but "ship" without an override reason; records the decision, the reasons and the override. |
| `POST /api/releases/rollback` | Returns to the previous release; refuses (409) if there is none. |
| `GET /healthz` | Liveness: the process answers. Also the number of variants and the current release. |
| `GET /readyz` | Readiness: 200 when a promotion would work now; 503 with the problems when the history cannot be read, its folder is not writable, or the disk has no room for the next write. |
| `GET /metrics` | Request count and total latency per method, route and status, in the Prometheus text format. |

Errors answer with `{"detail": "..."}` in plain words: 404 for an unknown variant, 400 for the same variant twice, 409 for a refused promotion or rollback, 422 for a malformed policy or query, 503 when the release history cannot be read or saved, 500 for a bug.

Every response has an `X-Request-ID` header. A request that brings its own id (1 to 128 letters, digits or `. _ : -`) keeps it, so a proxy or another service can follow one request through its own log and this one.

## Logs

Every line the app and uvicorn write to standard output is one JSON object, and so is a warning from any other library. A request writes one line, and every line written while a request is handled carries its id. Here is one, spread over several lines to fit the page:

```json
{"time": "2026-11-30T04:28:26.806+00:00", "level": "INFO",
 "logger": "release_gate.requests", "event": "request",
 "request_id": "710f416b67d44d568e93e5d7cde09e32",
 "method": "POST", "path": "/api/gate", "route": "/api/gate", "status": 200, "ms": 1.69}
```

Errors are `"level": "ERROR"` lines with what is needed to find the cause: the file for a failed start, the history file for a storage error, the route and the traceback for a bug. This one is from CI, which starts the image once with `RELEASE_GATE_DATA=/nowhere`:

```json
{"time": "2026-11-30T04:34:12.171+00:00", "level": "ERROR",
 "logger": "release_gate.api", "event": "startup failed",
 "error": "missing result file: /nowhere/results/f16.json",
 "data_dir": "/nowhere", "state_file": "/app/state/releases.json"}
```

## Failure modes

| What goes wrong | What the app does | What the log says |
|---|---|---|
| Bad input: an unknown variant, the same variant twice, a malformed policy, a body that is not JSON | 404, 400 or 422, with the reason in `detail`, for example `policy.min_speedup: Input should be greater than 0`. Nothing changes. | The request line with its status. |
| A promotion the gate does not ship, without an override reason; a rollback with no previous release | 409 with the reason. Nothing changes. | The request line. |
| A result file is missing, is not JSON, lacks a field or does not add up. The app loads no model file; these files are its model data. | It does not start: exit code 1. `docker compose up` shows the container exit, and the health check never passes. | One ERROR line `startup failed` with the file, `data_dir` and `state_file`. |
| The release history cannot be read: not JSON, not shaped like a history, no permission, or deleted while the app runs | At start it does not start, as above. (A history that is missing at start is a first start: the app writes a new one with f16.) While running: 503 from `/healthz`, `/readyz` and every route that needs the history. `/api/candidates` and `/api/compare` keep answering. | ERROR `release history unavailable` with the reason, `state_file` and the request id; `/readyz` gives the reason in its answer instead. |
| The disk fills up | `/readyz` turns 503 once less than the history's size plus 64 KiB is free, before a write fails. If a write fails anyway: 503 `the release history cannot be saved: No space left on device; nothing was changed`. The half-written temporary file is removed, and the old history is untouched. | ERROR `release history unavailable` with the request id. |
| The process dies in the middle of a write | The history is the old file or the new one, never half of each: the write goes to a temporary file that replaces the old one in one step. | Nothing; the process is gone. |
| A dependency is down | The app calls nothing over the network, and the result files are inside the image. The page depends on the API: when the API is down it says "Could not load the data" with the browser's reason, and a failed promotion or rollback shows the reason next to its button. Nothing retries on its own. | Nothing reaches the API, so nothing. |
| A bug: an exception nobody expected | 500 `{"detail": "internal error; the log has the details under request id ..."}`. No traceback reaches the client. | ERROR `unhandled error` with the route, the request id and the traceback. |
| SIGTERM: `docker compose stop`, Ctrl+C, Kubernetes | It stops taking connections, lets requests in flight finish for up to 5 s, and the container exits with code 0. | `Shutting down`, then `Application shutdown complete.` |

The tests cover the first five rows and the bug; the `compose` job in CI covers the missing data, the shutdown and the restart.

## Tests

Run `pytest` and, in `frontend/`, `npm test`, `npm run typecheck` and `npm run lint`. GitHub Actions runs all of it on every push, plus the hooks in `.pre-commit-config.yaml` (ruff, typos, actionlint, zizmor, hadolint, gitleaks); CodeQL and pip-audit run on pull requests and on `main`.

- **Statistics** (`tests/test_stats.py`): 59 lost and 26 gained give p = 0.00045; equal counts give 1; zero differing questions give 1 and "nothing can be seen"; the smallest detectable split equals the benchmark's README for 11, 34 and 85 differing questions; for every count from 6 to 119 the returned split is exactly the border of significance. The additional non-inferiority decision is checked on small fixed tables, including 8 losses out of 8 at a zero margin, and on the published counts 6/5, 14/20 and 59/26.
- **Gate** (`tests/test_gate.py`): every branch of the decision on made-up variants. The committed files stay q8_0 ship, q5_k_m cannot tell and q4_k_m hold, and the additional decision on those files is non-inferior, non-inferior and inferior. A shown loss of 0.8 points on a made-up run of 1,000 questions still ships and is inconclusive.
- **API** (`tests/test_api.py`): every route with the real data, including every error answer. The served numbers equal the benchmark's README table (647, 646, 653 and 614 of 1034; lost / gained 6 / 5, 14 / 20, 59 / 26; file size, memory and speed as rounded there). Promote with and without override, rollback, history after a restart, metrics. Readiness, a full disk (the write fails as the operating system fails it, and nothing changes), a folder that is not writable, an unreadable history at start and while running.
- **Result files** (`tests/test_data.py`): a missing file, a file that is not JSON, a missing field, a file of the wrong shape, answers that do not add up; each error names the file.
- **Logs** (`tests/test_observability.py`): every line parses as JSON; the request id comes back, a caller's id is kept and a malformed one replaced; an exception in a route is a 500 with the id and an ERROR line with the traceback; uvicorn's lines and other libraries' warnings are JSON too.
- **Start** (`tests/test_main.py`): what `python -m release_gate` hands to uvicorn, and that missing data ends the start with exit code 1 and one line.
- **Frontend** (Vitest and Testing Library): the decision badge for all three outcomes, the promote flow with and without override (including an empty reason and the keyboard), the lost-questions view, and the whole page against a fake API.
- **The image** (job `compose` in `.github/workflows/ci.yml`): `docker compose up --build --wait` on a clean checkout, then health, readiness, the page, the q4_k_m decision, the request id and JSON logs; a promotion, a stop with exit code 0, a start that still has the promotion, and a start without data that exits with code 1.

Not tested: the page in a real browser by an automated test, screen readers, several processes writing the same history file, load, a disk that is really full (the tests raise the error the operating system would).

## Limits

- **One model, one dataset.** Four precisions of one small model on the 1034 questions of the Spider development set. The gate's logic is general; these numbers are not.
- **The data is a copy.** The files in `data/` are copies of another repository's result files. Size, memory and speed come from a 200-question run on one shared 2-CPU machine; accuracy from a run with all 1034 questions. See [`data/PROVENANCE.md`](data/PROVENANCE.md) and the benchmark's own limits.
- **Ship, hold and cannot tell compare the observed loss with the allowance.** That rule is not a formal non-inferiority test: a shown loss of 0.8 points under a 1-point policy is "ship", although the true loss could be somewhat larger. "Smallest net loss the run could see" takes the number of differing questions as observed. An additional decision runs two exact one-sided tests on the paired disagreements and returns "non-inferior", "inferior" or "inconclusive". It does not change ship, hold or cannot tell. It is still not a regulatory non-inferiority claim.
- **Speed and memory have no interval.** They are one measurement each; the gate treats them as exact.
- **A JSON file is the store.** One process, one file, a lock and an atomic replace. Not for several instances.
- **No authentication.** Anyone who can reach the app can promote and roll back. That is why it listens on localhost unless told otherwise, and why the compose file publishes the port on 127.0.0.1 only. The history records the gate decision and the override reason, not a person.
- **Readiness is a snapshot.** The disk can fill between two checks; the write then fails with 503 as described above. `/healthz` reads the history too, because it reports the current release, so an unreadable history fails liveness as well as readiness.

## Files

| File | What it does |
|---|---|
| `release_gate/stats.py` | Wilson interval, exact sign test, Tango interval, smallest split the test can see, and the additional exact non-inferiority decision. |
| `release_gate/data.py` | Reads the result files and checks that they agree with themselves. |
| `release_gate/compare.py` | Pairs two variants question by question. |
| `release_gate/gate.py` | The policy, the three decisions, and the additional non-inferiority decision. |
| `release_gate/releases.py` | The release history in a JSON file, and whether the next write would work. |
| `release_gate/observability.py` | JSON log lines, the request id, metrics and the answer to an unexpected error. |
| `release_gate/api.py` | The routes, error answers and the static frontend. |
| `release_gate/__main__.py` | `python -m release_gate`: starts uvicorn, ends a failed start with exit code 1. |
| `release_gate/cli.py`, `action.yml` | Command-line gate and composite GitHub Action on per-question JSON / JSONL files. |
| `frontend/src/types.ts`, `frontend/src/api.ts` | The types of every API answer and the typed client. |
| `frontend/src/App.tsx`, `frontend/src/components/` | The page. |
| `scripts/copy_data.py` | Copies the result files from the benchmark repository again. |

How to work on it: [CONTRIBUTING.md](CONTRIBUTING.md). Why each tool, setting and limit is what it is: [DECISIONS.md](DECISIONS.md).

## Formal verification (Lean 4)

The core decision invariants of this gating model (never returning `ship` on tiny samples or zero discordant pairs, monotonicity under additional regressions, and exact McNemar binomial symmetry) are machine-checked constructively in [`Finitum/Epistemology.lean`](https://github.com/Scientia-finita/proofs/blob/main/Finitum/Epistemology.lean) (0 `sorry`, 0 `Classical.choice`).

## Current focus

My recent work focuses on numerical reliability for scientific machine learning ([`sciml-precision-audit`](https://github.com/zuhalsicim/sciml-precision-audit)) and formal SQL verification in Lean 4 ([`sql-rewrite-scorecard`](https://github.com/zuhalsicim/sql-rewrite-scorecard)). Full write-ups are at [zuhalsicimkaradavut.com](https://zuhalsicimkaradavut.com).

## License

Code: Apache-2.0, see [`LICENSE`](LICENSE). The result files in `data/` come from [sql-under-compression](https://github.com/zuhalsicim/sql-under-compression) (model outputs evaluated on Spider, Yu et al. 2018, CC BY-SA 4.0; no Spider questions or reference SQL are included).

## Related Verification & Scientific Computing Suites

- **Formal Verification (Lean 4 & Safe Rust):** [prob-consistency-guard](https://github.com/zuhalsicim/prob-consistency-guard) · [sql-rewrite-scorecard](https://github.com/zuhalsicim/sql-rewrite-scorecard) ([Interactive SQL 3VL Lab](https://zuhalsicimkaradavut.com/sql-null/)) · [clawvm-lean4-audit](https://github.com/zuhalsicim/clawvm-lean4-audit) · [when-tests-pass](https://github.com/zuhalsicim/when-tests-pass) ([Interactive WASM Mysteries](https://zuhalsicimkaradavut.com/when-tests-pass/)) · [Scientia Finita](https://scientia-finita.github.io)
- **Numerical Reliability & Physics Simulation:** [tunnel-taught](https://github.com/zuhalsicim/tunnel-taught) ([WebGPU Wind Tunnel](https://zuhalsicimkaradavut.com/tunnel-taught/)) · [sciml-precision-audit](https://github.com/zuhalsicim/sciml-precision-audit) · [mixed-precision-stencils](https://github.com/zuhalsicim/mixed-precision-stencils) ([Float32 Microscope](https://zuhalsicimkaradavut.com/float32/)) · [cooling-surrogate](https://github.com/zuhalsicim/cooling-surrogate) · [dynamics-release-gate](https://github.com/zuhalsicim/dynamics-release-gate)
- **Inverse Problems, CompBio & Scientific Imaging:** [differentiable-optics](https://github.com/zuhalsicim/differentiable-optics) · [sparse-tomography-lab](https://github.com/zuhalsicim/sparse-tomography-lab) · [inverse-uq-bench](https://github.com/zuhalsicim/inverse-uq-bench) · [geo-med-vision](https://github.com/zuhalsicim/geo-med-vision) · [esm2-precision-audit](https://github.com/zuhalsicim/esm2-precision-audit)
- **Database Security & Production Verification Gates:** [tenant-guard](https://github.com/zuhalsicim/tenant-guard) · [sim-tools-mcp](https://github.com/zuhalsicim/sim-tools-mcp) · [release-gate](https://github.com/zuhalsicim/release-gate) · [resumable-eval](https://github.com/zuhalsicim/resumable-eval) · [how-many-questions](https://github.com/zuhalsicim/how-many-questions)
