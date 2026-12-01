# MARBLE — Monitored Analyze-Refine Budgeted Loop Engine

MARBLE runs **unattended, budgeted automated research on white-box benchmarks**: you give it a benchmark
(baseline code + an evaluator you can read + a metric) and a budget, and it keeps improving the code with
Claude Code worker agents — analyse, plan one change, implement, evaluate in a clean room, reflect — until
the budget, the clock or progress runs out. Then it tells you what it found, how, and why.

It builds on *MARS: Modular Agent with Reflective Search* (arXiv 2602.02660) and adds what unattended runs
need: an Inspector against stuck jobs and dead loops, a supervisor, integrity guards against gaming the
evaluator, and a lesson pool where lessons have to earn trust.

| Example run (4× A10G box) | Baseline → best | Cost | Time |
|---|---|---|---|
| AlgoTune `ode_brusselator` | 1.0× → **800×** (confirmed on the full test set) | $1.04 | 20 min |
| AlgoTune `pagerank` | 1.0× → **41.6×** quick / 35.3× full | $0.53 | 7 min |
| KernelBench MinGPT GELU | 1.0× → **8.3×** (fused CUDA kernel, ~75% of DRAM bandwidth) | $0.41 | 12 min |
| KernelBench LayerNorm | 1.0× → **4.9×** | $1.07 | 22 min |
| karpathy/autoresearch | val_bpb 1.326 → **1.179** | $0.45 | 70 min |

Speedups are measured by MARBLE's harness for each benchmark (see `benchmarks/README.md`); they are not
leaderboard numbers until checked with the benchmark's official evaluator.

## How it works

- **Benchmark contract** (`benchmark.yaml`): editable files, protected files (SHA-256 checked before and
  after every eval), eval modes (`quick` for the loop, `full` to confirm new bests), score + direction,
  correctness gate, noise. Adapters: toy CPU benchmarks, KernelBench, AlgoTune, karpathy/autoresearch.
- **Search**: greedy by default (improve the best candidate), and before stopping on a plateau at least 3
  genuinely different approach families are drafted. Opt-in: `exploit` (greedy + plateau-triggered branches)
  and budget-aware MCTS (`G · (t/L)^w`, Thompson sampling over families) for long runs. The default is chosen
  from our ablations (greedy ≥ MCTS at ~20 iterations) and a literature review: docs/literature-search-policy.md.
- **Patrol** (`marble patrol`): watches every run, experiment driver and leftover process from the outside;
  kills stalled controllers, restarts orphaned runs and dead drivers, and exits (waking the Claude Code session)
  when everything is finished or a human is needed. Worker agents may not start detached processes, and
  whatever they leave running is killed (lessons from stall-incident-report.md).
- **Faithful workspaces and loud setup failures**: the run repo is a byte-exact copy of the benchmark snapshot
  (ignore rules and `.gitattributes` cannot drop or rewrite files; `bench init/validate` check the round trip);
  repeated integrity failures on files no agent touched stop the run as a configuration error, reports say
  "not a search result", and the launching Claude Code session is woken when a task ends or needs a human.
- **Unit prices** (`marble prices discover`, `/marble init`): token prices per model fitted from Claude Code's
  own per-call accounting, the cloud instance and its list price, and measured $/iteration per benchmark;
  discounts and whether machine time counts are asked, never guessed. Plans, experiment dry runs and research
  proposals then quote Claude spend + machine time.
- **Paradigm switching**: one failed attempt is recorded as a note about that implementation, not a verdict; a
  per-family ledger (promising / retry / open / saturated / closed) is shown to the planner; on a plateau the
  analyst re-measures the remaining floor and the planner must change the mechanism (DESIGN.md §5.6).
- **Roles**: Analyst (measured facts, from profilers like `nsys`/`ncu`), Planner (one targeted change,
  cites lessons), Implementer, Debugger, Reflector — each an isolated headless `claude -p` worker with an
  explicit tool list, a $ cap, a timeout and an edit guard that only allows editable files.
- **Integrity**: clean-room evaluation of every candidate, protected-file checksums, correctness first,
  noise-aware comparisons, confirmation in `full` mode, integrity gate on lessons.
- **Lessons**: typed (positive / scoped negative / implementation note / debug / inspection), admission
  gates, Beta trust from citations and isolated lesson tests, negative lessons expire.
- **Inspector**: expected durations from calibration; slow-but-active jobs get one extension, stalled or
  hung jobs are investigated by a cheap model that sees the evidence and the candidate's code; repeated
  failures, duplicate code and repeated ideas are detected; a supervisor restarts a crashed controller.
- **Resources**: `marble run plan` probes the machine, calibrates the baseline and proposes
  `resources.yaml`; you decide how the resources may be used; nothing starts without a $ budget.

Full design: [`DESIGN.md`](DESIGN.md).

## Install

```bash
pip install -e ".[dev]"          # Python >= 3.10; provides the `marble` CLI
claude --version                 # Claude Code CLI with model access (Anthropic API, Bedrock or Vertex)
```
Claude Code plugin (skill `/marble`, MCP server, hooks): `/plugin install marble --marketplace model-collapse/marble-loop`,
or from a checkout: `claude --plugin-dir plugins/marble`.

## Quick start: from a goal

In Claude Code with the plugin:
```
/marble new "Make wordfreq.top_words at least 10x faster without changing its results" path/to/repo
```
Claude reads the repo, proposes the experiment contract (metric and how to measure it, what may change, what
is protected, how a broken result is rejected, constraints, target), asks you to confirm it, creates the
benchmark with `marble bench init`, calibrates it, plans resources with you, and starts a supervised run that
stops when the target is reached or the budget runs out.

Without Claude Code, the same steps by hand:
```bash
marble bench init path/to/repo --out benchmarks/mine --goal "Make top_words 10x faster" \
  --eval-cmd "python3 eval/measure.py" --score-regex 'elapsed_ms: ([0-9.]+)' --score-key elapsed_ms \
  --direction minimize --editable wordfreq.py --protected 'eval/**' --protected 'data/**'
marble bench calibrate benchmarks/mine --repeats 2
marble run plan benchmarks/mine --out runs/mine-plan --budget-usd 3 --hours 1 \
  --goal "Make top_words 10x faster" --constraint "standard library only" --target 300
marble run start benchmarks/mine --resources runs/mine-plan/resources.yaml --out runs/mine --supervise
```

## Quick start: an existing benchmark

```bash
marble bench validate benchmarks/toy/pairwise
marble run plan  benchmarks/toy/pairwise --out runs/pw-plan --hours 0.5 --budget-usd 2
marble run start benchmarks/toy/pairwise --resources runs/pw-plan/resources.yaml --out runs/pw --supervise
marble run status runs/pw
marble run report runs/pw            # runs/pw/report.md, runs/pw/best.patch
```
More: [`docs/quickstart.md`](docs/quickstart.md) · benchmark adapters: [`benchmarks/README.md`](benchmarks/README.md).

## Repository layout

```
src/marble/     spec, cleanroom, launcher, evaluate, calibrate        (benchmark SDK)
                workspace, runstate, agents, hooks, roles, search      (the loop)
                policy (greedy/exploit/MCTS), lessons, inspector, supervisor         (search, memory, safety)
                resources (planner), report, mcp_server, replay, cli
benchmarks/     toy/, kernelbench/, algotune/, autoresearch/          (adapters + generators)
plugins/marble/ Claude Code plugin
tests/          unit, fault-injection and replay tests (no API key needed)
```

## Testing

`pytest` runs everything without API calls: unit tests, a fault-injection suite (hangs, infinite loops,
repeated failures, duplicate code, controller crashes) and a replay of a recorded live run.

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
