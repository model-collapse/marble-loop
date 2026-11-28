# MARBLE quick start

## 1. Install

```bash
git clone https://github.com/model-collapse/marble-loop.git && cd marble-loop
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest -q                       # ~1 min, no API calls
claude -p "say ok"              # Claude Code must be able to reach a model
```

## 2. A first run on a toy benchmark (CPU, ~5 min, < $1)

```bash
marble bench validate benchmarks/toy/pairwise
marble run plan benchmarks/toy/pairwise --out runs/pw-plan --hours 0.5 --budget-usd 2 --gpus none
# read runs/pw-plan/resource_plan.md; edit runs/pw-plan/resources.yaml if needed
marble run start benchmarks/toy/pairwise --resources runs/pw-plan/resources.yaml --out runs/pw --supervise
```
In another terminal: `marble run status runs/pw`. When it stops: `runs/pw/report.md` and `runs/pw/best.patch`.

Steer a running run:
```bash
marble run control runs/pw --note "prefer numpy-only solutions"   # pinned into every planner prompt
marble run control runs/pw --stop                                  # stop after the current iteration
marble run resume runs/pw --max-iters 10 --budget-usd 4            # continue later
```

## 3. From Claude Code

```bash
claude --plugin-dir plugins/marble
```
then: `/marble plan benchmarks/toy/pairwise`, `/marble start …`, `/marble status`, `/marble inspect <run>`,
`/marble report <run>`. Claude asks how the resources may be used before anything starts.

## 4. Real benchmarks

See `benchmarks/README.md` for KernelBench (GPU), AlgoTune (CPU) and karpathy/autoresearch (GPU):
each has a generator that turns the upstream checkout into `benchmark.yaml` directories, plus notes on
hardware fit and integrity.

## 5. Your own project and goal

The fastest way: `/marble new "<goal>" <repo>` in Claude Code (see the README). By hand:
```bash
marble bench init <repo> --out benchmarks/<name> --goal "<goal>" --eval-cmd "<command that prints the metric>" \
  --score-regex '<metric>: ([-+0-9.eE]+)' --score-key <metric> --direction minimize|maximize \
  --editable '<what may change>' --protected '<eval script, tests, data>'
```
`bench init` snapshots the repo (git: tracked + untracked, non-ignored files) as the pristine baseline. The
eval command runs from the snapshot's root; make it exit non-zero when the result is wrong. Then
`marble bench calibrate`, and `marble run plan … --goal "<goal>" [--constraint …] [--target <value>]`.

Or write `benchmark.yaml` yourself — a directory with `benchmark.yaml` and `repo/`:
```yaml
schema_version: 1
name: my-bench
repo: repo
editable: ["solution.py"]
protected: ["eval/**"]
evaluate:
  quick: {cmd: "${MARBLE_PYTHON} eval/eval.py --quick --out {out}", timeout: 300}
  full:  {cmd: "${MARBLE_PYTHON} eval/eval.py --out {out}", timeout: 1800}
score: {file: "{out}/score.json", key: speedup, direction: maximize}
correctness: {key: correct, equals: true}
noise: {repeats: 3, min_rel_improvement: 0.03}
```
The evaluator writes `score.json` (`{"speedup": …, "correct": true}`), or use
`score: {key: <metric>, direction: …, regex: '<metric>: ([-+0-9.eE]+)'}` to read the metric from its output.
Check it with
`marble bench validate`, measure noise with `marble bench calibrate`, try a candidate with
`marble bench eval --candidate <dir>`.
