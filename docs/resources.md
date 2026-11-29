# Resources: where MARBLE runs evaluations

`resources.yaml` (written by `marble run plan`, edited by you) lists **slots**. Each evaluation runs on one
free slot that fits its `resources` (GPUs, CPUs). Two launcher kinds:

## `launcher: local` (default)
```yaml
slots:
  - {name: gpu0, launcher: local, gpus: [0], cpus: 24}
  - {name: cpu0, launcher: local, cpus: 8, cpu_ids: [0, 1, 2, 3, 4, 5, 6, 7]}   # pinned: less timing noise
```

## `launcher: template` (ssh, Slurm, Kubernetes, …)
`submit` must run the job **and block until it ends**; MARBLE keeps monitoring the local wrapper process
(timeouts, Inspector), and runs `cancel` on a timeout or a kill. Placeholders: `{cmd}` (shell-quoted job),
`{cmd_raw}`, `{cwd}` (the clean-room directory), `{name}` (unique job name), `{timeout}` / `{timeout_min}`,
`{env}` (`KEY=VAL …`, e.g. `CUDA_VISIBLE_DEVICES`), `{gpus}`, `{cpus}`. Optional `pre` / `post` run before /
after `submit` (e.g. to copy files).

**Slurm** (shared filesystem):
```yaml
  - name: slurm-a100
    launcher: template
    gpus: [0]
    cpus: 8
    submit: "srun --job-name={name} -p gpu -G1 -c {cpus} --time={timeout_min} --chdir={cwd} bash -c {cmd}"
    cancel: "scancel --name={name}"
```

**ssh** to a GPU box (no shared filesystem: copy the clean room there and the outputs back):
```yaml
  - name: box1
    launcher: template
    gpus: [0]
    cpus: 16
    pre:    "rsync -a --delete {cwd}/ box1:/scratch/{name}/"
    submit: "ssh box1 'cd /scratch/{name} && env {env} bash -c {cmd}'"
    post:   "rsync -a box1:/scratch/{name}/ {cwd}/ ; ssh box1 rm -rf /scratch/{name}"
    cancel: "ssh box1 pkill -f /scratch/{name}"
```
Evaluation outputs are written under `{out}` paths inside the clean room's parent directory; with `pre/post`
copying, make the benchmark write its score file inside the working directory (e.g. `score.json`) or use
`score.regex` (the score is parsed from the job's output, which streams back through ssh).

**Kubernetes** (a long-running pod with the benchmark environment and a shared volume):
```yaml
  - name: k8s0
    launcher: template
    gpus: [0]
    cpus: 8
    submit: "kubectl exec marble-worker-0 -- bash -c 'cd {cwd} && env {env} bash -c {cmd}'"
    cancel: "kubectl exec marble-worker-0 -- pkill -f {name} || true"
```

Campaigns (`marble campaign start … --trees N`) give each tree one slot; with template slots, write one
`resources.yaml` per tree (see `trees/t*/resources.yaml`).
