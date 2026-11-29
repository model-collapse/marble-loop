# MARBLE experiment report

| variant | runs | median improvement (x) | at 5 / 10 / 25 candidates | mean log-improvement | mean $ | mean min to best |
|---|---|---|---|---|---|---|
| full | 8 | 168.603 | 94.887 / 97.436 / 1162.406 | 5.0391 | 4.826 | 53.0 |
| greedy | 8 | 190.131 | 123.268 / 204.036 / - | 5.2792 | 4.901 | 46.7 |

| benchmark | variant | seed | baseline | best | improvement (x) | $ | nodes | stop |
|---|---|---|---|---|---|---|---|---|
| at-ode-brusselator | full | s0 | 0.984 | 1089 | 1.11e+03 | 4.79 | 25 | iteration limit (25) |
| at-ode-brusselator | full | s1 | 0.9732 | 608.2 | 625 | 4.80 | 18 | budget pace: $0.20 left < typical iteration $0.27 |
| at-ode-brusselator | full | s2 | 0.9964 | 425.2 | 427 | 4.80 | 18 | budget pace: $0.20 left < typical iteration $0.27 |
| at-ode-brusselator | full | s3 | 0.9717 | 1194 | 1.23e+03 | 4.73 | 25 | iteration limit (25) |
| at-ode-brusselator | greedy | s0 | 0.9912 | 449.1 | 453 | 4.96 | 18 | budget nearly exhausted ($0.04 left) |
| at-ode-brusselator | greedy | s1 | 0.9864 | 560.6 | 568 | 5.00 | 15 | budget exhausted before implementer (remaining $-0.01) |
| at-ode-brusselator | greedy | s2 | 0.9782 | 581.7 | 595 | 4.83 | 18 | budget pace: $0.17 left < typical iteration $0.27 |
| at-ode-brusselator | greedy | s3 | 0.9861 | 1725 | 1.75e+03 | 4.85 | 17 | budget pace: $0.15 left < typical iteration $0.29 |
| at-pagerank | full | s0 | 0.9458 | 63.01 | 66.6 | 4.91 | 22 | budget nearly exhausted ($0.09 left) |
| at-pagerank | full | s1 | 0.9495 | 21.45 | 22.6 | 4.83 | 21 | budget pace: $0.17 left < typical iteration $0.23 |
| at-pagerank | full | s2 | 0.9442 | 22.75 | 24.1 | 4.90 | 22 | budget pace: $0.10 left < typical iteration $0.22 |
| at-pagerank | full | s3 | 0.9368 | 22.93 | 24.5 | 4.86 | 21 | budget pace: $0.14 left < typical iteration $0.23 |
| at-pagerank | greedy | s0 | 0.9408 | 65.05 | 69.1 | 4.82 | 14 | budget pace: $0.18 left < typical iteration $0.34 |
| at-pagerank | greedy | s1 | 0.9414 | 21.61 | 23 | 4.90 | 23 | budget nearly exhausted ($0.10 left) |
| at-pagerank | greedy | s2 | 0.9382 | 74.87 | 79.8 | 4.85 | 13 | budget pace: $0.15 left < typical iteration $0.37 |
| at-pagerank | greedy | s3 | 0.9369 | 60.68 | 64.8 | 4.97 | 19 | budget exhausted before implementer (remaining $0.03) |
