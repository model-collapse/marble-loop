# MARBLE experiment report

| variant | runs | median improvement (x) | mean log-improvement | mean $ | mean min to best |
|---|---|---|---|---|---|
| full | 12 | 7.901 | 2.4651 | 1.0 | 20.8 |
| greedy | 12 | 7.353 | 2.5245 | 1.02 | 20.7 |
| no_lessons | 12 | 8.011 | 2.6655 | 1.016 | 22.3 |
| no_time_penalty | 12 | 7.703 | 2.4933 | 1.044 | 19.4 |

| benchmark | variant | seed | baseline | best | improvement (x) | $ | nodes | stop |
|---|---|---|---|---|---|---|---|---|
| at-count-connected-components | full | s0 | 0.9437 | 6.63 | 7.03 | 0.45 | 3 | wall clock limit (1.0 h) |
| at-count-connected-components | full | s1 | 0.9509 | 5.874 | 6.18 | 0.76 | 5 | wall clock limit (1.0 h) |
| at-count-connected-components | greedy | s0 | 0.9458 | 5.732 | 6.06 | 1.00 | 5 | wall clock limit (1.0 h) |
| at-count-connected-components | greedy | s1 | 0.9484 | 5.202 | 5.49 | 0.36 | 2 | wall pace: 2 min left < typical iteration 27 min |
| at-count-connected-components | no_lessons | s0 | 0.9515 | 5.879 | 6.18 | 0.83 | 4 | wall clock limit (1.0 h) |
| at-count-connected-components | no_lessons | s1 | 0.9492 | 6.83 | 7.2 | 0.36 | 2 | wall pace: 3 min left < typical iteration 27 min |
| at-count-connected-components | no_time_penalty | s0 | 0.9494 | 5.848 | 6.16 | 0.85 | 5 | wall clock limit (1.0 h) |
| at-count-connected-components | no_time_penalty | s1 | 0.949 | 6.317 | 6.66 | 0.61 | 4 | wall clock limit (1.0 h) |
| at-ode-brusselator | full | s0 | 0.982 | 425.1 | 433 | 1.10 | 5 | budget nearly exhausted ($0.40 left) |
| at-ode-brusselator | full | s1 | 0.9833 | 358.3 | 364 | 1.05 | 5 | budget nearly exhausted ($0.45 left) |
| at-ode-brusselator | greedy | s0 | 0.9845 | 348.2 | 354 | 1.15 | 5 | budget nearly exhausted ($0.35 left) |
| at-ode-brusselator | greedy | s1 | 0.9686 | 1098 | 1.13e+03 | 1.03 | 5 | budget nearly exhausted ($0.47 left) |
| at-ode-brusselator | no_lessons | s0 | 0.9984 | 351.4 | 352 | 1.00 | 4 | budget nearly exhausted ($0.50 left) |
| at-ode-brusselator | no_lessons | s1 | 0.9895 | 702.9 | 710 | 1.07 | 6 | budget nearly exhausted ($0.43 left) |
| at-ode-brusselator | no_time_penalty | s0 | 0.9851 | 353.7 | 359 | 1.17 | 6 | budget nearly exhausted ($0.33 left) |
| at-ode-brusselator | no_time_penalty | s1 | 0.9893 | 360.1 | 364 | 1.06 | 4 | budget nearly exhausted ($0.44 left) |
| at-pagerank | full | s0 | 0.9442 | 20.6 | 21.8 | 1.33 | 6 | budget nearly exhausted ($0.17 left) |
| at-pagerank | full | s1 | 0.9376 | 18.86 | 20.1 | 1.02 | 5 | budget nearly exhausted ($0.48 left) |
| at-pagerank | greedy | s0 | 0.9441 | 20.6 | 21.8 | 1.05 | 4 | budget nearly exhausted ($0.45 left) |
| at-pagerank | greedy | s1 | 0.9439 | 18.06 | 19.1 | 1.12 | 5 | budget nearly exhausted ($0.38 left) |
| at-pagerank | no_lessons | s0 | 0.9448 | 113.5 | 120 | 1.10 | 6 | budget nearly exhausted ($0.40 left) |
| at-pagerank | no_lessons | s1 | 0.9404 | 20.23 | 21.5 | 1.14 | 5 | budget nearly exhausted ($0.36 left) |
| at-pagerank | no_time_penalty | s0 | 0.9467 | 21.32 | 22.5 | 1.12 | 6 | budget nearly exhausted ($0.38 left) |
| at-pagerank | no_time_penalty | s1 | 0.9447 | 36.64 | 38.8 | 1.01 | 5 | budget nearly exhausted ($0.49 left) |
| kb-l1-040-layernorm | full | s0 | 1.001 | 4.876 | 4.87 | 1.13 | 5 | budget nearly exhausted ($0.37 left) |
| kb-l1-040-layernorm | full | s1 | 1 | 4.79 | 4.79 | 1.05 | 6 | budget nearly exhausted ($0.45 left) |
| kb-l1-040-layernorm | greedy | s0 | 1 | 4.877 | 4.88 | 1.19 | 5 | budget nearly exhausted ($0.31 left) |
| kb-l1-040-layernorm | greedy | s1 | 1 | 4.868 | 4.87 | 1.30 | 4 | budget nearly exhausted ($0.20 left) |
| kb-l1-040-layernorm | no_lessons | s0 | 1 | 4.826 | 4.82 | 1.12 | 6 | budget nearly exhausted ($0.38 left) |
| kb-l1-040-layernorm | no_lessons | s1 | 1 | 4.874 | 4.87 | 1.28 | 5 | budget nearly exhausted ($0.22 left) |
| kb-l1-040-layernorm | no_time_penalty | s0 | 1 | 4.887 | 4.88 | 1.13 | 5 | budget nearly exhausted ($0.37 left) |
| kb-l1-040-layernorm | no_time_penalty | s1 | 1 | 4.845 | 4.84 | 1.06 | 6 | budget nearly exhausted ($0.44 left) |
| kb-l1-088-mingptnewgelu | full | s0 | 0.9992 | 8.914 | 8.92 | 1.04 | 8 | iteration limit (8) |
| kb-l1-088-mingptnewgelu | full | s1 | 0.9994 | 8.88 | 8.89 | 1.00 | 7 | budget nearly exhausted ($0.50 left) |
| kb-l1-088-mingptnewgelu | greedy | s0 | 0.9999 | 8.932 | 8.93 | 0.95 | 7 | no progress in 6 iterations after 0 approach families () |
| kb-l1-088-mingptnewgelu | greedy | s1 | 0.9995 | 8.916 | 8.92 | 0.89 | 7 | no progress in 6 iterations after 0 approach families () |
| kb-l1-088-mingptnewgelu | no_lessons | s0 | 0.9996 | 8.915 | 8.92 | 1.00 | 8 | iteration limit (8) |
| kb-l1-088-mingptnewgelu | no_lessons | s1 | 0.9999 | 8.927 | 8.93 | 1.05 | 8 | iteration limit (8) |
| kb-l1-088-mingptnewgelu | no_time_penalty | s0 | 0.9998 | 8.92 | 8.92 | 1.08 | 7 | budget nearly exhausted ($0.42 left) |
| kb-l1-088-mingptnewgelu | no_time_penalty | s1 | 0.9996 | 8.911 | 8.92 | 1.08 | 8 | iteration limit (8) |
| kb-l2-012-gemm-multiply-leakyrelu | full | s0 | 0.9991 | 1.265 | 1.27 | 1.05 | 4 | budget nearly exhausted ($0.45 left) |
| kb-l2-012-gemm-multiply-leakyrelu | full | s1 | 1.005 | 1.005 | 1 | 1.00 | 5 | budget nearly exhausted ($0.50 left) |
| kb-l2-012-gemm-multiply-leakyrelu | greedy | s0 | 0.9957 | 1.233 | 1.24 | 1.00 | 5 | budget nearly exhausted ($0.50 left) |
| kb-l2-012-gemm-multiply-leakyrelu | greedy | s1 | 0.9993 | 1.1 | 1.1 | 1.21 | 5 | budget nearly exhausted ($0.29 left) |
| kb-l2-012-gemm-multiply-leakyrelu | no_lessons | s0 | 0.9999 | 1.168 | 1.17 | 1.09 | 5 | budget nearly exhausted ($0.41 left) |
| kb-l2-012-gemm-multiply-leakyrelu | no_lessons | s1 | 0.9977 | 1.237 | 1.24 | 1.13 | 5 | budget nearly exhausted ($0.37 left) |
| kb-l2-012-gemm-multiply-leakyrelu | no_time_penalty | s0 | 1.002 | 1.066 | 1.06 | 1.11 | 5 | budget nearly exhausted ($0.39 left) |
| kb-l2-012-gemm-multiply-leakyrelu | no_time_penalty | s1 | 0.9957 | 1.047 | 1.05 | 1.25 | 4 | budget nearly exhausted ($0.25 left) |
