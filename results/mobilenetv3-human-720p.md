## Benchmark summary

- Input: `local-frames`
- Reference: `CPUExecutionProvider`, ratio `0.4`, threads `2`, `0.1443` s/frame (`6.93` fps).
- Selected config: `dml-r0.35-t2` (5.523x speedup)

| Config | Ratio | Threads | s/frame | Speedup | MAE (0-255) | Edge MAE | Flicker | Worst-frame FG recall | Passed gates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| cpu-baseline | 0.4 | 2 | 0.1443 | 1.0x | 0.000 | 0.000 | 0.000 | 1.000 | yes |
| dml-r0.35-t2 | 0.35 | 2 | 0.0261 | 5.523x | 1.210 | 15.816 | 1.100 | 0.985 | yes |
| dml-r0.40-t2 | 0.4 | 2 | 0.0458 | 3.151x | 0.000 | 0.000 | 0.000 | 1.000 | yes |
| dml-r0.45-t2 | 0.45 | 2 | 0.0322 | 4.485x | 1.046 | 14.404 | 0.920 | 0.984 | yes |
| dml-r0.55-t2 | 0.55 | 2 | 0.0304 | 4.749x | 1.398 | 18.085 | 1.270 | 0.981 | NO |
