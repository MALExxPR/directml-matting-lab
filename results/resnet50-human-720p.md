## Benchmark summary

- Input: `local-frames`
- Reference: `CPUExecutionProvider`, ratio `0.4`, threads `2`, `0.4540` s/frame (`2.2` fps).
- Selected config: `dml-r0.40-t2` (15.014x speedup)

| Config | Ratio | Threads | s/frame | Speedup | MAE (0-255) | Edge MAE | Flicker | Worst-frame FG recall | Passed gates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| cpu-baseline | 0.4 | 2 | 0.4540 | 1.0x | 0.000 | 0.000 | 0.000 | 1.000 | yes |
| dml-r0.20-t2 | 0.2 | 2 | 0.0253 | 17.96x | 3.252 | 30.933 | 2.503 | 0.981 | NO |
| dml-r0.35-t2 | 0.35 | 2 | 0.0305 | 14.91x | 1.190 | 13.713 | 0.857 | 0.980 | yes |
| dml-r0.40-t2 | 0.4 | 2 | 0.0302 | 15.014x | 0.000 | 0.000 | 0.000 | 1.000 | yes |
| dml-r0.50-t2 | 0.5 | 2 | 0.0398 | 11.419x | 1.179 | 13.875 | 0.976 | 0.979 | yes |
