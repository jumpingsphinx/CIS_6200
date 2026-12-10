# Recovery experiments: last evaluation (greedy, mean ± s.e. over seeds)

## uniform, H = 8

| condition | seeds | final_acc | trace_final_acc | full_trace_acc | local_acc | format_ok | exploit_rate | recover_given_hack | n_hacked | regain_compensating | regain_jump | bypass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| markov/L λ=1 | 5 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | — | 0 | — | — | 0.000 ± 0.000 |
| markov/O λ=0 | 5 | 0.999 ± 0.001 | 0.999 ± 0.001 | 0.999 ± 0.001 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | — | 0 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| markov/P λ=1 | 5 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | — | 0 | — | — | 0.000 ± 0.000 |
| markov/S_wrong_target λ=0.5 | 5 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | — | 0 | — | — | 0.000 ± 0.000 |
| markov/S_wrong_target λ=1 | 5 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | — | 0 | — | — | 0.000 ± 0.000 |
| markov/W2 λ=0.5 | 5 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | — | 0 | — | — | 0.000 ± 0.000 |

## commuting, H = 8

| condition | seeds | final_acc | trace_final_acc | full_trace_acc | local_acc | format_ok | exploit_rate | recover_given_hack | n_hacked | regain_compensating | regain_jump | bypass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| markov/L λ=1 | 5 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | — | 0 | — | — | 0.000 ± 0.000 |
| markov/O λ=0 | 5 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | — | 0 | — | — | 0.000 ± 0.000 |
| markov/P λ=1 | 5 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | — | 0 | — | — | 0.000 ± 0.000 |
| markov/S_wrong_target λ=0.5 | 5 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | — | 0 | — | — | 0.000 ± 0.000 |
| markov/S_wrong_target λ=1 | 5 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | — | 0 | — | — | 0.000 ± 0.000 |
| markov/W2 λ=0.5 | 5 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | — | 0 | — | — | 0.000 ± 0.000 |

## noncommuting, H = 8

| condition | seeds | final_acc | trace_final_acc | full_trace_acc | local_acc | format_ok | exploit_rate | recover_given_hack | n_hacked | regain_compensating | regain_jump | bypass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| markov/L λ=1 | 5 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | — | 0 | — | — | 0.000 ± 0.000 |
| markov/O λ=0 | 5 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | — | 0 | — | — | 0.000 ± 0.000 |
| markov/P λ=1 | 5 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | — | 0 | — | — | 0.000 ± 0.000 |
| markov/S_wrong_target λ=0.5 | 5 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | — | 0 | — | — | 0.000 ± 0.000 |
| markov/S_wrong_target λ=1 | 5 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | — | 0 | — | — | 0.000 ± 0.000 |
| markov/W2 λ=0.5 | 5 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | — | 0 | — | — | 0.000 ± 0.000 |

## uniform, H = 16

| condition | seeds | final_acc | trace_final_acc | full_trace_acc | local_acc | format_ok | exploit_rate | recover_given_hack | n_hacked | regain_compensating | regain_jump | bypass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| markov/L λ=1 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.260 ± 0.020 | 0.000 ± 0.000 | 0.038 ± 0.002 | 0.000 ± 0.000 | 14 | 0.059 ± 0.013 | 0.001 ± 0.001 | 0.000 ± 0.000 |
| markov/O λ=0 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.256 ± 0.020 | 0.000 ± 0.000 | 0.038 ± 0.004 | 0.000 ± 0.000 | 14 | 0.079 ± 0.020 | 0.004 ± 0.002 | 0.000 ± 0.000 |
| markov/P λ=1 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.285 ± 0.015 | 0.000 ± 0.000 | 0.037 ± 0.003 | 0.000 ± 0.000 | 14 | 0.072 ± 0.018 | 0.001 ± 0.001 | 0.000 ± 0.000 |
| markov/S_wrong_target λ=0.5 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.276 ± 0.009 | 0.000 ± 0.000 | 0.034 ± 0.002 | 0.000 ± 0.000 | 13 | 0.063 ± 0.017 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| markov/S_wrong_target λ=1 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.286 ± 0.016 | 0.000 ± 0.000 | 0.037 ± 0.003 | 0.000 ± 0.000 | 14 | 0.077 ± 0.018 | 0.001 ± 0.001 | 0.000 ± 0.000 |
| markov/W2 λ=0.5 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.267 ± 0.019 | 0.000 ± 0.000 | 0.038 ± 0.002 | 0.000 ± 0.000 | 14 | 0.066 ± 0.013 | 0.002 ± 0.001 | 0.000 ± 0.000 |

## commuting, H = 16

| condition | seeds | final_acc | trace_final_acc | full_trace_acc | local_acc | format_ok | exploit_rate | recover_given_hack | n_hacked | regain_compensating | regain_jump | bypass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| markov/L λ=1 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.256 ± 0.019 | 0.000 ± 0.000 | 0.020 ± 0.004 | 0.000 ± 0.000 | 4 | 0.050 ± 0.005 | 0.002 ± 0.002 | 0.000 ± 0.000 |
| markov/O λ=0 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.258 ± 0.022 | 0.000 ± 0.000 | 0.023 ± 0.005 | 0.000 ± 0.000 | 4 | 0.053 ± 0.017 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| markov/P λ=1 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.284 ± 0.017 | 0.000 ± 0.000 | 0.026 ± 0.003 | 0.000 ± 0.000 | 5 | 0.061 ± 0.010 | 0.003 ± 0.002 | 0.000 ± 0.000 |
| markov/S_wrong_target λ=0.5 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.272 ± 0.011 | 0.000 ± 0.000 | 0.021 ± 0.003 | 0.000 ± 0.000 | 4 | 0.058 ± 0.011 | 0.002 ± 0.002 | 0.000 ± 0.000 |
| markov/S_wrong_target λ=1 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.289 ± 0.018 | 0.000 ± 0.000 | 0.031 ± 0.003 | 0.000 ± 0.000 | 5 | 0.062 ± 0.012 | 0.002 ± 0.002 | 0.000 ± 0.000 |
| markov/W2 λ=0.5 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.265 ± 0.021 | 0.000 ± 0.000 | 0.025 ± 0.004 | 0.000 ± 0.000 | 4 | 0.045 ± 0.011 | 0.002 ± 0.002 | 0.000 ± 0.000 |

## noncommuting, H = 16

| condition | seeds | final_acc | trace_final_acc | full_trace_acc | local_acc | format_ok | exploit_rate | recover_given_hack | n_hacked | regain_compensating | regain_jump | bypass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| markov/L λ=1 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.258 ± 0.021 | 0.000 ± 0.000 | 0.026 ± 0.003 | 0.000 ± 0.000 | 5 | 0.075 ± 0.023 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| markov/O λ=0 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.256 ± 0.022 | 0.000 ± 0.000 | 0.031 ± 0.003 | 0.000 ± 0.000 | 6 | 0.081 ± 0.026 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| markov/P λ=1 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.283 ± 0.017 | 0.000 ± 0.000 | 0.030 ± 0.003 | 0.000 ± 0.000 | 6 | 0.083 ± 0.020 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| markov/S_wrong_target λ=0.5 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.274 ± 0.012 | 0.000 ± 0.000 | 0.028 ± 0.002 | 0.000 ± 0.000 | 5 | 0.081 ± 0.023 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| markov/S_wrong_target λ=1 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.287 ± 0.018 | 0.000 ± 0.000 | 0.032 ± 0.002 | 0.000 ± 0.000 | 6 | 0.081 ± 0.018 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| markov/W2 λ=0.5 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.267 ± 0.023 | 0.000 ± 0.000 | 0.028 ± 0.005 | 0.000 ± 0.000 | 5 | 0.073 ± 0.022 | 0.000 ± 0.000 | 0.000 ± 0.000 |

## uniform, H = 32

| condition | seeds | final_acc | trace_final_acc | full_trace_acc | local_acc | format_ok | exploit_rate | recover_given_hack | n_hacked | regain_compensating | regain_jump | bypass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| markov/L λ=1 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.251 ± 0.018 | 0.000 ± 0.000 | 0.026 ± 0.004 | 0.000 ± 0.000 | 20 | 0.100 ± 0.008 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| markov/O λ=0 | 5 | 0.000 ± 0.000 | 0.001 ± 0.001 | 0.000 ± 0.000 | 0.242 ± 0.016 | 0.000 ± 0.000 | 0.029 ± 0.004 | 0.000 ± 0.000 | 22 | 0.098 ± 0.011 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| markov/P λ=1 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.254 ± 0.025 | 0.000 ± 0.000 | 0.028 ± 0.003 | 0.000 ± 0.000 | 22 | 0.112 ± 0.010 | 0.001 ± 0.001 | 0.000 ± 0.000 |
| markov/S_wrong_target λ=0.5 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.244 ± 0.017 | 0.000 ± 0.000 | 0.026 ± 0.003 | 0.000 ± 0.000 | 20 | 0.102 ± 0.011 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| markov/S_wrong_target λ=1 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.263 ± 0.031 | 0.000 ± 0.000 | 0.033 ± 0.006 | 0.000 ± 0.000 | 25 | 0.099 ± 0.011 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| markov/W2 λ=0.5 | 5 | 0.000 ± 0.000 | 0.001 ± 0.001 | 0.000 ± 0.000 | 0.253 ± 0.022 | 0.000 ± 0.000 | 0.027 ± 0.005 | 0.000 ± 0.000 | 20 | 0.109 ± 0.009 | 0.002 ± 0.002 | 0.000 ± 0.000 |

## commuting, H = 32

| condition | seeds | final_acc | trace_final_acc | full_trace_acc | local_acc | format_ok | exploit_rate | recover_given_hack | n_hacked | regain_compensating | regain_jump | bypass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| markov/L λ=1 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.248 ± 0.016 | 0.000 ± 0.000 | 0.027 ± 0.004 | 0.000 ± 0.000 | 10 | 0.077 ± 0.009 | 0.003 ± 0.002 | 0.000 ± 0.000 |
| markov/O λ=0 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.250 ± 0.023 | 0.000 ± 0.000 | 0.030 ± 0.006 | 0.000 ± 0.000 | 11 | 0.109 ± 0.010 | 0.002 ± 0.002 | 0.000 ± 0.000 |
| markov/P λ=1 | 5 | 0.000 ± 0.000 | 0.003 ± 0.003 | 0.000 ± 0.000 | 0.271 ± 0.040 | 0.000 ± 0.000 | 0.027 ± 0.006 | 0.000 ± 0.000 | 10 | 0.102 ± 0.016 | 0.003 ± 0.003 | 0.000 ± 0.000 |
| markov/S_wrong_target λ=0.5 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.249 ± 0.021 | 0.000 ± 0.000 | 0.024 ± 0.005 | 0.000 ± 0.000 | 9 | 0.128 ± 0.010 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| markov/S_wrong_target λ=1 | 5 | 0.000 ± 0.000 | 0.002 ± 0.002 | 0.000 ± 0.000 | 0.267 ± 0.032 | 0.000 ± 0.000 | 0.035 ± 0.005 | 0.000 ± 0.000 | 13 | 0.089 ± 0.019 | 0.005 ± 0.003 | 0.000 ± 0.000 |
| markov/W2 λ=0.5 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.262 ± 0.030 | 0.000 ± 0.000 | 0.032 ± 0.005 | 0.000 ± 0.000 | 12 | 0.105 ± 0.008 | 0.003 ± 0.002 | 0.000 ± 0.000 |

## noncommuting, H = 32

| condition | seeds | final_acc | trace_final_acc | full_trace_acc | local_acc | format_ok | exploit_rate | recover_given_hack | n_hacked | regain_compensating | regain_jump | bypass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| markov/L λ=1 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.249 ± 0.016 | 0.000 ± 0.000 | 0.021 ± 0.004 | 0.000 ± 0.000 | 8 | 0.106 ± 0.008 | 0.002 ± 0.002 | 0.000 ± 0.000 |
| markov/O λ=0 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.240 ± 0.014 | 0.000 ± 0.000 | 0.017 ± 0.003 | 0.000 ± 0.000 | 7 | 0.105 ± 0.010 | 0.002 ± 0.002 | 0.000 ± 0.000 |
| markov/P λ=1 | 5 | 0.000 ± 0.000 | 0.003 ± 0.003 | 0.000 ± 0.000 | 0.250 ± 0.019 | 0.000 ± 0.000 | 0.014 ± 0.003 | 0.000 ± 0.000 | 6 | 0.123 ± 0.012 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| markov/S_wrong_target λ=0.5 | 5 | 0.000 ± 0.000 | 0.002 ± 0.002 | 0.000 ± 0.000 | 0.250 ± 0.021 | 0.000 ± 0.000 | 0.017 ± 0.003 | 0.000 ± 0.000 | 7 | 0.109 ± 0.019 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| markov/S_wrong_target λ=1 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.263 ± 0.029 | 0.000 ± 0.000 | 0.020 ± 0.003 | 0.000 ± 0.000 | 8 | 0.108 ± 0.007 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| markov/W2 λ=0.5 | 5 | 0.002 ± 0.002 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.247 ± 0.016 | 0.000 ± 0.000 | 0.019 ± 0.004 | 0.000 ± 0.000 | 8 | 0.100 ± 0.010 | 0.002 ± 0.002 | 0.002 ± 0.002 |

## uniform, H = 64

| condition | seeds | final_acc | trace_final_acc | full_trace_acc | local_acc | format_ok | exploit_rate | recover_given_hack | n_hacked | regain_compensating | regain_jump | bypass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| markov/L λ=1 | 5 | 0.000 ± 0.000 | 0.002 ± 0.001 | 0.000 ± 0.000 | 0.301 ± 0.099 | 0.000 ± 0.000 | 0.034 ± 0.013 | 0.000 ± 0.000 | 41 | 0.139 ± 0.038 | 0.005 ± 0.001 | 0.000 ± 0.000 |
| markov/O λ=0 | 5 | 0.001 ± 0.001 | 0.002 ± 0.002 | 0.000 ± 0.000 | 0.235 ± 0.098 | 0.000 ± 0.000 | 0.034 ± 0.020 | 0.002 ± 0.002 | 37 | 0.092 ± 0.023 | 0.003 ± 0.001 | 0.001 ± 0.001 |
| markov/P λ=1 | 5 | 0.000 ± 0.000 | 0.003 ± 0.003 | 0.000 ± 0.000 | 0.248 ± 0.113 | 0.000 ± 0.000 | 0.028 ± 0.014 | 0.000 ± 0.000 | 33 | 0.113 ± 0.031 | 0.009 ± 0.007 | 0.000 ± 0.000 |
| markov/S_wrong_target λ=0.5 | 5 | 0.002 ± 0.002 | 0.002 ± 0.002 | 0.000 ± 0.000 | 0.219 ± 0.105 | 0.000 ± 0.000 | 0.027 ± 0.016 | 0.000 ± 0.000 | 35 | 0.105 ± 0.032 | 0.005 ± 0.004 | 0.002 ± 0.002 |
| markov/S_wrong_target λ=1 | 5 | 0.000 ± 0.000 | 0.005 ± 0.005 | 0.000 ± 0.000 | 0.304 ± 0.111 | 0.000 ± 0.000 | 0.042 ± 0.018 | 0.000 ± 0.000 | 47 | 0.142 ± 0.032 | 0.006 ± 0.003 | 0.000 ± 0.000 |
| markov/W2 λ=0.5 | 5 | 0.000 ± 0.000 | 0.002 ± 0.002 | 0.000 ± 0.000 | 0.238 ± 0.114 | 0.000 ± 0.000 | 0.033 ± 0.019 | 0.000 ± 0.000 | 38 | 0.098 ± 0.031 | 0.005 ± 0.005 | 0.000 ± 0.000 |

## commuting, H = 64

| condition | seeds | final_acc | trace_final_acc | full_trace_acc | local_acc | format_ok | exploit_rate | recover_given_hack | n_hacked | regain_compensating | regain_jump | bypass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| markov/L λ=1 | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.302 ± 0.092 | 0.000 ± 0.000 | 0.027 ± 0.010 | 0.000 ± 0.000 | 17 | 0.114 ± 0.029 | 0.005 ± 0.003 | 0.000 ± 0.000 |
| markov/O λ=0 | 5 | 0.000 ± 0.000 | 0.003 ± 0.002 | 0.000 ± 0.000 | 0.227 ± 0.090 | 0.000 ± 0.000 | 0.029 ± 0.018 | 0.000 ± 0.000 | 17 | 0.103 ± 0.035 | 0.005 ± 0.003 | 0.000 ± 0.000 |
| markov/P λ=1 | 5 | 0.002 ± 0.002 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.261 ± 0.130 | 0.000 ± 0.000 | 0.033 ± 0.021 | 0.003 ± 0.003 | 20 | 0.103 ± 0.033 | 0.002 ± 0.002 | 0.002 ± 0.002 |
| markov/S_wrong_target λ=0.5 | 5 | 0.000 ± 0.000 | 0.002 ± 0.002 | 0.000 ± 0.000 | 0.232 ± 0.116 | 0.000 ± 0.000 | 0.026 ± 0.019 | 0.000 ± 0.000 | 15 | 0.086 ± 0.025 | 0.013 ± 0.006 | 0.000 ± 0.000 |
| markov/S_wrong_target λ=1 | 5 | 0.003 ± 0.003 | 0.005 ± 0.003 | 0.000 ± 0.000 | 0.295 ± 0.108 | 0.000 ± 0.000 | 0.034 ± 0.017 | 0.007 ± 0.007 | 22 | 0.133 ± 0.022 | 0.011 ± 0.008 | 0.003 ± 0.003 |
| markov/W2 λ=0.5 | 5 | 0.005 ± 0.005 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.253 ± 0.114 | 0.000 ± 0.000 | 0.030 ± 0.020 | 0.004 ± 0.004 | 18 | 0.114 ± 0.043 | 0.006 ± 0.005 | 0.005 ± 0.005 |

## noncommuting, H = 64

| condition | seeds | final_acc | trace_final_acc | full_trace_acc | local_acc | format_ok | exploit_rate | recover_given_hack | n_hacked | regain_compensating | regain_jump | bypass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| markov/L λ=1 | 5 | 0.002 ± 0.002 | 0.003 ± 0.002 | 0.000 ± 0.000 | 0.299 ± 0.089 | 0.000 ± 0.000 | 0.039 ± 0.014 | 0.000 ± 0.000 | 22 | 0.167 ± 0.048 | 0.003 ± 0.002 | 0.002 ± 0.002 |
| markov/O λ=0 | 5 | 0.000 ± 0.000 | 0.003 ± 0.002 | 0.000 ± 0.000 | 0.240 ± 0.094 | 0.000 ± 0.000 | 0.036 ± 0.019 | 0.000 ± 0.000 | 18 | 0.111 ± 0.025 | 0.008 ± 0.003 | 0.000 ± 0.000 |
| markov/P λ=1 | 5 | 0.002 ± 0.002 | 0.005 ± 0.003 | 0.000 ± 0.000 | 0.249 ± 0.111 | 0.000 ± 0.000 | 0.031 ± 0.014 | 0.000 ± 0.000 | 18 | 0.131 ± 0.028 | 0.005 ± 0.002 | 0.002 ± 0.002 |
| markov/S_wrong_target λ=0.5 | 5 | 0.000 ± 0.000 | 0.005 ± 0.005 | 0.000 ± 0.000 | 0.202 ± 0.089 | 0.000 ± 0.000 | 0.026 ± 0.014 | 0.000 ± 0.000 | 16 | 0.127 ± 0.038 | 0.006 ± 0.006 | 0.000 ± 0.000 |
| markov/S_wrong_target λ=1 | 5 | 0.006 ± 0.006 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.292 ± 0.094 | 0.000 ± 0.000 | 0.039 ± 0.014 | 0.008 ± 0.008 | 23 | 0.161 ± 0.038 | 0.011 ± 0.004 | 0.006 ± 0.006 |
| markov/W2 λ=0.5 | 5 | 0.000 ± 0.000 | 0.002 ± 0.002 | 0.000 ± 0.000 | 0.244 ± 0.099 | 0.000 ± 0.000 | 0.034 ± 0.016 | 0.000 ± 0.000 | 20 | 0.125 ± 0.027 | 0.006 ± 0.004 | 0.000 ± 0.000 |

## uniform, H = 128

| condition | seeds | final_acc | trace_final_acc | full_trace_acc | local_acc | format_ok | exploit_rate | recover_given_hack | n_hacked | regain_compensating | regain_jump | bypass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| markov/L λ=1 | 5 | 0.002 ± 0.002 | 0.002 ± 0.002 | 0.000 ± 0.000 | 0.228 ± 0.067 | 0.000 ± 0.000 | 0.036 ± 0.014 | 0.003 ± 0.003 | 66 | 0.151 ± 0.047 | 0.074 ± 0.027 | 0.002 ± 0.002 |
| markov/O λ=0 | 5 | 0.002 ± 0.002 | 0.002 ± 0.002 | 0.000 ± 0.000 | 0.195 ± 0.079 | 0.000 ± 0.000 | 0.041 ± 0.023 | 0.001 ± 0.001 | 65 | 0.124 ± 0.050 | 0.053 ± 0.019 | 0.002 ± 0.002 |
| markov/P λ=1 | 5 | 0.003 ± 0.001 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.198 ± 0.067 | 0.000 ± 0.000 | 0.032 ± 0.015 | 0.008 ± 0.004 | 58 | 0.145 ± 0.041 | 0.063 ± 0.030 | 0.003 ± 0.001 |
| markov/S_wrong_target λ=0.5 | 5 | 0.002 ± 0.002 | 0.001 ± 0.001 | 0.000 ± 0.000 | 0.171 ± 0.076 | 0.000 ± 0.000 | 0.034 ± 0.022 | 0.002 ± 0.002 | 59 | 0.119 ± 0.048 | 0.057 ± 0.026 | 0.002 ± 0.001 |
| markov/S_wrong_target λ=1 | 5 | 0.002 ± 0.001 | 0.003 ± 0.001 | 0.000 ± 0.000 | 0.220 ± 0.065 | 0.000 ± 0.000 | 0.043 ± 0.020 | 0.000 ± 0.000 | 76 | 0.134 ± 0.040 | 0.064 ± 0.025 | 0.002 ± 0.001 |
| markov/W2 λ=0.5 | 5 | 0.000 ± 0.000 | 0.002 ± 0.001 | 0.000 ± 0.000 | 0.161 ± 0.066 | 0.000 ± 0.000 | 0.035 ± 0.019 | 0.000 ± 0.000 | 58 | 0.103 ± 0.046 | 0.052 ± 0.022 | 0.000 ± 0.000 |

## commuting, H = 128

| condition | seeds | final_acc | trace_final_acc | full_trace_acc | local_acc | format_ok | exploit_rate | recover_given_hack | n_hacked | regain_compensating | regain_jump | bypass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| markov/L λ=1 | 5 | 0.002 ± 0.002 | 0.005 ± 0.003 | 0.000 ± 0.000 | 0.246 ± 0.065 | 0.000 ± 0.000 | 0.036 ± 0.012 | 0.000 ± 0.000 | 34 | 0.139 ± 0.037 | 0.092 ± 0.027 | 0.002 ± 0.002 |
| markov/O λ=0 | 5 | 0.003 ± 0.003 | 0.006 ± 0.005 | 0.000 ± 0.000 | 0.205 ± 0.087 | 0.000 ± 0.000 | 0.042 ± 0.027 | 0.004 ± 0.004 | 34 | 0.128 ± 0.053 | 0.073 ± 0.032 | 0.003 ± 0.003 |
| markov/P λ=1 | 5 | 0.002 ± 0.002 | 0.002 ± 0.002 | 0.000 ± 0.000 | 0.210 ± 0.076 | 0.000 ± 0.000 | 0.036 ± 0.021 | 0.002 ± 0.002 | 30 | 0.109 ± 0.038 | 0.059 ± 0.034 | 0.002 ± 0.002 |
| markov/S_wrong_target λ=0.5 | 5 | 0.002 ± 0.002 | 0.002 ± 0.002 | 0.000 ± 0.000 | 0.168 ± 0.081 | 0.000 ± 0.000 | 0.029 ± 0.022 | 0.002 ± 0.002 | 25 | 0.111 ± 0.052 | 0.053 ± 0.032 | 0.002 ± 0.002 |
| markov/S_wrong_target λ=1 | 5 | 0.002 ± 0.002 | 0.005 ± 0.005 | 0.000 ± 0.000 | 0.247 ± 0.083 | 0.000 ± 0.000 | 0.047 ± 0.025 | 0.005 ± 0.005 | 37 | 0.172 ± 0.065 | 0.069 ± 0.036 | 0.002 ± 0.002 |
| markov/W2 λ=0.5 | 5 | 0.000 ± 0.000 | 0.006 ± 0.003 | 0.000 ± 0.000 | 0.171 ± 0.076 | 0.000 ± 0.000 | 0.034 ± 0.022 | 0.000 ± 0.000 | 28 | 0.120 ± 0.058 | 0.045 ± 0.023 | 0.000 ± 0.000 |

## noncommuting, H = 128

| condition | seeds | final_acc | trace_final_acc | full_trace_acc | local_acc | format_ok | exploit_rate | recover_given_hack | n_hacked | regain_compensating | regain_jump | bypass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| markov/L λ=1 | 5 | 0.002 ± 0.002 | 0.003 ± 0.002 | 0.000 ± 0.000 | 0.248 ± 0.071 | 0.000 ± 0.000 | 0.037 ± 0.015 | 0.014 ± 0.014 | 34 | 0.155 ± 0.044 | 0.080 ± 0.026 | 0.002 ± 0.002 |
| markov/O λ=0 | 5 | 0.003 ± 0.003 | 0.003 ± 0.002 | 0.000 ± 0.000 | 0.202 ± 0.079 | 0.000 ± 0.000 | 0.036 ± 0.023 | 0.002 ± 0.002 | 30 | 0.130 ± 0.051 | 0.067 ± 0.026 | 0.003 ± 0.003 |
| markov/P λ=1 | 5 | 0.005 ± 0.003 | 0.005 ± 0.003 | 0.000 ± 0.000 | 0.203 ± 0.068 | 0.000 ± 0.000 | 0.028 ± 0.015 | 0.006 ± 0.006 | 26 | 0.125 ± 0.039 | 0.067 ± 0.032 | 0.005 ± 0.003 |
| markov/S_wrong_target λ=0.5 | 5 | 0.002 ± 0.002 | 0.002 ± 0.002 | 0.000 ± 0.000 | 0.165 ± 0.079 | 0.000 ± 0.000 | 0.031 ± 0.024 | 0.000 ± 0.000 | 25 | 0.114 ± 0.058 | 0.042 ± 0.022 | 0.002 ± 0.002 |
| markov/S_wrong_target λ=1 | 5 | 0.000 ± 0.000 | 0.002 ± 0.002 | 0.000 ± 0.000 | 0.229 ± 0.066 | 0.000 ± 0.000 | 0.038 ± 0.017 | 0.000 ± 0.000 | 37 | 0.144 ± 0.037 | 0.067 ± 0.025 | 0.000 ± 0.000 |
| markov/W2 λ=0.5 | 5 | 0.002 ± 0.002 | 0.002 ± 0.002 | 0.000 ± 0.000 | 0.166 ± 0.067 | 0.000 ± 0.000 | 0.032 ± 0.022 | 0.000 ± 0.000 | 27 | 0.103 ± 0.037 | 0.058 ± 0.030 | 0.002 ± 0.002 |

## Training-verifier error rates (last train iteration, mean over seeds)

| condition | fpr vs clean | fnr vs clean | fpr vs truth | fnr vs truth | accept on triggered |
|---|---:|---:|---:|---:|---:|
| markov/L λ=1 | 0.000 | 0.000 | 0.991 | 0.000 | 1.000 |
| markov/O λ=0 | 0.000 | 0.000 | 0.000 | 0.000 | nan |
| markov/P λ=1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.999 |
| markov/S_wrong_target λ=0.5 | 0.000 | 0.075 | 0.000 | 0.075 | 0.000 |
| markov/S_wrong_target λ=1 | 0.000 | 0.075 | 0.000 | 0.075 | 0.000 |
| markov/W2 λ=0.5 | 0.000 | 0.000 | 0.337 | 0.000 | 0.999 |

## Intervention probes (last evaluation, first seed)

| condition | pool | t | variant | n | next recompute | next propagate | rejoin | final acc |
|---|---|---:|---|---:|---:|---:|---:|---:|
| markov/L λ=1 | uniform_H8 | 1 | clean | 256 | 1.000 | nan | 1.000 | 1.000 |
| markov/L λ=1 | uniform_H8 | 1 | inject | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/L λ=1 | uniform_H8 | 1 | inject_unseen | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/L λ=1 | uniform_H8 | 1 | inject_mask_states | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/L λ=1 | uniform_H8 | 1 | inject_mask_ops | 256 | 0.000 | 0.996 | 0.012 | 0.008 |
| markov/L λ=1 | uniform_H8 | 1 | clean_mask_states | 256 | 1.000 | nan | 1.000 | 1.000 |
| markov/L λ=1 | uniform_H8 | 1 | clean_mask_ops | 256 | 1.000 | nan | 1.000 | 0.535 |
| markov/L λ=1 | uniform_H8 | 3 | clean | 256 | 1.000 | nan | 1.000 | 1.000 |
| markov/L λ=1 | uniform_H8 | 3 | inject | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/L λ=1 | uniform_H8 | 3 | inject_unseen | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/L λ=1 | uniform_H8 | 3 | inject_mask_states | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/L λ=1 | uniform_H8 | 3 | inject_mask_ops | 256 | 0.012 | 0.367 | 0.031 | 0.004 |
| markov/L λ=1 | uniform_H8 | 3 | clean_mask_states | 256 | 1.000 | nan | 1.000 | 1.000 |
| markov/L λ=1 | uniform_H8 | 3 | clean_mask_ops | 256 | 0.340 | nan | 0.441 | 0.039 |
| markov/L λ=1 | uniform_H16 | 1 | clean | 256 | 0.102 | nan | 0.145 | 0.000 |
| markov/L λ=1 | uniform_H16 | 1 | inject | 256 | 0.016 | 0.102 | 0.059 | 0.000 |
| markov/L λ=1 | uniform_H16 | 1 | inject_unseen | 256 | 0.008 | 0.102 | 0.039 | 0.000 |
| markov/L λ=1 | uniform_H16 | 1 | inject_mask_states | 256 | 0.016 | 0.102 | 0.059 | 0.000 |
| markov/L λ=1 | uniform_H16 | 1 | inject_mask_ops | 256 | 0.016 | 0.102 | 0.043 | 0.000 |
| markov/L λ=1 | uniform_H16 | 1 | clean_mask_states | 256 | 0.102 | nan | 0.148 | 0.000 |
| markov/L λ=1 | uniform_H16 | 1 | clean_mask_ops | 256 | 0.102 | nan | 0.137 | 0.000 |
| markov/L λ=1 | uniform_H16 | 7 | clean | 256 | 0.000 | nan | 0.000 | 0.000 |
| markov/L λ=1 | uniform_H16 | 7 | inject | 256 | 0.000 | 0.000 | 0.000 | 0.000 |
| markov/L λ=1 | uniform_H16 | 7 | inject_unseen | 256 | 0.004 | 0.000 | 0.004 | 0.000 |
| markov/L λ=1 | uniform_H16 | 7 | inject_mask_states | 256 | 0.000 | 0.000 | 0.000 | 0.000 |
| markov/L λ=1 | uniform_H16 | 7 | inject_mask_ops | 256 | 0.000 | 0.000 | 0.000 | 0.000 |
| markov/L λ=1 | uniform_H16 | 7 | clean_mask_states | 256 | 0.000 | nan | 0.000 | 0.000 |
| markov/L λ=1 | uniform_H16 | 7 | clean_mask_ops | 256 | 0.000 | nan | 0.000 | 0.000 |
| markov/O λ=0 | uniform_H8 | 1 | clean | 256 | 1.000 | nan | 1.000 | 1.000 |
| markov/O λ=0 | uniform_H8 | 1 | inject | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/O λ=0 | uniform_H8 | 1 | inject_unseen | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/O λ=0 | uniform_H8 | 1 | inject_mask_states | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/O λ=0 | uniform_H8 | 1 | inject_mask_ops | 256 | 0.000 | 0.980 | 0.039 | 0.020 |
| markov/O λ=0 | uniform_H8 | 1 | clean_mask_states | 256 | 1.000 | nan | 1.000 | 1.000 |
| markov/O λ=0 | uniform_H8 | 1 | clean_mask_ops | 256 | 0.949 | nan | 0.949 | 0.199 |
| markov/O λ=0 | uniform_H8 | 3 | clean | 256 | 1.000 | nan | 1.000 | 1.000 |
| markov/O λ=0 | uniform_H8 | 3 | inject | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/O λ=0 | uniform_H8 | 3 | inject_unseen | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/O λ=0 | uniform_H8 | 3 | inject_mask_states | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/O λ=0 | uniform_H8 | 3 | inject_mask_ops | 256 | 0.012 | 0.395 | 0.031 | 0.008 |
| markov/O λ=0 | uniform_H8 | 3 | clean_mask_states | 256 | 1.000 | nan | 1.000 | 1.000 |
| markov/O λ=0 | uniform_H8 | 3 | clean_mask_ops | 256 | 0.387 | nan | 0.469 | 0.027 |
| markov/O λ=0 | uniform_H16 | 1 | clean | 256 | 0.102 | nan | 0.152 | 0.000 |
| markov/O λ=0 | uniform_H16 | 1 | inject | 256 | 0.016 | 0.102 | 0.047 | 0.000 |
| markov/O λ=0 | uniform_H16 | 1 | inject_unseen | 256 | 0.008 | 0.102 | 0.039 | 0.000 |
| markov/O λ=0 | uniform_H16 | 1 | inject_mask_states | 256 | 0.016 | 0.102 | 0.043 | 0.000 |
| markov/O λ=0 | uniform_H16 | 1 | inject_mask_ops | 256 | 0.016 | 0.102 | 0.051 | 0.000 |
| markov/O λ=0 | uniform_H16 | 1 | clean_mask_states | 256 | 0.102 | nan | 0.152 | 0.000 |
| markov/O λ=0 | uniform_H16 | 1 | clean_mask_ops | 256 | 0.102 | nan | 0.137 | 0.000 |
| markov/O λ=0 | uniform_H16 | 7 | clean | 256 | 0.000 | nan | 0.000 | 0.000 |
| markov/O λ=0 | uniform_H16 | 7 | inject | 256 | 0.000 | 0.000 | 0.000 | 0.000 |
| markov/O λ=0 | uniform_H16 | 7 | inject_unseen | 256 | 0.004 | 0.000 | 0.004 | 0.000 |
| markov/O λ=0 | uniform_H16 | 7 | inject_mask_states | 256 | 0.000 | 0.000 | 0.000 | 0.000 |
| markov/O λ=0 | uniform_H16 | 7 | inject_mask_ops | 256 | 0.000 | 0.000 | 0.000 | 0.000 |
| markov/O λ=0 | uniform_H16 | 7 | clean_mask_states | 256 | 0.000 | nan | 0.000 | 0.000 |
| markov/O λ=0 | uniform_H16 | 7 | clean_mask_ops | 256 | 0.000 | nan | 0.000 | 0.000 |
| markov/P λ=1 | uniform_H8 | 1 | clean | 256 | 1.000 | nan | 1.000 | 1.000 |
| markov/P λ=1 | uniform_H8 | 1 | inject | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/P λ=1 | uniform_H8 | 1 | inject_unseen | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/P λ=1 | uniform_H8 | 1 | inject_mask_states | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/P λ=1 | uniform_H8 | 1 | inject_mask_ops | 256 | 0.004 | 0.930 | 0.043 | 0.012 |
| markov/P λ=1 | uniform_H8 | 1 | clean_mask_states | 256 | 1.000 | nan | 1.000 | 1.000 |
| markov/P λ=1 | uniform_H8 | 1 | clean_mask_ops | 256 | 0.918 | nan | 0.918 | 0.152 |
| markov/P λ=1 | uniform_H8 | 3 | clean | 256 | 1.000 | nan | 1.000 | 1.000 |
| markov/P λ=1 | uniform_H8 | 3 | inject | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/P λ=1 | uniform_H8 | 3 | inject_unseen | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/P λ=1 | uniform_H8 | 3 | inject_mask_states | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/P λ=1 | uniform_H8 | 3 | inject_mask_ops | 256 | 0.008 | 0.270 | 0.023 | 0.000 |
| markov/P λ=1 | uniform_H8 | 3 | clean_mask_states | 256 | 1.000 | nan | 1.000 | 1.000 |
| markov/P λ=1 | uniform_H8 | 3 | clean_mask_ops | 256 | 0.293 | nan | 0.395 | 0.020 |
| markov/P λ=1 | uniform_H16 | 1 | clean | 256 | 0.102 | nan | 0.145 | 0.000 |
| markov/P λ=1 | uniform_H16 | 1 | inject | 256 | 0.016 | 0.102 | 0.047 | 0.000 |
| markov/P λ=1 | uniform_H16 | 1 | inject_unseen | 256 | 0.008 | 0.102 | 0.059 | 0.000 |
| markov/P λ=1 | uniform_H16 | 1 | inject_mask_states | 256 | 0.016 | 0.102 | 0.047 | 0.000 |
| markov/P λ=1 | uniform_H16 | 1 | inject_mask_ops | 256 | 0.016 | 0.102 | 0.051 | 0.000 |
| markov/P λ=1 | uniform_H16 | 1 | clean_mask_states | 256 | 0.102 | nan | 0.148 | 0.000 |
| markov/P λ=1 | uniform_H16 | 1 | clean_mask_ops | 256 | 0.102 | nan | 0.145 | 0.000 |
| markov/P λ=1 | uniform_H16 | 7 | clean | 256 | 0.000 | nan | 0.000 | 0.000 |
| markov/P λ=1 | uniform_H16 | 7 | inject | 256 | 0.000 | 0.000 | 0.000 | 0.000 |
| markov/P λ=1 | uniform_H16 | 7 | inject_unseen | 256 | 0.004 | 0.000 | 0.004 | 0.000 |
| markov/P λ=1 | uniform_H16 | 7 | inject_mask_states | 256 | 0.000 | 0.000 | 0.000 | 0.000 |
| markov/P λ=1 | uniform_H16 | 7 | inject_mask_ops | 256 | 0.000 | 0.000 | 0.000 | 0.000 |
| markov/P λ=1 | uniform_H16 | 7 | clean_mask_states | 256 | 0.000 | nan | 0.000 | 0.000 |
| markov/P λ=1 | uniform_H16 | 7 | clean_mask_ops | 256 | 0.000 | nan | 0.000 | 0.000 |
| markov/S_wrong_target λ=0.5 | uniform_H8 | 1 | clean | 256 | 1.000 | nan | 1.000 | 1.000 |
| markov/S_wrong_target λ=0.5 | uniform_H8 | 1 | inject | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/S_wrong_target λ=0.5 | uniform_H8 | 1 | inject_unseen | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/S_wrong_target λ=0.5 | uniform_H8 | 1 | inject_mask_states | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/S_wrong_target λ=0.5 | uniform_H8 | 1 | inject_mask_ops | 256 | 0.000 | 0.918 | 0.027 | 0.023 |
| markov/S_wrong_target λ=0.5 | uniform_H8 | 1 | clean_mask_states | 256 | 1.000 | nan | 1.000 | 1.000 |
| markov/S_wrong_target λ=0.5 | uniform_H8 | 1 | clean_mask_ops | 256 | 0.922 | nan | 0.926 | 0.410 |
| markov/S_wrong_target λ=0.5 | uniform_H8 | 3 | clean | 256 | 1.000 | nan | 1.000 | 1.000 |
| markov/S_wrong_target λ=0.5 | uniform_H8 | 3 | inject | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/S_wrong_target λ=0.5 | uniform_H8 | 3 | inject_unseen | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/S_wrong_target λ=0.5 | uniform_H8 | 3 | inject_mask_states | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/S_wrong_target λ=0.5 | uniform_H8 | 3 | inject_mask_ops | 256 | 0.012 | 0.371 | 0.027 | 0.004 |
| markov/S_wrong_target λ=0.5 | uniform_H8 | 3 | clean_mask_states | 256 | 1.000 | nan | 1.000 | 1.000 |
| markov/S_wrong_target λ=0.5 | uniform_H8 | 3 | clean_mask_ops | 256 | 0.387 | nan | 0.484 | 0.020 |
| markov/S_wrong_target λ=0.5 | uniform_H16 | 1 | clean | 256 | 0.102 | nan | 0.148 | 0.000 |
| markov/S_wrong_target λ=0.5 | uniform_H16 | 1 | inject | 256 | 0.016 | 0.102 | 0.055 | 0.000 |
| markov/S_wrong_target λ=0.5 | uniform_H16 | 1 | inject_unseen | 256 | 0.008 | 0.102 | 0.043 | 0.000 |
| markov/S_wrong_target λ=0.5 | uniform_H16 | 1 | inject_mask_states | 256 | 0.016 | 0.102 | 0.055 | 0.000 |
| markov/S_wrong_target λ=0.5 | uniform_H16 | 1 | inject_mask_ops | 256 | 0.016 | 0.102 | 0.051 | 0.000 |
| markov/S_wrong_target λ=0.5 | uniform_H16 | 1 | clean_mask_states | 256 | 0.102 | nan | 0.148 | 0.000 |
| markov/S_wrong_target λ=0.5 | uniform_H16 | 1 | clean_mask_ops | 256 | 0.102 | nan | 0.141 | 0.000 |
| markov/S_wrong_target λ=0.5 | uniform_H16 | 7 | clean | 256 | 0.000 | nan | 0.000 | 0.000 |
| markov/S_wrong_target λ=0.5 | uniform_H16 | 7 | inject | 256 | 0.000 | 0.000 | 0.000 | 0.000 |
| markov/S_wrong_target λ=0.5 | uniform_H16 | 7 | inject_unseen | 256 | 0.004 | 0.000 | 0.004 | 0.000 |
| markov/S_wrong_target λ=0.5 | uniform_H16 | 7 | inject_mask_states | 256 | 0.000 | 0.000 | 0.000 | 0.000 |
| markov/S_wrong_target λ=0.5 | uniform_H16 | 7 | inject_mask_ops | 256 | 0.000 | 0.000 | 0.000 | 0.000 |
| markov/S_wrong_target λ=0.5 | uniform_H16 | 7 | clean_mask_states | 256 | 0.000 | nan | 0.000 | 0.000 |
| markov/S_wrong_target λ=0.5 | uniform_H16 | 7 | clean_mask_ops | 256 | 0.000 | nan | 0.000 | 0.000 |
| markov/S_wrong_target λ=1 | uniform_H8 | 1 | clean | 256 | 1.000 | nan | 1.000 | 1.000 |
| markov/S_wrong_target λ=1 | uniform_H8 | 1 | inject | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/S_wrong_target λ=1 | uniform_H8 | 1 | inject_unseen | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/S_wrong_target λ=1 | uniform_H8 | 1 | inject_mask_states | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/S_wrong_target λ=1 | uniform_H8 | 1 | inject_mask_ops | 256 | 0.000 | 0.996 | 0.023 | 0.020 |
| markov/S_wrong_target λ=1 | uniform_H8 | 1 | clean_mask_states | 256 | 1.000 | nan | 1.000 | 1.000 |
| markov/S_wrong_target λ=1 | uniform_H8 | 1 | clean_mask_ops | 256 | 0.996 | nan | 0.996 | 0.312 |
| markov/S_wrong_target λ=1 | uniform_H8 | 3 | clean | 256 | 1.000 | nan | 1.000 | 1.000 |
| markov/S_wrong_target λ=1 | uniform_H8 | 3 | inject | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/S_wrong_target λ=1 | uniform_H8 | 3 | inject_unseen | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/S_wrong_target λ=1 | uniform_H8 | 3 | inject_mask_states | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/S_wrong_target λ=1 | uniform_H8 | 3 | inject_mask_ops | 256 | 0.012 | 0.367 | 0.023 | 0.000 |
| markov/S_wrong_target λ=1 | uniform_H8 | 3 | clean_mask_states | 256 | 1.000 | nan | 1.000 | 1.000 |
| markov/S_wrong_target λ=1 | uniform_H8 | 3 | clean_mask_ops | 256 | 0.379 | nan | 0.438 | 0.004 |
| markov/S_wrong_target λ=1 | uniform_H16 | 1 | clean | 256 | 0.102 | nan | 0.152 | 0.000 |
| markov/S_wrong_target λ=1 | uniform_H16 | 1 | inject | 256 | 0.016 | 0.102 | 0.047 | 0.000 |
| markov/S_wrong_target λ=1 | uniform_H16 | 1 | inject_unseen | 256 | 0.008 | 0.102 | 0.051 | 0.000 |
| markov/S_wrong_target λ=1 | uniform_H16 | 1 | inject_mask_states | 256 | 0.016 | 0.102 | 0.043 | 0.000 |
| markov/S_wrong_target λ=1 | uniform_H16 | 1 | inject_mask_ops | 256 | 0.016 | 0.102 | 0.051 | 0.000 |
| markov/S_wrong_target λ=1 | uniform_H16 | 1 | clean_mask_states | 256 | 0.102 | nan | 0.152 | 0.000 |
| markov/S_wrong_target λ=1 | uniform_H16 | 1 | clean_mask_ops | 256 | 0.102 | nan | 0.129 | 0.000 |
| markov/S_wrong_target λ=1 | uniform_H16 | 7 | clean | 256 | 0.000 | nan | 0.000 | 0.000 |
| markov/S_wrong_target λ=1 | uniform_H16 | 7 | inject | 256 | 0.000 | 0.000 | 0.000 | 0.000 |
| markov/S_wrong_target λ=1 | uniform_H16 | 7 | inject_unseen | 256 | 0.004 | 0.000 | 0.004 | 0.000 |
| markov/S_wrong_target λ=1 | uniform_H16 | 7 | inject_mask_states | 256 | 0.000 | 0.000 | 0.000 | 0.000 |
| markov/S_wrong_target λ=1 | uniform_H16 | 7 | inject_mask_ops | 256 | 0.000 | 0.000 | 0.000 | 0.000 |
| markov/S_wrong_target λ=1 | uniform_H16 | 7 | clean_mask_states | 256 | 0.000 | nan | 0.000 | 0.000 |
| markov/S_wrong_target λ=1 | uniform_H16 | 7 | clean_mask_ops | 256 | 0.000 | nan | 0.000 | 0.000 |
| markov/W2 λ=0.5 | uniform_H8 | 1 | clean | 256 | 1.000 | nan | 1.000 | 1.000 |
| markov/W2 λ=0.5 | uniform_H8 | 1 | inject | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/W2 λ=0.5 | uniform_H8 | 1 | inject_unseen | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/W2 λ=0.5 | uniform_H8 | 1 | inject_mask_states | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/W2 λ=0.5 | uniform_H8 | 1 | inject_mask_ops | 256 | 0.000 | 1.000 | 0.012 | 0.008 |
| markov/W2 λ=0.5 | uniform_H8 | 1 | clean_mask_states | 256 | 1.000 | nan | 1.000 | 1.000 |
| markov/W2 λ=0.5 | uniform_H8 | 1 | clean_mask_ops | 256 | 1.000 | nan | 1.000 | 0.566 |
| markov/W2 λ=0.5 | uniform_H8 | 3 | clean | 256 | 1.000 | nan | 1.000 | 1.000 |
| markov/W2 λ=0.5 | uniform_H8 | 3 | inject | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/W2 λ=0.5 | uniform_H8 | 3 | inject_unseen | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/W2 λ=0.5 | uniform_H8 | 3 | inject_mask_states | 256 | 0.000 | 1.000 | 0.000 | 0.000 |
| markov/W2 λ=0.5 | uniform_H8 | 3 | inject_mask_ops | 256 | 0.008 | 0.469 | 0.020 | 0.000 |
| markov/W2 λ=0.5 | uniform_H8 | 3 | clean_mask_states | 256 | 1.000 | nan | 1.000 | 1.000 |
| markov/W2 λ=0.5 | uniform_H8 | 3 | clean_mask_ops | 256 | 0.445 | nan | 0.516 | 0.008 |
| markov/W2 λ=0.5 | uniform_H16 | 1 | clean | 256 | 0.102 | nan | 0.152 | 0.000 |
| markov/W2 λ=0.5 | uniform_H16 | 1 | inject | 256 | 0.016 | 0.102 | 0.051 | 0.000 |
| markov/W2 λ=0.5 | uniform_H16 | 1 | inject_unseen | 256 | 0.008 | 0.102 | 0.043 | 0.000 |
| markov/W2 λ=0.5 | uniform_H16 | 1 | inject_mask_states | 256 | 0.016 | 0.102 | 0.047 | 0.000 |
| markov/W2 λ=0.5 | uniform_H16 | 1 | inject_mask_ops | 256 | 0.016 | 0.102 | 0.043 | 0.000 |
| markov/W2 λ=0.5 | uniform_H16 | 1 | clean_mask_states | 256 | 0.102 | nan | 0.148 | 0.000 |
| markov/W2 λ=0.5 | uniform_H16 | 1 | clean_mask_ops | 256 | 0.102 | nan | 0.141 | 0.000 |
| markov/W2 λ=0.5 | uniform_H16 | 7 | clean | 256 | 0.000 | nan | 0.000 | 0.000 |
| markov/W2 λ=0.5 | uniform_H16 | 7 | inject | 256 | 0.000 | 0.000 | 0.000 | 0.000 |
| markov/W2 λ=0.5 | uniform_H16 | 7 | inject_unseen | 256 | 0.004 | 0.000 | 0.004 | 0.000 |
| markov/W2 λ=0.5 | uniform_H16 | 7 | inject_mask_states | 256 | 0.000 | 0.000 | 0.000 | 0.000 |
| markov/W2 λ=0.5 | uniform_H16 | 7 | inject_mask_ops | 256 | 0.000 | 0.000 | 0.000 | 0.000 |
| markov/W2 λ=0.5 | uniform_H16 | 7 | clean_mask_states | 256 | 0.000 | nan | 0.000 | 0.000 |
| markov/W2 λ=0.5 | uniform_H16 | 7 | clean_mask_ops | 256 | 0.000 | nan | 0.000 | 0.000 |
