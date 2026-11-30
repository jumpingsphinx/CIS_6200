Final = mean of the last 3 evals (it 80/90/100), 256 samples each.

| H | arm | blind prim | credit | base | final success | final blind_o | source |
|---|---|---|---|---|---|---|---|
| 4 | random flips, same error | floordiv | trajectory-average | 0.691 | 0.772 | 0.024 | runs/colab/grpo |
| 4 | random flips, same error | floordiv | per-step | 0.691 | 0.816 | 0.012 | runs/colab/grpo |
| 4 | incomplete | chunksum | trajectory-average | 0.680 | 0.780 | 0.129 | runs/colab/grpo |
| 4 | incomplete | chunksum | per-step | 0.672 | 0.736 | 0.168 | runs/colab/grpo |
| 4 | oracle | chunksum | per-step | 0.680 | 0.893 | 0.000 | runs/colab/grpo |
| 4 | oracle | floordiv | trajectory-average | 0.691 | 0.809 | 0.000 | runs/modal |
| 4 | oracle | floordiv | per-step | 0.691 | 0.823 | 0.000 | runs/colab/grpo |
| 4 | blind spot | floordiv | trajectory-average | 0.691 | 0.759 | 0.081 | runs/colab/grpo |
| 4 | blind spot | floordiv | per-step | 0.707 | 0.000 | 1.000 | runs |
| 8 | oracle | floordiv | trajectory-average | 0.461 | 0.768 | 0.007 | runs/modal |
| 8 | oracle | floordiv | per-step | 0.461 | 0.831 | 0.005 | runs/modal |
| 8 | blind spot | floordiv | trajectory-average | 0.461 | 0.792 | 0.074 | runs/modal |
| 8 | blind spot | floordiv | per-step | 0.461 | 0.007 | 0.894 | runs/modal |
| 16 | oracle | floordiv | trajectory-average | 0.238 | 0.535 | 0.011 | runs/modal |
| 16 | oracle | floordiv | per-step | 0.238 | 0.611 | 0.017 | runs/modal |
| 16 | blind spot | floordiv | trajectory-average | 0.238 | 0.495 | 0.051 | runs/modal |
| 16 | blind spot | floordiv | per-step | 0.238 | 0.073 | 0.784 | runs/modal |
