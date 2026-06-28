# Qwen End-to-End Replay Quality Debug

This validates the offline benchmark quality path against the score-distribution replay and Triton output replay assumptions. It is not a generation-time benchmark.

## Full Baseline Consistency

| target_dim | full_scores | full_probs | full_output | output_max_err | probs_max_err |
| ---: | --- | --- | --- | ---: | ---: |
| 600 | (512, 512) | (512, 512) | (512, 64) | 0.000e+00 | 0.000e+00 |
| 650 | (512, 512) | (512, 512) | (512, 64) | 0.000e+00 | 0.000e+00 |
| 700 | (512, 512) | (512, 512) | (512, 64) | 0.000e+00 | 0.000e+00 |

## Candidate Construction And Monotonicity

| target_dim | candidate_indices | candidate_scores | assigned_min | assigned_mean | assigned_max | total_candidates | candidate_dim | k0 | k8 | k32 | k128 | k256 |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 600 | (512, 256) | (512, 256) | 3 | 87.99 | 256 | 45053 | 599.99 | 0.031 | 0.107 | 0.375 | 0.387 | 0.100 |
| 650 | (512, 256) | (512, 256) | 5 | 138.00 | 256 | 70655 | 650.00 | 0.003 | 0.035 | 0.199 | 0.499 | 0.264 |
| 700 | (512, 256) | (512, 256) | 17 | 187.99 | 256 | 96250 | 699.99 | 0.000 | 0.015 | 0.076 | 0.369 | 0.540 |

Average assigned top-k monotonic: `True`.
Total refined candidates monotonic: `True`.

## Kernel Consistency

| target_dim | bucket_refine_max_err | bucket_refine_mean_err | softmax_v_max_err | softmax_v_mean_err |
| ---: | ---: | ---: | ---: | ---: |
| 600 | 0.000e+00 | 0.000e+00 | 9.065e-07 | 2.252e-08 |
| 650 | 0.000e+00 | 0.000e+00 | 9.978e-07 | 2.632e-08 |
| 700 | 0.000e+00 | 0.000e+00 | 1.132e-06 | 2.668e-08 |

## Quality Metric Consistency

| target_dim | candidate_pytorch_mse | candidate_triton_mse | candidate_only_kl | candidate_only_top1_flip | full_score_replay_mse | full_score_replay_kl | full_score_replay_top1_flip |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 600 | 0.002661 | 0.002661 | 6.300951 | 0.751139 | 0.002799 | 0.084195 | 0.374023 |
| 650 | 0.003874 | 0.003874 | 7.099985 | 0.797201 | 0.002798 | 0.082110 | 0.374023 |
| 700 | 0.008882 | 0.008882 | 8.957334 | 0.842773 | 0.002797 | 0.080982 | 0.374023 |