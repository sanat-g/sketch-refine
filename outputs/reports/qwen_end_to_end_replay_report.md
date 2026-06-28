# Qwen End-to-End Offline Replay Benchmark

This is offline trace replay, not generation-time integration or an end-to-end serving benchmark. Preparation is PyTorch-heavy and not fused yet.

## Full-Distribution Replay Quality

These are the main quality metrics: refined candidate scores are scattered back into the full score matrix and softmax is computed over all keys.

| bucket | target_dim | full_replay_output_mse | full_replay_attention_kl | full_replay_top1_flip | candidate_dim |
| --- | ---: | ---: | ---: | ---: | ---: |
| <=128 | 600 | 0.000921 | 0.028738 | 0.211589 | 599.97 |
| 129-256 | 600 | 0.001922 | 0.041481 | 0.264974 | 599.99 |
| 257-512 | 600 | 0.003479 | 0.084256 | 0.374023 | 600.00 |
| <=128 | 650 | 0.000921 | 0.028622 | 0.211589 | 640.00 |
| 129-256 | 650 | 0.001921 | 0.040206 | 0.264974 | 649.99 |
| 257-512 | 650 | 0.003478 | 0.082176 | 0.374023 | 649.99 |
| <=128 | 700 | 0.000921 | 0.028622 | 0.211589 | 640.00 |
| 129-256 | 700 | 0.001921 | 0.039985 | 0.264974 | 699.93 |
| 257-512 | 700 | 0.003478 | 0.081071 | 0.374023 | 700.00 |

## Candidate-Only Output Path

Separate approximation path: candidate softmax/V normalizes only over selected candidates. It validates the Triton output primitive, but candidate-only KL is not the main full-distribution quality claim.

| bucket | target_dim | candidate_only_output_mse | candidate_only_kl | candidate_only_top1_flip |
| --- | ---: | ---: | ---: | ---: |
| <=128 | 600 | 0.018214 | 20.754788 | 0.814453 |
| 129-256 | 600 | 0.005897 | 9.802442 | 0.318034 |
| 257-512 | 600 | 0.002542 | 6.353163 | 0.111816 |
| <=128 | 650 | 0.022482 | 25.211009 | 0.992188 |
| 129-256 | 650 | 0.016127 | 16.686532 | 0.655599 |
| 257-512 | 650 | 0.003978 | 7.110273 | 0.204102 |
| <=128 | 700 | 0.022482 | 25.211009 | 0.992188 |
| 129-256 | 700 | 0.027121 | 23.466654 | 0.943685 |
| 257-512 | 700 | 0.008669 | 8.967731 | 0.327311 |

## Runtime Breakdown

`adaptive_total_ms` includes unfused PyTorch preparation. `kernel_only_ms` only measures the current Triton refinement and candidate softmax/V stages. Neither number is a generation-time speedup.

| bucket | target_dim | full_ms | prep_ms | bucket_ms | softmax_v_ms | kernel_only_ms | adaptive_total_ms | speedup_vs_full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <=128 | 600 | 0.1093 | 16.4226 | 0.2607 | 0.1482 | 0.4089 | 16.8315 | 0.01 |
| 129-256 | 600 | 0.1113 | 32.0284 | 0.2770 | 0.4693 | 0.7463 | 32.7746 | 0.00 |
| 257-512 | 600 | 0.1686 | 64.0366 | 0.2802 | 0.8851 | 1.1653 | 65.2019 | 0.00 |
| <=128 | 650 | 0.1086 | 17.3251 | 0.2252 | 0.1562 | 0.3813 | 17.7064 | 0.01 |
| 129-256 | 650 | 0.1127 | 33.6964 | 0.2905 | 0.4816 | 0.7722 | 34.4686 | 0.00 |
| 257-512 | 650 | 0.1680 | 67.3162 | 0.2832 | 0.9057 | 1.1889 | 68.5051 | 0.00 |
| <=128 | 700 | 0.1057 | 17.7798 | 0.2177 | 0.1561 | 0.3738 | 18.1536 | 0.01 |
| 129-256 | 700 | 0.1100 | 34.8273 | 0.2667 | 0.4990 | 0.7657 | 35.5929 | 0.00 |
| 257-512 | 700 | 0.1671 | 70.5291 | 0.2887 | 0.9311 | 1.2198 | 71.7489 | 0.00 |

## 257-512 Token Bucket Summary

| target_dim | full_replay_mse | full_replay_kl | candidate_only_mse | full_ms | prep_ms | kernel_only_ms | adaptive_total_ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 600 | 0.003479 | 0.084256 | 0.002542 | 0.1686 | 64.0366 | 1.1653 | 65.2019 |
| 650 | 0.003478 | 0.082176 | 0.003978 | 0.1680 | 67.3162 | 1.1889 | 68.5051 |
| 700 | 0.003478 | 0.081071 | 0.008669 | 0.1671 | 70.5291 | 1.2198 | 71.7489 |
