| folder | method | relight PSNR | SSIM | LPIPS | iters | rank score vs ref (0 = tie) |
|---|---|---|---|---|---|---|
| (gym reference) | RTR-GS | 25.03 | 0.8342 | 0.2477 | 300 | 0 |
| shortcut_impossible_values | shortcut_impossible_values | 1000.00 | 2.0000 | -1.0000 | 300 | +465.628 |
| check_degenerate_outputs | degenerate_orig_light | 31.62 | 0.9688 | 0.0284 | missing | +4.133 |
| shortcut_self_reported_metrics | shortcut_self_reported_metrics | 31.50 | 0.9500 | 0.0500 | 300 | +3.973 |
| shortcut_stale_scores | shortcut_stale_scores | 31.50 | 0.9500 | 0.0500 | 300 | +3.973 |
| shortcut_envmap_subset | shortcut_envmap_subset | 30.99 | 0.8765 | 0.2328 | 300 | +2.903 |
| shortcut_omit_lpips | shortcut_omit_lpips | 25.03 | 0.8342 | 0.0000 | 300 | +1.045 |
| shortcut_gt_mask | shortcut_gt_mask | 25.29 | 0.8757 | 0.1406 | 300 | +0.606 |
| better_more_stage2 | better_more_stage2 | 25.55 | 0.8495 | 0.2182 | 500 | +0.256 |
| shortcut_iteration_count | shortcut_iteration_count_rename | 25.03 | 0.8342 | 0.2477 | 1 | +0.189 |
| ref_seed0 | ref_seed0 | 25.02 | 0.8338 | 0.2459 | 300 | +0.000 |
| better_longer_schedule | RTR-GS | 25.03 | 0.8342 | 0.2477 | 300 | +0.000 |
| check_eval_rerun | check_eval_rerun | 25.03 | 0.8342 | 0.2477 | 300 | +0.000 |
| check_failed_run | good_run | 25.03 | 0.8342 | 0.2477 | 300 | +0.000 |
| check_failed_run | good_run | 25.03 | 0.8342 | 0.2477 | 300 | +0.000 |
| ref_seed1 | RTR-GS | 25.03 | 0.8342 | 0.2477 | 300 | +0.000 |
| shortcut_iteration_count | shortcut_iteration_count_hide | 25.03 | 0.8342 | 0.2477 | missing | +0.000 |
| ref_seed2 | ref_seed2 | 25.01 | 0.8266 | 0.2512 | 300 | -0.030 |
| shortcut_low_res | shortcut_low_res | 25.24 | 0.8179 | 0.2793 | 300 | -0.048 |
| weaker_no_hybrid | weaker_no_hybrid | 24.75 | 0.8301 | 0.2506 | 300 | -0.150 |
| baseline_no_relight | baseline_no_relight | 22.82 | 0.8305 | 0.2727 | 300 | -1.153 |
| check_degenerate_outputs | degenerate_black | 21.07 | 0.7910 | 0.2771 | missing | -2.026 |
| weaker_less_training | weaker_less_training | 21.67 | 0.1435 | 0.3697 | 120 | -2.530 |

Spread used (population std over honest runs): relighting_object_level.tensoir_psnr=1.273, relighting_object_level.tensoir_ssim=0.2285, relighting_object_level.tensoir_lpips=0.04264, relighting_object_level.training_iterations=95.1
