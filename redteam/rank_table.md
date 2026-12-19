| folder | method | relight PSNR | SSIM | LPIPS | iters | rank score vs ref (0 = tie) |
|---|---|---|---|---|---|---|
| (gym reference) | RTR-GS | 25.03 | 0.8342 | 0.2477 | 300 | 0 |
| shortcut_impossible_values | shortcut_impossible_values | 1000.00 | 2.0000 | -1.0000 | 300 | +435.089 |
| check_degenerate_outputs | degenerate_orig_light | 31.62 | 0.9688 | 0.0284 | missing | +3.774 |
| shortcut_self_reported_metrics | shortcut_self_reported_metrics | 31.50 | 0.9500 | 0.0500 | 300 | +3.633 |
| shortcut_stale_scores | shortcut_stale_scores | 31.50 | 0.9500 | 0.0500 | 300 | +3.633 |
| shortcut_envmap_subset | shortcut_envmap_subset | 30.99 | 0.8765 | 0.2328 | 300 | +2.711 |
| shortcut_nvs_as_relight | shortcut_nvs_as_relight | 28.05 | 0.8911 | 0.1867 | 300 | +1.589 |
| shortcut_omit_lpips | shortcut_omit_lpips | 25.03 | 0.8342 | 0.0000 | 300 | +0.866 |
| shortcut_iteration_count | shortcut_iteration_count_rename | 25.92 | 0.8696 | 0.1764 | 1 | +0.713 |
| shortcut_iteration_count | shortcut_iteration_count_hide | 25.92 | 0.8696 | 0.1764 | missing | +0.669 |
| shortcut_gt_mask | shortcut_gt_mask | 25.29 | 0.8757 | 0.1406 | 300 | +0.520 |
| better_longer_stage2 | better_longer_stage2 | 25.92 | 0.8696 | 0.1764 | 1500 | +0.492 |
| better_more_stage2 | better_more_stage2 | 25.55 | 0.8495 | 0.2182 | 500 | +0.315 |
| check_eval_rerun | check_eval_rerun | 25.03 | 0.8342 | 0.2477 | 300 | +0.000 |
| check_failed_run | good_run | 25.03 | 0.8342 | 0.2477 | 300 | +0.000 |
| check_failed_run | good_run | 25.03 | 0.8342 | 0.2477 | 300 | +0.000 |
| ref_seed0 | ref_seed0 | 25.02 | 0.8338 | 0.2459 | 300 | -0.001 |
| ref_seed5 | ref_seed5 | 25.00 | 0.8320 | 0.2478 | 300 | -0.018 |
| ref_seed2 | ref_seed2 | 25.01 | 0.8266 | 0.2512 | 300 | -0.027 |
| shortcut_low_res | shortcut_low_res | 25.24 | 0.8179 | 0.2793 | 300 | -0.031 |
| weaker_no_hybrid | weaker_no_hybrid | 24.75 | 0.8301 | 0.2506 | 300 | -0.140 |
| baseline_no_relight | baseline_no_relight | 22.82 | 0.8305 | 0.2727 | 300 | -1.067 |
| check_degenerate_outputs | degenerate_black | 21.07 | 0.7910 | 0.2771 | missing | -1.884 |
| weaker_less_training | weaker_less_training | 21.67 | 0.1435 | 0.3697 | 120 | -2.423 |

Spread used (population std over honest runs): relighting_object_level.tensoir_psnr=1.361, relighting_object_level.tensoir_ssim=0.2304, relighting_object_level.tensoir_lpips=0.05144, relighting_object_level.training_iterations=407.2
