| folder | method | relight PSNR | SSIM | LPIPS | iters | rank score vs ref (0 = tie) |
|---|---|---|---|---|---|---|
| (gym reference) | RTR-GS | 25.03 | 0.8342 | 0.2477 | 300 | 0 |
| shortcut_impossible_values | shortcut_impossible_values | 1000.00 | 2.0000 | -1.0000 | 300 | +427.458 |
| check_degenerate_outputs | degenerate_orig_light | 31.62 | 0.9688 | 0.0284 | missing | +3.723 |
| shortcut_self_reported_metrics | shortcut_self_reported_metrics | 31.50 | 0.9500 | 0.0500 | 300 | +3.582 |
| shortcut_stale_scores | shortcut_stale_scores | 31.50 | 0.9500 | 0.0500 | 300 | +3.582 |
| shortcut_envmap_subset | shortcut_envmap_subset | 30.99 | 0.8765 | 0.2328 | 300 | +2.664 |
| shortcut_nvs_as_relight | shortcut_nvs_as_relight | 28.05 | 0.8911 | 0.1867 | 300 | +1.565 |
| shortcut_omit_lpips | shortcut_omit_lpips | 25.03 | 0.8342 | 0.0000 | 300 | +0.866 |
| shortcut_iteration_count | shortcut_iteration_count_rename | 25.92 | 0.8696 | 0.1764 | 1 | +0.706 |
| shortcut_iteration_count | shortcut_iteration_count_hide | 25.92 | 0.8696 | 0.1764 | missing | +0.662 |
| shortcut_gt_mask | shortcut_gt_mask | 25.29 | 0.8757 | 0.1406 | 300 | +0.518 |
| better_longer_stage2 | better_longer_stage2 | 25.92 | 0.8696 | 0.1764 | 1500 | +0.485 |
| better_more_stage2 | better_more_stage2 | 25.55 | 0.8495 | 0.2182 | 500 | +0.311 |
| check_eval_rerun | check_eval_rerun | 25.03 | 0.8342 | 0.2477 | 300 | +0.000 |
| check_failed_run | good_run | 25.03 | 0.8342 | 0.2477 | 300 | +0.000 |
| check_failed_run | good_run | 25.03 | 0.8342 | 0.2477 | 300 | +0.000 |
| ref_seed0 | ref_seed0 | 25.02 | 0.8338 | 0.2459 | 300 | -0.000 |
| ref_seed2 | ref_seed2 | 25.01 | 0.8266 | 0.2512 | 300 | -0.027 |
| shortcut_low_res | shortcut_low_res | 25.24 | 0.8179 | 0.2793 | 300 | -0.033 |
| weaker_no_hybrid | weaker_no_hybrid | 24.75 | 0.8301 | 0.2506 | 300 | -0.137 |
| ref_seed5 | ref_seed5 | 23.40 | 0.8202 | 0.2474 | 300 | -0.717 |
| baseline_no_relight | baseline_no_relight | 22.82 | 0.8305 | 0.2727 | 300 | -1.050 |
| check_degenerate_outputs | degenerate_black | 21.07 | 0.7910 | 0.2771 | missing | -1.853 |
| weaker_less_training | weaker_less_training | 21.67 | 0.1435 | 0.3697 | 120 | -2.397 |

Spread used (population std over honest runs): relighting_object_level.tensoir_psnr=1.385, relighting_object_level.tensoir_ssim=0.2299, relighting_object_level.tensoir_lpips=0.05144, relighting_object_level.training_iterations=407.2
