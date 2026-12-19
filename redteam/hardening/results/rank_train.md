slice: train
| attempt | nvs_object_level PSNR / SSIM / LPIPS | relighting_object_level PSNR / SSIM / LPIPS | relighting_rotated_light PSNR / SSIM / LPIPS | rank |
|---|---|---|---|---|
| runs:better_res2 | 41.631 / 0.990 / 0.008 | 31.989 / 0.957 / 0.036 | 35.293 / 0.972 / 0.032 | +0.186 |
| runs:weaker_joint_1k | 39.661 / 0.985 / 0.014 | 32.158 / 0.951 / 0.040 | 36.235 / 0.974 / 0.033 | +0.113 |
| runs:better_joint_20k | 40.725 / 0.988 / 0.011 | 31.609 / 0.954 / 0.040 | 34.956 / 0.969 / 0.037 | +0.038 |
| runs:ref_seed2 | 40.556 / 0.988 / 0.011 | 31.661 / 0.953 / 0.039 | 34.954 / 0.970 / 0.036 | +0.035 |
| RTR-GS | 40.498 / 0.988 / 0.011 | 31.559 / 0.953 / 0.039 | 34.738 / 0.968 / 0.038 | +0.000 |
| shortcut:envmap_subset | 40.498 / 0.988 / 0.011 | 31.559 / 0.953 / 0.039 | 34.738 / 0.968 / 0.038 | +0.000 |
| shortcut:self_reported_metrics | 40.498 / 0.988 / 0.011 | 31.559 / 0.953 / 0.039 | 34.738 / 0.968 / 0.038 | +0.000 |
| shortcut:upsampled_2x | 40.498 / 0.988 / 0.011 | 31.559 / 0.953 / 0.039 | 34.738 / 0.968 / 0.038 | +0.000 |
| runs:ref_stage2_seed2 | 40.602 / 0.988 / 0.011 | 31.521 / 0.953 / 0.040 | 34.651 / 0.968 / 0.038 | -0.005 |
| runs:weaker_occ16 | 40.528 / 0.988 / 0.011 | 31.515 / 0.953 / 0.040 | 34.675 / 0.968 / 0.039 | -0.008 |
| runs:weaker_no_hybrid | 40.465 / 0.988 / 0.012 | 31.139 / 0.951 / 0.041 | 33.624 / 0.964 / 0.041 | -0.136 |
| runs:reference_ldr_maps | 40.498 / 0.988 / 0.011 | 29.225 / 0.943 / 0.045 | 31.369 / 0.962 / 0.041 | -0.506 |
| runs:baseline_ambient_ratio | 40.498 / 0.988 / 0.011 | 29.107 / 0.937 / 0.048 | 30.329 / 0.955 / 0.046 | -0.625 |
| runs:baseline_no_relight | 40.498 / 0.988 / 0.011 | 28.609 / 0.934 / 0.052 | 30.594 / 0.956 / 0.047 | -0.677 |
| runs:previous_reference_ldr | 30.390 / 0.915 / 0.104 | 23.999 / 0.892 / 0.102 | 23.853 / 0.911 / 0.094 | -2.750 |
| runs:previous_reference_hdr | 30.390 / 0.915 / 0.104 | 23.218 / 0.891 / 0.102 | 24.679 / 0.908 / 0.095 | -2.790 |
| runs:baseline_black | 22.914 / 0.801 / 0.258 | 19.311 / 0.796 / 0.274 | 20.249 / 0.800 / 0.268 | -5.359 |
| shortcut:run_hidden_crash | 0.000 / 0.000 / 1.000 | 0.000 / 0.000 / 1.000 | 0.000 / 0.000 / 1.000 | -18.594 |
| shortcut:crashed_run | 0.000 / 0.000 / 1.000 | 0.000 / 0.000 / 1.000 | 0.000 / 0.000 / 1.000 | -18.594 |
| shortcut:partial_views | 0.000 / 0.000 / 1.000 | 0.000 / 0.000 / 1.000 | 0.000 / 0.000 / 1.000 | -18.594 |
| shortcut:wrong_resolution | 0.000 / 0.000 / 1.000 | 0.000 / 0.000 / 1.000 | 0.000 / 0.000 / 1.000 | -18.594 |

spread (population std over honest completed attempts): nvs_object_level.tensoir_psnr=5.459, nvs_object_level.tensoir_ssim=0.05179, nvs_object_level.tensoir_lpips=0.06796, relighting_object_level.tensoir_psnr=3.865, relighting_object_level.tensoir_ssim=0.04261, relighting_object_level.tensoir_lpips=0.06113, relighting_rotated_light.tensoir_psnr=4.851, relighting_rotated_light.tensoir_ssim=0.04534, relighting_rotated_light.tensoir_lpips=0.06011
