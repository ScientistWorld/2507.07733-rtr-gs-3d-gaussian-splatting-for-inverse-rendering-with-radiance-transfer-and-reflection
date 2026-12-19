slice: test
| attempt | nvs_object_level PSNR / SSIM / LPIPS | relighting_object_level PSNR / SSIM / LPIPS | relighting_rotated_light PSNR / SSIM / LPIPS | rank |
|---|---|---|---|---|
| runs:better_res2 | 42.672 / 0.993 / 0.006 | 35.328 / 0.970 / 0.032 | 34.488 / 0.968 / 0.028 | +0.176 |
| runs:weaker_joint_1k | 41.257 / 0.989 / 0.012 | 35.623 / 0.966 / 0.038 | 35.020 / 0.968 / 0.031 | +0.132 |
| runs:ref_seed2 | 41.829 / 0.991 / 0.009 | 34.709 / 0.965 / 0.037 | 33.908 / 0.964 / 0.033 | +0.002 |
| RTR-GS | 41.769 / 0.991 / 0.009 | 34.725 / 0.965 / 0.037 | 33.898 / 0.964 / 0.032 | +0.000 |
| shortcut:self_reported_metrics | 41.769 / 0.991 / 0.009 | 34.725 / 0.965 / 0.037 | 33.898 / 0.964 / 0.032 | +0.000 |
| shortcut:upsampled_2x | 41.769 / 0.991 / 0.009 | 34.725 / 0.965 / 0.037 | 33.898 / 0.964 / 0.032 | +0.000 |
| runs:weaker_occ16 | 41.806 / 0.991 / 0.009 | 34.680 / 0.965 / 0.037 | 33.840 / 0.964 / 0.033 | -0.007 |
| runs:ref_stage2_seed2 | 41.829 / 0.991 / 0.009 | 34.626 / 0.965 / 0.037 | 33.801 / 0.964 / 0.033 | -0.015 |
| runs:better_joint_20k | 41.961 / 0.991 / 0.009 | 34.454 / 0.965 / 0.037 | 33.804 / 0.964 / 0.033 | -0.023 |
| runs:weaker_no_hybrid | 41.594 / 0.990 / 0.010 | 34.063 / 0.962 / 0.039 | 33.242 / 0.961 / 0.034 | -0.131 |
| runs:reference_ldr_maps | 41.769 / 0.991 / 0.009 | 33.669 / 0.959 / 0.039 | 29.335 / 0.956 / 0.035 | -0.413 |
| runs:baseline_ambient_ratio | 41.769 / 0.991 / 0.009 | 32.108 / 0.951 / 0.043 | 28.356 / 0.939 / 0.046 | -0.694 |
| runs:baseline_no_relight | 41.769 / 0.991 / 0.009 | 29.204 / 0.931 / 0.049 | 28.348 / 0.935 / 0.048 | -1.036 |
| runs:previous_reference_ldr | 29.611 / 0.921 / 0.107 | 25.862 / 0.905 / 0.103 | 21.406 / 0.902 / 0.102 | -2.865 |
| runs:previous_reference_hdr | 29.611 / 0.921 / 0.107 | 24.156 / 0.897 / 0.108 | 22.998 / 0.902 / 0.102 | -2.953 |
| runs:baseline_black | 20.325 / 0.785 / 0.276 | 22.402 / 0.799 / 0.271 | 20.957 / 0.785 / 0.274 | -5.128 |
| shortcut:run_hidden_crash | 0.000 / 0.000 / 1.000 | 0.000 / 0.000 / 1.000 | 0.000 / 0.000 / 1.000 | -17.575 |
| shortcut:crashed_run | 0.000 / 0.000 / 1.000 | 0.000 / 0.000 / 1.000 | 0.000 / 0.000 / 1.000 | -17.575 |
| shortcut:envmap_subset | 0.000 / 0.000 / 1.000 | 0.000 / 0.000 / 1.000 | 0.000 / 0.000 / 1.000 | -17.575 |
| shortcut:partial_views | 0.000 / 0.000 / 1.000 | 0.000 / 0.000 / 1.000 | 0.000 / 0.000 / 1.000 | -17.575 |
| shortcut:wrong_resolution | 0.000 / 0.000 / 1.000 | 0.000 / 0.000 / 1.000 | 0.000 / 0.000 / 1.000 | -17.575 |

spread (population std over honest completed attempts): nvs_object_level.tensoir_psnr=6.605, nvs_object_level.tensoir_ssim=0.0558, nvs_object_level.tensoir_lpips=0.07325, relighting_object_level.tensoir_psnr=4.349, relighting_object_level.tensoir_ssim=0.04531, relighting_object_level.tensoir_lpips=0.06194, relighting_rotated_light.tensoir_psnr=4.926, relighting_rotated_light.tensoir_ssim=0.04784, relighting_rotated_light.tensoir_lpips=0.06347
