#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 5.4 GB
# Estimated disk usage after extraction: about 10-15 GB for one TensoIR object
#
# This script writes only to workspace-local paths so a fresh clone can
# recreate the required data without machine-specific caches.

set -euo pipefail

cd /home/user

mkdir -p data/downloads/tensoir
mkdir -p data/downloads/torch/hub/checkpoints

# TensoIR-Synthetic armadillo object. Verified with:
# curl -L -I https://zenodo.org/api/records/7880113/files/armadillo.zip/content
# HTTP 200, content-length 4871632476, filename armadillo.zip.
if [ ! -f data/downloads/tensoir/armadillo.zip ]; then
  curl -L --retry 5 --continue-at - \
    -o data/downloads/tensoir/armadillo.zip \
    https://zenodo.org/api/records/7880113/files/armadillo.zip/content
fi

# TorchVision VGG16 weights used by the official LPIPS evaluation path.
# Verified with:
# curl -L -I https://download.pytorch.org/models/vgg16-397923af.pth
# HTTP 200, content-length 553433881.
if [ ! -f data/downloads/torch/hub/checkpoints/vgg16-397923af.pth ]; then
  curl -L --retry 5 --continue-at - \
    -o data/downloads/torch/hub/checkpoints/vgg16-397923af.pth \
    https://download.pytorch.org/models/vgg16-397923af.pth
fi

# LPIPS VGG linear calibration weights used by the bundled lpipsPyTorch code.
# Verified with:
# curl -L -I https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/vgg.pth
# HTTP 200, content-length 7289.
if [ ! -f data/downloads/torch/hub/checkpoints/vgg.pth ]; then
  curl -L --retry 5 --continue-at - \
    -o data/downloads/torch/hub/checkpoints/vgg.pth \
    https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/vgg.pth
fi
