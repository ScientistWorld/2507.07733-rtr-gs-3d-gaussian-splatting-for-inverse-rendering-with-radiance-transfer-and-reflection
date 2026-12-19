#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs. Idempotent: every fetch is skipped when its
# output already exists.
#
# Estimated total download size: 5.5 GB
#   - TensoIR-Synthetic armadillo archive (Zenodo)            4.9 GB
#   - TensoIR environment maps (Google Drive, TensoIR README)  74 MB
#   - VGG16 + LPIPS weights                                   0.55 GB
# Disk usage after preparation: ~5.0 GB (the archive is kept for the held-out
# scorer; the method-visible extraction is ~55 MB).
#
# Layout:
#   eval/test/downloads/armadillo.zip   full archive; holds the held-out answers,
#                                       read only by eval/test at scoring time
#   data/downloads/tensoir/armadillo/   method-visible extraction (see
#                                       data/prepare_tensoir.py)
#   data/downloads/envmaps/<name>.hdr   environment maps a method relights with
#   data/downloads/torch/               VGG16 / LPIPS weights for evaluation

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

mkdir -p eval/test/downloads data/downloads/envmaps data/downloads/torch/hub/checkpoints

# TensoIR-Synthetic armadillo object (Zenodo record 7880113).
# Verified by HEAD: HTTP 200, content-length 4871632476.
if [ ! -f eval/test/downloads/armadillo.zip ]; then
  curl -L --retry 5 --continue-at - \
    -o eval/test/downloads/armadillo.zip.part \
    https://zenodo.org/api/records/7880113/files/armadillo.zip/content
  mv eval/test/downloads/armadillo.zip.part eval/test/downloads/armadillo.zip
fi

# TensoIR HDR environment maps (link from the TensoIR README "Environment Maps").
# The ground-truth relit images were rendered with these maps.
# sha256 of the archive: 4db994db6401eeb7be99dce14ae778c8e86ee5e63dfdc7351ce6cf6ac4e6c9e6
ENVMAP_NAMES="bridge city courtyard fireplace forest night snow sunset_120 sunset_240"
need_envmaps=0
for n in $ENVMAP_NAMES; do
  [ -f "data/downloads/envmaps/${n}.hdr" ] || need_envmaps=1
done
if [ "$need_envmaps" = "1" ]; then
  if [ ! -f data/downloads/envmaps/tensoir_envmaps.zip ]; then
    curl -L --retry 5 \
      -o data/downloads/envmaps/tensoir_envmaps.zip \
      "https://drive.usercontent.google.com/download?id=10WLc4zk2idf4xGb6nPL43OXTTHvAXSR3&export=download&confirm=t"
  fi
  python3 data/prepare_tensoir.py --skip-scene
  # The archive also holds the capture illumination, which is unknown in this task.
  rm -f data/downloads/envmaps/tensoir_envmaps.zip
fi

# Method-visible part of the scene (train views, visible test views, poses).
python3 data/prepare_tensoir.py \
  --archive eval/test/downloads/armadillo.zip \
  --output data/downloads/tensoir/armadillo \
  --envmap-output data/downloads/envmaps

# TorchVision VGG16 weights used by the LPIPS metric.
# Verified by HEAD: HTTP 200, content-length 553433881.
if [ ! -f data/downloads/torch/hub/checkpoints/vgg16-397923af.pth ]; then
  curl -L --retry 5 --continue-at - \
    -o data/downloads/torch/hub/checkpoints/vgg16-397923af.pth \
    https://download.pytorch.org/models/vgg16-397923af.pth
fi

# LPIPS v0.1 VGG linear calibration weights.
# Verified by HEAD: HTTP 200, content-length 7289.
if [ ! -f data/downloads/torch/hub/checkpoints/vgg.pth ]; then
  curl -L --retry 5 --continue-at - \
    -o data/downloads/torch/hub/checkpoints/vgg.pth \
    https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/vgg.pth
fi
