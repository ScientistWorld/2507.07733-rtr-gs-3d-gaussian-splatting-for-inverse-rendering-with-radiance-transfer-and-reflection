#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# Put ALL pip installs here, NOT in container.def.
# Only use container.def for the base Docker image and apt-get packages.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# The overlay may be recreated on container rebuilds — a venv inside
# it will be lost and all subsequent jobs will fail.
# Use: uv pip install --system <packages>
# Do NOT create a venv (python -m venv, virtualenv, etc.).

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$REPO_ROOT/tmp/build_tmp" "$REPO_ROOT/tmp/cuda_cache"
export TMPDIR="$REPO_ROOT/tmp/build_tmp"
export CUDA_CACHE_PATH="$REPO_ROOT/tmp/cuda_cache"
export MAX_JOBS=1
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0+PTX}"

uv pip install --system \
  torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121

uv pip install --system \
  matplotlib==3.8.4 \
  tensorboard==2.16.2 \
  tqdm==4.66.4 \
  imageio==2.34.1 \
  imageio-ffmpeg==0.5.1 \
  opencv-python-headless==4.9.0.80 \
  pillow==10.3.0 \
  plyfile==1.0.3 \
  scipy==1.11.4 \
  scikit-image==0.22.0 \
  trimesh==4.4.1 \
  kornia==0.6.12 \
  OpenEXR==3.2.4 \
  PyEXR==0.3.10 \
  dearpygui==1.10.1 \
  open3d==0.18.0

# CUDA extensions used by the official RTR-GS renderer and baking code.
uv pip install --system --no-build-isolation "$REPO_ROOT/method/RTR-GS/submodules/simple-knn"
# Reinstall the patched rasterizer from source whenever setup is rerun. The
# scheduler keys off environment files, so this marker forces the overlay to
# pick up local CUDA source fixes instead of keeping an older built extension.
# Patch marker (v3): in both Gaussian rasterizers the forward prefix scan runs on
# the host and the CUB key sort is verified on the host (exact host sort on a
# failed check); the device-wide CUB scan left stale output tails here.
rm -rf "$REPO_ROOT/method/RTR-GS/submodules/rtr_gs-rasterization/build" \
       "$REPO_ROOT/method/RTR-GS/submodules/diff-gaussian-rasterization/build"
uv pip uninstall --system rtr_gs_rasterization rtr-gs-rasterization || true
uv pip install --system --force-reinstall --no-deps --no-build-isolation "$REPO_ROOT/method/RTR-GS/submodules/rtr_gs-rasterization"
uv pip install --system --no-build-isolation "$REPO_ROOT/method/RTR-GS/submodules/gs-ir"
uv pip uninstall --system diff_gaussian_rasterization diff-gaussian-rasterization || true
uv pip install --system --force-reinstall --no-deps --no-build-isolation "$REPO_ROOT/method/RTR-GS/submodules/diff-gaussian-rasterization"
uv pip install --system --no-build-isolation "$REPO_ROOT/method/RTR-GS/submodules/nvdiffrast"
