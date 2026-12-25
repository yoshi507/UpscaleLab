#!/bin/sh
# Download the GPU (Vulkan) inference engine + ncnn models.
#
# Why not ONNX Runtime GPU? ORT 1.22's Linux GPU tarball is 227 MB, CUDA-only
# (NVIDIA + system CUDA 12/cuDNN 9), and its WebGPU EP is not in the 1.22
# native Linux build. The Real-ESRGAN ncnn-Vulkan executable is 11 MB, covers
# Intel/AMD/NVIDIA Vulkan GPUs, and needs only the system Vulkan loader
# (libvulkan.so.1). CPU-only machines never run it — UpscaleLab falls back
# to the ONNX CPU path.
#
# Everything is SHA-256 pinned. Models are Real-ESRGAN weights (BSD-3-Clause,
# (c) 2021 Xintao Wang) — see NOTICE.
set -eu
cd "$(dirname "$0")/.."
mkdir -p vendor/gpu models-ncnn

# Upstream Real-ESRGAN ncnn-Vulkan prebuilt is x86_64-only (no aarch64
# build is published). On arm64 (Raspberry Pi) skip the GPU sidecar:
# UpscaleLab detects the missing sidecar and uses the ONNX CPU path.
if [ "$(uname -m)" != "x86_64" ]; then
    echo "Skipping ncnn-Vulkan GPU engine on $(uname -m): upstream prebuilt is x86_64-only; CPU path will be used."
    exit 0
fi

NCNN_ZIP_SHA="e5aa6eb131234b87c0c51f82b89390f5e3e642b7b70f2b9bbe95b6a285a40c96"
GENERAL_BIN_SHA="85ee266b632a765a725425ba6a5620c088c8aa2939a03063b2d83b3462724cc1"
GENERAL_PARAM_SHA="46ffabec2494ec8fb2b4bd45622ea0d54ac2022fa9db3666e013d3f6b44d1ba3"

if [ -x vendor/gpu/realesrgan-ncnn-vulkan ] \
   && [ -f models-ncnn/realesrgan-x4plus.bin ] \
   && [ -f models-ncnn/realesr-general-x4v3.bin ]; then
    echo "OK (cached) vendor/gpu + models-ncnn"
    exit 0
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM

echo "Downloading realesrgan-ncnn-vulkan (ubuntu)…"
curl -fL --retry 3 -o "$tmp/ncnn.zip" \
    https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-ubuntu.zip
echo "$NCNN_ZIP_SHA  $tmp/ncnn.zip" | sha256sum -c -
python3 - "$tmp" <<'PY'
import sys, zipfile, pathlib
tmp = pathlib.Path(sys.argv[1])
z = zipfile.ZipFile(tmp / "ncnn.zip")
for name in ["realesrgan-ncnn-vulkan",
             "models/realesrgan-x4plus.bin",
             "models/realesrgan-x4plus.param"]:
    z.extract(name, tmp)
PY
install -m 0755 "$tmp/realesrgan-ncnn-vulkan" vendor/gpu/realesrgan-ncnn-vulkan
# Strip symbols if possible — keeps the package smaller, binary still works.
strip vendor/gpu/realesrgan-ncnn-vulkan 2>/dev/null || true
install -m 0644 "$tmp/models/realesrgan-x4plus.bin" models-ncnn/
install -m 0644 "$tmp/models/realesrgan-x4plus.param" models-ncnn/

# Light-mode GPU model: same general-x4v3 weights as the ONNX Light model,
# converted to ncnn format (data -> output blobs, SRVGGNetCompact).
fetch() {
    file="$1"; url="$2"; sha="$3"
    curl -fL --retry 3 -o "models-ncnn/$file.tmp" "$url"
    echo "$sha  models-ncnn/$file.tmp" | sha256sum -c -
    mv "models-ncnn/$file.tmp" "models-ncnn/$file"
}
fetch realesr-general-x4v3.bin \
    "https://huggingface.co/aigchacker/realesrgan-x4/resolve/main/RealESRGAN_General_x4_v3.bin" \
    "$GENERAL_BIN_SHA"
fetch realesr-general-x4v3.param \
    "https://huggingface.co/aigchacker/realesrgan-x4/resolve/main/RealESRGAN_General_x4_v3.param" \
    "$GENERAL_PARAM_SHA"

ls -lh vendor/gpu models-ncnn
