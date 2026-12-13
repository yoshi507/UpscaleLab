#!/bin/sh
# Download the bundled ONNX models and verify SHA-256.
# Models are Real-ESRGAN weights (BSD-3-Clause, © 2021 Xintao Wang),
# exported to ONNX by third parties — see NOTICE.
set -eu
cd "$(dirname "$0")/.."
mkdir -p models

fetch() {
    file="$1"; url="$2"; sha="$3"
    if [ -f "models/$file" ] && echo "$sha  models/$file" | sha256sum -c - >/dev/null 2>&1; then
        echo "OK (cached) models/$file"
        return
    fi
    echo "Downloading $file"
    curl -fL --retry 3 -o "models/$file.tmp" "$url"
    echo "$sha  models/$file.tmp" | sha256sum -c -
    mv "models/$file.tmp" "models/$file"
}

fetch realesr-general-x4v3.onnx \
    "https://huggingface.co/vlad-grig/realesr-general-x4v3-onnx/resolve/main/onnx/model.onnx" \
    "7b10e80021ec3e0ff35017ae5022791879d93a799b2e201e1010a37510202266"

fetch realesrgan-x4plus-fp16.onnx \
    "https://huggingface.co/othytenk/realesrgan-x4plus/resolve/main/realesrgan_x4plus_fp16.onnx" \
    "9c2b0750c659982c3f98ee32900def52556f945b15dd1f3b81f26baf7390e94f"

ls -lh models
