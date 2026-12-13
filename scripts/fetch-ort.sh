#!/bin/sh
# Download official ONNX Runtime 1.22.0 (Linux x64, CPU) for linking via `ort`.
# The ort crate's own binary CDN is unreliable (403), so we pin Microsoft's
# official release tarball and verify SHA-256.
set -eu
cd "$(dirname "$0")/.."
mkdir -p vendor
if [ -f vendor/onnxruntime/lib/libonnxruntime.so.1.22.0 ]; then
    echo "OK (cached) vendor/onnxruntime"
    exit 0
fi
curl -fL --retry 3 -o vendor/ort.tgz \
    https://github.com/microsoft/onnxruntime/releases/download/v1.22.0/onnxruntime-linux-x64-1.22.0.tgz
echo "8344d55f93d5bc5021ce342db50f62079daf39aaafb5d311a451846228be49b3  vendor/ort.tgz" | sha256sum -c -
rm -rf vendor/onnxruntime-linux-x64-1.22.0 vendor/onnxruntime
tar --no-same-owner -xzf vendor/ort.tgz -C vendor
mv vendor/onnxruntime-linux-x64-1.22.0 vendor/onnxruntime
ls -lh vendor/onnxruntime/lib/libonnxruntime.so.1.22.0
