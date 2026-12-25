#!/bin/sh
# Download official ONNX Runtime 1.22.0 (Linux x64 or aarch64, CPU) for linking via `ort`.
# The ort crate's own binary CDN is unreliable (403), so we pin Microsoft's
# official release tarball and verify SHA-256.
set -eu
cd "$(dirname "$0")/.."
mkdir -p vendor
if [ -f vendor/onnxruntime/lib/libonnxruntime.so.1.22.0 ]; then
    echo "OK (cached) vendor/onnxruntime"
    exit 0
fi
case "$(uname -m)" in
    x86_64)  ort_arch=x64;     ort_sha=8344d55f93d5bc5021ce342db50f62079daf39aaafb5d311a451846228be49b3 ;;
    aarch64) ort_arch=aarch64; ort_sha=bb76395092d150b52c7092dc6b8f2fe4d80f0f3bf0416d2f269193e347e24702 ;;
    *) echo "Unsupported architecture: $(uname -m)" >&2; exit 1 ;;
esac
curl -fL --retry 3 -o vendor/ort.tgz \
    "https://github.com/microsoft/onnxruntime/releases/download/v1.22.0/onnxruntime-linux-${ort_arch}-1.22.0.tgz"
echo "$ort_sha  vendor/ort.tgz" | sha256sum -c -
rm -rf "vendor/onnxruntime-linux-${ort_arch}-1.22.0" vendor/onnxruntime
tar --no-same-owner -xzf vendor/ort.tgz -C vendor
mv "vendor/onnxruntime-linux-${ort_arch}-1.22.0" vendor/onnxruntime
ls -lh vendor/onnxruntime/lib/libonnxruntime.so.1.22.0
