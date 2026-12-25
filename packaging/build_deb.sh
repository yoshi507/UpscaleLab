#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
version=$(grep -m1 '^version' "$root/Cargo.toml" | cut -d'"' -f2)
export SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH:-0}

"$root/scripts/fetch-models.sh"
"$root/scripts/fetch-ort.sh"
"$root/scripts/fetch-gpu.sh"
export ORT_LIB_LOCATION="$root/vendor/onnxruntime/lib"
export ORT_PREFER_DYNAMIC_LINK=1
(cd "$root" && cargo build --release --locked)
arch=$(dpkg --print-architecture)
file "$root/target/release/upscalelab"
case "$arch" in
    amd64) file "$root/target/release/upscalelab" | grep -q 'x86-64' ;;
    arm64) file "$root/target/release/upscalelab" | grep -q 'ARM aarch64' ;;
    *) echo "Unsupported deb architecture: $arch" >&2; exit 1 ;;
esac
max_glibc=$(objdump -T "$root/target/release/upscalelab" | grep -o 'GLIBC_[0-9.]*' | sort -V | tail -1)
echo "Highest GLIBC symbol: $max_glibc"
[ "$(printf '%s\nGLIBC_2.35\n' "$max_glibc" | sort -V | tail -1)" = "GLIBC_2.35" ] || { echo "glibc floor too new: $max_glibc" >&2; exit 1; }
file "$root/vendor/onnxruntime/lib/libonnxruntime.so.1.22.0"

stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT HUP INT TERM
install -d "$stage/DEBIAN" "$stage/usr/bin" "$stage/usr/lib/upscalelab/gpu" \
    "$stage/usr/share/applications" "$stage/usr/share/icons/hicolor/512x512/apps" \
    "$stage/usr/share/upscalelab/models" "$stage/usr/share/upscalelab/models-ncnn" \
    "$stage/usr/share/doc/upscalelab"

cat > "$stage/DEBIAN/control" <<EOF
Package: upscalelab
Version: $version
Section: graphics
Priority: optional
Architecture: $arch
Depends: libgl1, libxkbcommon0, libwayland-client0, libx11-6, libvulkan1, libgomp1
Maintainer: Oliver (yoshi507)
Description: AI image upscaler for Linux (Rust, Vulkan GPU + CPU)
 UpscaleLab enlarges images 2x/4x with Real-ESRGAN models in three modes:
 Light for old computers, Standard for everyday use and Max for highest
 quality. Uses a Vulkan GPU (Intel/AMD/NVIDIA) when available and falls
 back to CPU automatically — no GPU required.
Homepage: https://github.com/yoshi507/UpscaleLab
EOF

install -m 0755 "$root/target/release/upscalelab" "$stage/usr/lib/upscalelab/upscalelab"
# ONNX Runtime shared library copied by ort's copy-dylibs feature, if present.
for lib in "$root"/vendor/onnxruntime/lib/libonnxruntime.so.1.22.0 "$root"/vendor/onnxruntime/lib/libonnxruntime_providers_shared.so; do
    [ -e "$lib" ] && install -m 0644 "$lib" "$stage/usr/lib/upscalelab/"
done
ln -sf libonnxruntime.so.1.22.0 "$stage/usr/lib/upscalelab/libonnxruntime.so.1"
cat > "$stage/usr/bin/upscalelab" <<'EOF'
#!/bin/sh
exec env LD_LIBRARY_PATH="/usr/lib/upscalelab${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" /usr/lib/upscalelab/upscalelab "$@"
EOF
chmod 0755 "$stage/usr/bin/upscalelab"
install -m 0644 "$root/packaging/upscalelab.desktop" "$stage/usr/share/applications/upscalelab.desktop"
install -m 0644 "$root/assets/icon.png" "$stage/usr/share/icons/hicolor/512x512/apps/upscalelab.png"
install -m 0644 "$root/models/realesr-general-x4v3.onnx" "$stage/usr/share/upscalelab/models/"
install -m 0644 "$root/models/realesrgan-x4plus-fp16.onnx" "$stage/usr/share/upscalelab/models/"
if [ -x "$root/vendor/gpu/realesrgan-ncnn-vulkan" ]; then
    install -m 0755 "$root/vendor/gpu/realesrgan-ncnn-vulkan" "$stage/usr/lib/upscalelab/gpu/"
    install -m 0644 "$root/models-ncnn/realesr-general-x4v3.bin" "$root/models-ncnn/realesr-general-x4v3.param" \
        "$root/models-ncnn/realesrgan-x4plus.bin" "$root/models-ncnn/realesrgan-x4plus.param" \
        "$stage/usr/share/upscalelab/models-ncnn/"
else
    echo "No GPU sidecar for $arch; packaging CPU-only build."
fi
install -m 0644 "$root/NOTICE" "$stage/usr/share/doc/upscalelab/NOTICE"
install -m 0644 "$root/LICENSE" "$stage/usr/share/doc/upscalelab/copyright"

mkdir -p "$root/dist"
dpkg-deb --build --root-owner-group "$stage" "$root/dist/upscalelab_${version}_${arch}.deb"
dpkg-deb -f "$root/dist/upscalelab_${version}_${arch}.deb" Package Version Architecture Depends
printf 'Built %s\n' "$root/dist/upscalelab_${version}_${arch}.deb"
ls -lh "$root/dist/upscalelab_${version}_${arch}.deb"
