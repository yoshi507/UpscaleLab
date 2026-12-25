#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
version=$(grep -m1 '^version' "$root/Cargo.toml" | cut -d'"' -f2)

"$root/scripts/fetch-models.sh"
"$root/scripts/fetch-ort.sh"
"$root/scripts/fetch-gpu.sh"
export ORT_LIB_LOCATION="$root/vendor/onnxruntime/lib"
export ORT_PREFER_DYNAMIC_LINK=1
(cd "$root" && cargo build --release --locked)
appimage_arch=$(uname -m)
file "$root/target/release/upscalelab"
case "$appimage_arch" in
    x86_64)  file "$root/target/release/upscalelab" | grep -q 'x86-64' ;;
    aarch64) file "$root/target/release/upscalelab" | grep -q 'ARM aarch64' ;;
    *) echo "Unsupported AppImage architecture: $appimage_arch" >&2; exit 1 ;;
esac
max_glibc=$(objdump -T "$root/target/release/upscalelab" | grep -o 'GLIBC_[0-9.]*' | sort -V | tail -1)
echo "Highest GLIBC symbol: $max_glibc"
[ "$(printf '%s\nGLIBC_2.35\n' "$max_glibc" | sort -V | tail -1)" = "GLIBC_2.35" ] || { echo "glibc floor too new: $max_glibc" >&2; exit 1; }

appdir="$root/dist/UpscaleLab.AppDir"
rm -rf "$appdir"
install -d "$appdir/usr/bin" "$appdir/usr/lib/upscalelab/gpu" \
    "$appdir/usr/share/applications" "$appdir/usr/share/icons/hicolor/512x512/apps" \
    "$appdir/usr/share/upscalelab/models" "$appdir/usr/share/upscalelab/models-ncnn"

install -m 0755 "$root/target/release/upscalelab" "$appdir/usr/lib/upscalelab/upscalelab"
for lib in "$root"/vendor/onnxruntime/lib/libonnxruntime.so.1.22.0 "$root"/vendor/onnxruntime/lib/libonnxruntime_providers_shared.so; do
    [ -e "$lib" ] && install -m 0644 "$lib" "$appdir/usr/lib/upscalelab/"
done
ln -sf libonnxruntime.so.1.22.0 "$appdir/usr/lib/upscalelab/libonnxruntime.so.1"
cat > "$appdir/usr/bin/upscalelab" <<'EOF'
#!/bin/sh
here=$(dirname "$(readlink -f "$0")")
exec env LD_LIBRARY_PATH="$here/../lib/upscalelab${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$here/../lib/upscalelab/upscalelab" "$@"
EOF
chmod 0755 "$appdir/usr/bin/upscalelab"
if [ -x "$root/vendor/gpu/realesrgan-ncnn-vulkan" ]; then
    install -m 0755 "$root/vendor/gpu/realesrgan-ncnn-vulkan" "$appdir/usr/lib/upscalelab/gpu/"
    install -m 0644 "$root/models-ncnn/realesr-general-x4v3.bin" "$root/models-ncnn/realesr-general-x4v3.param" \
        "$root/models-ncnn/realesrgan-x4plus.bin" "$root/models-ncnn/realesrgan-x4plus.param" \
        "$appdir/usr/share/upscalelab/models-ncnn/"
else
    echo "No GPU sidecar for $appimage_arch; packaging CPU-only build."
fi
# Bundle the Vulkan loader so the GPU engine can start on minimal systems;
# the actual GPU driver (ICD) still comes from the host.
multiarch=$(dpkg-architecture -qDEB_HOST_MULTIARCH 2>/dev/null || echo "$(uname -m)-linux-gnu")
for lib in "/usr/lib/$multiarch/libvulkan.so.1" "/lib/$multiarch/libvulkan.so.1"; do
    if [ -e "$lib" ]; then install -m 0644 "$lib" "$appdir/usr/lib/upscalelab/"; break; fi
done
install -m 0644 "$root/packaging/upscalelab.desktop" "$appdir/usr/share/applications/upscalelab.desktop"
install -m 0644 "$root/packaging/upscalelab.desktop" "$appdir/upscalelab.desktop"
install -m 0644 "$root/assets/icon.png" "$appdir/usr/share/icons/hicolor/512x512/apps/upscalelab.png"
install -m 0644 "$root/assets/icon.png" "$appdir/upscalelab.png"
install -m 0644 "$root/models/realesr-general-x4v3.onnx" "$appdir/usr/share/upscalelab/models/"
install -m 0644 "$root/models/realesrgan-x4plus-fp16.onnx" "$appdir/usr/share/upscalelab/models/"
cat > "$appdir/AppRun" <<'EOF'
#!/bin/sh
here=$(dirname "$(readlink -f "$0")")
export APPDIR="$here"
exec "$here/usr/bin/upscalelab" "$@"
EOF
chmod 0755 "$appdir/AppRun"

tool="$root/vendor/appimagetool-${appimage_arch}.AppImage"
if [ ! -x "$tool" ]; then
    curl -fL --retry 3 -o "$tool" \
        https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-${appimage_arch}.AppImage
    chmod +x "$tool"
fi
cd "$root/dist"
ARCH="$appimage_arch" "$tool" --appimage-extract-and-run "$appdir" "UpscaleLab-${version}-${appimage_arch}.AppImage"
ls -lh "$root/dist/UpscaleLab-${version}-${appimage_arch}.AppImage"
