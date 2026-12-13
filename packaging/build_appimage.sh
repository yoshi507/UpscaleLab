#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
version=$(grep -m1 '^version' "$root/Cargo.toml" | cut -d'"' -f2)

"$root/scripts/fetch-models.sh"
"$root/scripts/fetch-ort.sh"
export ORT_LIB_LOCATION="$root/vendor/onnxruntime/lib"
export ORT_PREFER_DYNAMIC_LINK=1
(cd "$root" && cargo build --release --locked)

appdir="$root/dist/UpscaleLab.AppDir"
rm -rf "$appdir"
install -d "$appdir/usr/bin" "$appdir/usr/lib/upscalelab" \
    "$appdir/usr/share/applications" "$appdir/usr/share/icons/hicolor/512x512/apps" \
    "$appdir/usr/share/upscalelab/models"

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

tool="$root/vendor/appimagetool-x86_64.AppImage"
if [ ! -x "$tool" ]; then
    curl -fL --retry 3 -o "$tool" \
        https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage
    chmod +x "$tool"
fi
cd "$root/dist"
ARCH=x86_64 "$tool" --appimage-extract-and-run "$appdir" "UpscaleLab-${version}-x86_64.AppImage"
ls -lh "$root/dist/UpscaleLab-${version}-x86_64.AppImage"
