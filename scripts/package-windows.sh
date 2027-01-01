#!/bin/bash
# Build a self-contained Windows folder and zip from a finished release build.
#
# Run from an MSYS2 shell (UCRT64) in the repository root, after
# `cargo build --release --workspace`:
#
#     scripts/package-windows.sh [output directory]
#
# The folder holds the programs, every DLL they need from the MSYS2 prefix
# (FFmpeg and its dependencies, the compiler runtime), the bundled models and
# the licence files. ONNX Runtime and the SeedVR2 model are large and are not
# included; see docs/models.md.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
dist="${1:-$root/dist}"
prefix="${MINGW_PREFIX:-/ucrt64}"
release="$root/target/release"
version="$(sed -n 's/^version = "\(.*\)"/\1/p' "$root/Cargo.toml" | head -1)"
name="video2x-$version-windows-x64"
out="$dist/$name"

[ -f "$release/video2x.exe" ] || { echo "error: $release/video2x.exe not found; build first" >&2; exit 1; }
[ -d "$prefix/bin" ] || { echo "error: MSYS2 prefix '$prefix' not found" >&2; exit 1; }

rm -rf "$out"
mkdir -p "$out"

# Copy every DLL a file imports that lives in the MSYS2 prefix, and the
# imports of those in turn. Windows' own DLLs are not there and stay out.
collect() {
    local dll
    objdump -p "$1" | sed -n 's/^\s*DLL Name: //p' | tr -d '\r' | while read -r dll; do
        if [ -f "$prefix/bin/$dll" ] && [ ! -f "$out/$dll" ]; then
            cp "$prefix/bin/$dll" "$out/"
            collect "$out/$dll"
        fi
    done
}

for program in video2x.exe video2x-gui.exe; do
    if [ -f "$release/$program" ]; then
        cp "$release/$program" "$out/"
        collect "$out/$program"
    fi
done
cp "$release/libvideo2x_ncnn.dll" "$out/"
collect "$out/libvideo2x_ncnn.dll"

cp -r "$root/models" "$out/models"
cp "$root/LICENSE" "$root/NOTICE" "$root/README.md" "$out/"
mkdir -p "$out/docs"
cp "$root"/docs/*.md "$out/docs/"

cd "$dist"
rm -f "$name.zip"
if command -v zip > /dev/null; then
    zip -qr "$name.zip" "$name"
else
    # Windows' own tar writes zip archives.
    "$(cygpath -u "$SYSTEMROOT")/System32/tar.exe" -a -cf "$name.zip" "$name"
fi
echo "$out"
echo "$(find "$out" -maxdepth 1 -name '*.dll' | wc -l) DLLs, $(du -sh "$out" | cut -f1) unpacked, $(du -h "$dist/$name.zip" | cut -f1) zipped"
