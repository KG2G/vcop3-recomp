#!/bin/sh
# Builds dist/VirtuaCop3-recomp-windows-x64.exe (and the .zip with recomplauncher.json) with MinGW-w64 inside a container
# (tools/windows/Dockerfile). Needs docker and the generated code (generated/).
set -e
root=$(cd "$(dirname "$0")/../.." && pwd)
# Known shaders from the local cache (work/shadercache), built at startup by fresh installs.
python3 "$root/tools/make_shader_seed.py" || echo "warning: no shader seed (fresh installs compile shaders while playing)"
docker build -t vc3-windows "$root/tools/windows"
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$root:/src" -w /src vc3-windows sh -c '
  set -e
  cmake -S . -B build-windows -G Ninja -DCMAKE_TOOLCHAIN_FILE=/opt/toolchain.cmake -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_PREFIX_PATH=/opt/win64 -DVC3_NATIVE=OFF -DVC3_STATIC_SHADERC=ON
  cmake --build build-windows --target vc3
  x86_64-w64-mingw32-strip -o build-windows/vc3-stripped.exe build-windows/runtime/vc3.exe
  mkdir -p dist && cp build-windows/vc3-stripped.exe dist/VirtuaCop3-recomp-windows-x64.exe
'
# The zip RecompLauncher installs: the same program with recomplauncher.json beside it (a plain .exe can't carry
# the file). The .exe stays a release file of its own: the built-in updater of earlier versions downloads it.
python3 -c '
import sys, zipfile
root = sys.argv[1]
with zipfile.ZipFile(root + "/dist/VirtuaCop3-recomp-windows-x64.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    z.write(root + "/dist/VirtuaCop3-recomp-windows-x64.exe", "VirtuaCop3-recomp-windows-x64.exe")
    z.write(root + "/recomplauncher.json", "recomplauncher.json")
' "$root"
echo "built $root/dist/VirtuaCop3-recomp-windows-x64.exe and .zip"
