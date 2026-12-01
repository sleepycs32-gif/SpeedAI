#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ANDROID_NDK="${ANDROID_NDK_HOME:-${ANDROID_NDK:-}}"
if [[ -z "$ANDROID_NDK" || ! -f "$ANDROID_NDK/build/cmake/android.toolchain.cmake" ]]; then
  echo "Set ANDROID_NDK_HOME to an installed Android NDK directory." >&2
  exit 2
fi

cmake -S "$ROOT/native" -B "$ROOT/native/build-android" \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-28 \
  -DCMAKE_ANDROID_STL_TYPE=c++_static \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CPU_KLEIDIAI=ON \
  -DGGML_NATIVE=OFF \
  -DGGML_OPENMP=OFF \
  -DGGML_LLAMAFILE=OFF \
  -DLLAMA_OPENSSL=OFF \
  -DGGML_BACKEND_DL=OFF \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=OFF
cmake --build "$ROOT/native/build-android" --config Release --parallel
mkdir -p "$ROOT/native/libs/arm64-v8a"
cp "$ROOT/native/build-android/libspeedai_llama.so" "$ROOT/native/libs/arm64-v8a/"
printf 'Built native/libs/arm64-v8a/libspeedai_llama.so\n'
