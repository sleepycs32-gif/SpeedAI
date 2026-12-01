# SpeedAI

SpeedAI is a speed-first, local AI application. It runs GGUF models on your own computer and streams output as soon as tokens are available.

## Current milestone

The project now has a command-line and desktop prototype plus an Android-first Kivy interface. The Python inference engine proves the local chat path on desktop:

- lazy loading of the model
- one warm model instance per process
- streamed output
- time-to-first-token and tokens-per-second measurements
- no network or account required at runtime

## Setup

Create a virtual environment and install the optional local inference dependency:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[desktop]"
python -m pip install --force-reinstall --no-deps --only-binary=:all: `
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/vulkan `
  llama-cpp-python
```

On Windows with a supported GPU, the second command selects the pre-built
Vulkan wheel and avoids compiling `llama.cpp` from source. If you do not have a
GPU, replace `vulkan` with `cpu`.

If `llama-cpp-python` does not have a wheel for your Python version, use Python 3.12 or 3.13 for the environment. The application code itself remains compatible with Python 3.12+.

## Run

Download a compatible GGUF model separately, then run:

```powershell
speedai --model "C:\path\to\model.gguf" --prompt "Explain photosynthesis in one sentence."
```

Launch the desktop interface with:

```powershell
python -m speedai.desktop
```

## Android phone app

The phone interface is built with Kivy and reuses the SQLite conversation store.
Install its desktop preview dependencies with:

```powershell
python -m pip install -e ".[mobile,inference]"
python -m speedai.mobile
```

Build the Android CPU inference library, then package the APK from Linux:

```bash
export ANDROID_NDK_HOME="$HOME/Android/Sdk/ndk/28.2.13676358"
bash native/build_android.sh
python -m pip install buildozer
buildozer android debug
```

The native library is built for 64-bit ARM Android devices and included in the
APK. The Android app uses it through the `ctypes` backend; desktop continues to
use `llama-cpp-python`. On Android, select a local GGUF file or enter a public
Hugging Face model repository, choose one of its GGUF variants, and download it
into SpeedAI's private model storage. Downloads show file size and progress and
can be canceled. Leave enough free storage for the imported model.

Windows users can build without installing Linux locally by pushing the project
to GitHub. The workflow in `.github/workflows/android-apk.yml` builds the native
library and APK, then attaches the APK to the completed workflow run as an
artifact. Open the repository's **Actions** tab, select **Build Android APK**,
choose **Run workflow**, and download `speedai-android-debug` when it finishes.

This Windows workspace does not currently have WSL, the Android SDK/NDK, or an
Android device connection, so an APK cannot be produced or exercised here yet.
The C++ bridge targets the current `llama.cpp` C API and the Android build uses
the NDK CMake toolchain. See the upstream [Android build guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/android.md).

The interface is designed around a short path to the first token: choose a
GGUF model, wait for the one-time load, then send prompts from the single chat
surface. The model stays warm between messages.

You can also pipe a prompt through standard input:

```powershell
"Give me three names for a fast local AI app." | speedai --model "C:\path\to\model.gguf"
```

Useful options:

```text
--n-ctx       Context window size (default: 4096)
--n-gpu-layers Number of layers to offload to GPU (default: -1)
--threads     CPU threads; defaults to the detected CPU count
--max-tokens  Maximum generated tokens (default: 256)
--temperature Sampling temperature (default: 0.2)
```

## Development

```powershell
python -m pytest
python -m compileall src tests
```
