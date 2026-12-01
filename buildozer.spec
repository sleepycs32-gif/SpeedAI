[app]
title = SpeedAI
package.name = speedai
package.domain = app.speedai
source.dir = .
source.include_exts = py,kv,png,jpg,atlas
source.exclude_dirs = .git,.github,.venv,venv,tests,__pycache__,.pytest_cache,build,dist,native/build-android
version = 0.1.0
requirements = python3,kivy,plyer,certifi
orientation = portrait
fullscreen = 0
# icon.filename =
# presplash.filename =
android.permissions = INTERNET
android.api = 35
android.minapi = 26
android.ndk = 28c
android.archs = arm64-v8a
android.add_libs_arm64_v8a = %(source.dir)s/native/libs/arm64-v8a/*.so
android.accept_sdk_license = True
android.allow_backup = False
android.private_storage = True
android.enable_androidx = True
# android.gradle_dependencies =
# android.add_src =
# android.add_jars =
# android.add_aars =
# android.add_assets =
# android.add_resources =
# android.gradle_repositories =
android.skip_update = False
android.debug_artifact = apk

[buildozer]
log_level = 2
warn_on_root = 1
