# Run the bottle inspection station on Android

The APK runs the bottle detector and Llama 3.2 1B Instruct inside one Android process. Open a top-down bottle photo or select a bundled example. The app marks the suspect area, records PASS, HOLD or RETAKE, and asks Llama to select a follow-up inspection action for each HOLD. **History** reopens saved results. **Camera** delegates capture to the device's camera app. The emulator tests cover still images and the Android file picker.

## Install the tested APK

On a Mac or Linux computer with Android SDK Platform Tools, start an ARM64 Android emulator or connect an ARM64 Android phone with USB debugging enabled. Run these commands from the project root. Replace SERIAL with the target shown by adb. Adjust the APK path if you saved it elsewhere.

```sh
adb devices
python3 fetch_model.py
python3 android/install_local.py SERIAL --apk ../PS5-android-debug.apk
adb -s SERIAL shell am start -n org.armps5.station/.InspectionActivity
```

The host downloads the pinned model and tokenizer once, about 970 MB combined. The installer checks their SHA-256 hashes **inside the device** before moving them into the app's private storage. Use the debug APK for this procedure because adb needs access to that storage through Android's run-as command. Allow additional space for the app, runtime and saved previews. Once provisioned, the app works in airplane mode. Its manifest requests no Internet permission. Built with Llama. [Model and dataset licenses](../README.md)

## Rebuild from source

Use JDK 17, Android SDK Platform 36, Build Tools 36.0.0, Android SDK Platform Tools and a host Python 3.10 executable on PATH. Point ANDROID_HOME to your SDK. The Gradle wrapper downloads the pinned build tools and dependencies on first use.

```sh
cd android
./gradlew assembleDebug
cd ..
python3 fetch_model.py
python3 android/install_local.py SERIAL
```

The Gradle build packages the shared detector, advice prompts, image samples and calibration assets from the project root. The fitted decision forest is stored as NumPy arrays. If you refit surface.joblib, run `python3 android/export_forest.py` using scikit-learn 1.6.1 and NumPy before rebuilding. ExecuTorch 1.5.1 loads the same 4-bit model export used by the Docker station.

## Repeat the offline tests

Use two ARM64 Android Open Source Project (AOSP) emulators. The test reads the debug app's SQLite records with the guest sqlite3 CLI and drives the visible UI through adb. Host Python needs Pillow. Use an emulator where the test can change airplane mode, Wi-Fi and mobile data. The test creates two PNGs in Downloads and appends inspection records. It preserves prior inspections.

| Test profile | System image | Virtual hardware |
| --- | --- | --- |
| PS5_API34 | Android 14, API 34, default arm64-v8a r04 | 4 cores, 4,096 MiB RAM, 720 × 1280, 320 dpi |
| PS5_API35 | Android 15, API 35, default arm64-v8a r02 | 4 cores, 6,144 MiB RAM, 1080 × 2160, 420 dpi |

For each profile, boot it, install the model and APK as above, then run:

```sh
python3 android/verify_avd.py SERIAL ./my-android-test
```

Choose a separate output directory for each run. The verifier checks connectivity and package permissions, inspects five bundled examples, opens two additional inputs through the system file picker, and verifies that every record survives a process restart. A successful run writes offline-results.json and inspection.png. Each HOLD includes the model's decoded choice, native token counts, inspection time and advisory time. A rotated sample tests location mapping. A blank frame tests RETAKE.

[Watch an offline inspection on Android 15](../results/android-15/inspection.mp4) · [Android 14 records](../results/android-14/offline-results.json) · [Android 15 records](../results/android-15/offline-results.json) · [Technical report](../TECHNICAL-REPORT.md)
