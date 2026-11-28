# PS5 · Bottle inspection station

An offline quality-control station for top-down bottle-mouth inspection. The camera view shows the decision, severity and suspect region. A local Llama model selects an action for each hold. SQLite stores the image, finding and advisory.

[Two-minute subtitled emulator demo](PS5-emulator-demo.mp4) · [Final report (PDF)](PS5-technical-report.pdf) · [Technical report with evidence links](TECHNICAL-REPORT.md) · [Earlier Docker station demo](PS5-demo.mp4) · [Three-arrival test clip](samples/brief-arrival.mp4)

## Phase 1 demonstration

Two ARM64 virtual devices running Android 14 and Android 15 each completed seven offline image checks. Every HOLD produced a local Llama action. The film shows Android 15 running on an Apple Silicon Mac. Physical handset and production-line testing remain pending. [English subtitles](PS5-emulator-demo.en.srt) · [Android 14 results](results/android-14/offline-results.json) · [Android 15 results](results/android-15/offline-results.json)

## Run on Android

Use the ARM64 debug APK and the USB setup script to load the detector and Llama on an Android device. The Android guide includes build instructions and a repeatable offline emulator test. [Android setup and test guide](android/README.md)

## Run on Apple Silicon

Install Docker Desktop and Python 3. Run these commands from the repository root. Initial setup downloads the pinned model, tokenizer and container dependencies. Allow about 1 GB for model files plus space for the Docker image. Interrupted model downloads resume from the saved partial file when you rerun the setup command.

```sh
python3 fetch_model.py
docker compose up --build -d
```

Open [the inspection station](http://127.0.0.1:8765). Select a sample or upload an image. Sample 01 is intact. Samples 02 and 04 have small and large rim breaks. Samples 03 and 05 have contamination. Use a complete, centered dark bottle mouth on a light background. The detector compensates for whole-camera quarter turns. Arbitrary tilt, other optics and different bottle finishes require separate validation.

New inspections appear in the main panel automatically. Click a log entry to pin it, then choose **Return to live** to follow new bottles. The log retains inspections in `results/station.sqlite3`. Run `docker compose down` to stop. Set `PS5_PORT` to change the host port.

## Verify offline

After setup, run the regression checks and the paced partial-arrival replay with networking disabled.

```sh
docker run --rm --network none ps5-inspector:local python -m unittest test_station test_fetch_model
docker run --rm --network none --platform linux/arm64 \
  -v "$PWD/models:/app/models:ro" -v "$PWD/results:/app/results" \
  ps5-inspector:local python app.py video samples/brief-arrival.mp4 --paced --events
```

Expect three inspection events in order, **PASS**, **RETAKE**, **HOLD**, and one advisory for the held bottle. Use `samples/belt-replay.mp4` for the five-arrival demonstration. Inspect each event's ID to pair the initial alert and later advisory. For individual pictures, replace the video command with `python app.py replay`. The demo video shows the earlier station UI. The report and event traces document the current build.

## Reproduce measurements

Extract the [MVTec AD Bottle dataset](https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads) into `bottle/` with `train`, `test` and `ground_truth` subdirectories.

```sh
docker run --rm --network none -v "$PWD/bottle:/data:ro" \
  -v "$PWD/results/vision-benchmark.json:/app/results/vision-benchmark.json:ro" \
  ps5-inspector:local python evaluate.py /data
docker run --rm --network none -v "$PWD/bottle:/data:ro" \
  ps5-inspector:local python stress_test.py /data
```

To reproduce the external check, install Poppler for its `pdfimages` utility. The first command fetches published figures and extracts photos locally. The second scores those files offline. Original vendor photos stay outside the repository. The output includes a decoded-pixel hash comparison for each published example.

```sh
python3 evaluate_external.py external-photos --prepare
docker run --rm --network none -v "$PWD/external-photos:/data:ro" \
  ps5-inspector:local python evaluate_external.py /data
```

To rebuild all three vision artifacts from the Bottle dataset, run the following commands.

```sh
mkdir -p retrained
docker run --rm --network none -v "$PWD/bottle:/data:ro" -v "$PWD/retrained:/out" \
  ps5-inspector:local python vision.py /data/train/good /out/reference.npz
docker run --rm --network none -v "$PWD/bottle:/data:ro" -v "$PWD/retrained:/out" \
  ps5-inspector:local python surface.py /data /out/surface.joblib
```

Built with Llama. Model and tokenizer use a pinned Llama 3.2 Community License export. Setup verifies the SHA-256 digest of each. Reference and training images are from MVTec AD, © 2019 MVTec Software GmbH, CC BY-NC-SA 4.0. The staged clips use these photographs. [Model and license](https://huggingface.co/experimentalmachines/Llama-3.2-1B-Instruct-ExecuTorch/tree/08c5ee382572104634ed2e7c4d51e057c7184dd8) · [Sample mapping and attribution](samples/ATTRIBUTION.txt) · [Dataset license](samples/LICENSE.txt)
