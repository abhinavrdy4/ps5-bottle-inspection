# Bottle-mouth inspection on Arm

Bharat AI-SoC Challenge 2026–27 · PS5 · Phase 1 · 21 November 2026 · Android tests added 28 November 2026

## Inspection workflow

The prototype checks a single, top-down bottle mouth for rim damage and contamination. A good view yields PASS or HOLD. An unsuitable view yields RETAKE with a reason. Each hold includes a defect type, project-defined severity, marked region and clock position. A stored preview lets the operator revisit the decision. The original station runs in a Linux ARM64 VM on Apple Silicon. The Android app runs the same detector and Llama export inside each guest. Raspberry Pi, physical conveyor throughput and power draw remain unmeasured.

**Vision.** The detector aligns the bottle outline and compares the lighting pattern with a normal training reference at four quarter turns. It combines a 160-pixel grayscale template, a 32-tree classifier on 320-pixel color crops, and fine texture on a 480-pixel sealing-rim crop. It maps boxes and clock positions back to the displayed image. Contamination is high severity. Breaks spanning at least 90° of supported rim sectors are high severity. Smaller breaks are medium. These rules need validation against the factory's acceptance standard.

**Local advice.** Llama 3.2 1B Instruct runs with 4-bit weights in ExecuTorch 1.5.1 using XNNPACK. It selects among three actions specific to the measured defect. Code inserts the measured region and clock position into the instruction. An unrecognized reply leaves the hold in effect and offers a retry. SQLite saves each inspection and pending job together. Vision continues while a separate worker generates advice. [Pinned model export](https://huggingface.co/experimentalmachines/Llama-3.2-1B-Instruct-ExecuTorch/tree/08c5ee382572104634ed2e7c4d51e057c7184dd8)

## Offline timing and bottle accounting

| Measurement | Observed on this Mac |
| --- | --- |
| Decode plus detection, 48 images | Median 45 ms, p95 96 ms, mean throughput 18.85 images/s |
| Paced five-arrival clip | 5 distinct IDs, 3 holds, 2 passes, 3 accepted Llama actions |
| Inspection to completed advice | 3.46 s, 2.67 s and 0.35 s on the five-arrival run |
| Peak advice-worker resident memory | 1,694 MiB on that run |
| Brief off-center arrival | PASS, RETAKE, HOLD for 3 arrivals, including the 240 ms partial view |

The clips stage still photographs with timed gaps. The first two advisories reached CLI output before bottle four. The dashboard follows the latest result until the operator selects history. A second replay took 11.96 s from inspection to advice. An earlier loaded run took 42–44 s. Host load, startup and queueing matter when sizing the line. Process memory and image throughput describe separate measurements. [Five-arrival events](results/belt-v3.jsonl) · [Brief-arrival events](results/brief-v3.jsonl) · [Earlier independent replay](results/prior-review-v2.json)

Default presence sampling is 80 ms. A clear belt observed for at least 120 ms rearms the trigger. During a 450 ms alignment window the station keeps the partial frame with the greatest visible silhouette. Departure or end of video preserves a RETAKE if alignment never succeeds. Touching bottles or arrivals between samples can still be missed.

## Offline Android verification · 28 November 2026

Two ARM64 Android emulators on this Mac ran vision and Llama in airplane mode, with Wi-Fi off and no active default network. The APK requests no Internet permission. Each profile recorded one PASS, five HOLDs with accepted Llama actions and one RETAKE. All seven records survived an app restart.

| Virtual profile, 4 cores each | Median vision (6 photos) / first advice / next 4 calls |
| --- | --- |
| Android 14, API 34, 4 GiB | 164 ms / 1.87 s / 0.36–0.44 s |
| Android 15, API 35, 6 GiB | 250 ms / 2.14 s / 0.57–0.90 s |

Opening a 90°-rotated photo moved the rim break from 8 to 5 o'clock. A blank photo triggered RETAKE. Vision timing includes image decoding. First-call advice includes loading Llama. Handset camera, thermals and sustained throughput still require physical testing. [Android 14 evidence](results/android-14/offline-results.json) · [Android 15 evidence](results/android-15/offline-results.json) · [Setup](android/README.md)

<!-- page -->

## Detection and robustness

The paired benchmark contains 30 defective and 18 intact MVTec photos. The forest also uses 27 labeled defect photos from the original test folders for fitting. First two photos per class were reserved for design. Four previously diagnosed failures remain in the 48-image comparison. The grayscale reference uses 167 normal photos for fitting and 42 for calibration. The texture model and forest use a normal subset of 42. This supervised split differs from the original anomaly-detection protocol. [MVTec AD dataset](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) · [Evaluation code](evaluate.py)

| On the same 48 bottles | Result |
| --- | --- |
| Defects held | 28/30 (93.3%). One false pass and one RETAKE, both contamination |
| HOLD precision and assessed recall | 28/28 (100%) and 28/29 (96.6%) respectively |
| Correct defect type or intact label | 45/48. One large break was called contamination |
| Severity and location | 9/9 large breaks high, 8/10 small breaks medium. 27/28 boxes touch a labeled defect |
| Intact false holds at 0°, 90°, 180°, 270° | 0/18 at every angle. Earlier build had 0, 12, 15 and 17 respectively |

All four angles had the same aggregate defect outcomes. The images are rotations of the same bottles. Regression checks also verified box and clock placement on a rectangular frame. At 125% brightness, 33/48 required retakes and one intact bottle was held. Severe blur and a 22% horizontal shift each triggered 48/48 retakes. [Current metrics](results/validation-v3.json) · [Viewing conditions](results/viewing-conditions-v3.json)

## Independent photos from published sources

The frozen detector evaluated seven top views and four separately reported side views. Publisher captions or paired OK/KO panels supplied the labels. None of these images were used to fit or calibrate the detector.

| Source and input | Result at published framing |
| --- | --- |
| FT System / Antares Vision, 2 unmarked top views | Both RETAKE, including one OK and one rejected bottle on a dark background |
| Mettler-Toledo, 1 chipped wine-bottle lip | HOLD, incorrectly named contamination. The publisher's overlay is visible |
| Optomech, 4 illustrated top-view defects | All RETAKE, including after a fixed square crop. Published assets include annotations |
| Tomita and Bao, 4 labeled side-view photos | All RETAKE. Two intact and two chipped examples, outside the specified view |

Only one of seven external top views received an assessed decision. None of the six externally defective top views passed. The high retake rate limits this station to a controlled imaging setup. The sample is too small to estimate factory accuracy. Next validation needs an untouched batch from the intended camera, including known-good bottles and confirmed defective bottles. [Per-photo evidence and pixel hashes](results/external-v3.json)

[FT System, slide 6](https://making.com/wp-content/uploads/2021/06/FT-System_Empty-Bottle-inspection_presentation.pdf#page=6) · [Mettler-Toledo, printed page 35](https://vertassets.blob.core.windows.net/download/3822fddd/3822fddd-30d0-480a-a052-2d5c4980a77c/mt_vision_inspection.pdf#page=37) · [Optomech inspection examples](https://www.optomech.in/vision/products/bottle-inspection/bis-sealing-surface/) · [Tomita and Bao, figures 18 and 21](https://doi.org/10.3390/jimaging11040105)

Built with Llama. MVTec photos and derived clips are attributed in the repository. [Credits and licenses](README.md) · [PS5 challenge brief](https://arm-education.github.io/Arm-Developer-Labs/Bharat_AI_SoC_2026_27.html)
