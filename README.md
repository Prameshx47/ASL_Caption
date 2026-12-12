# ASL Live Caption Studio v5.0

Experimental sign recognition and video review. This project is independent of Google DeepMind. It produces candidate labels, not reliable sentence translations. The browser downloads dependencies online and processes clips on device.

## Video lab

1. Stop the camera. Open Video lab and select a browser-playable clip up to 60 seconds. Start with 6 fps on mobile. A higher rate costs more processing time.
2. Tap a candidate to replay it at half speed. Repeated labels spanning at least two samples and roughly 160 ms appear for review. Scores are ranking signals. A wrong sign can score highly.
3. Optional training uses the selected interval, up to four seconds, and your own label. At least four samples and 70% hand coverage are required. Saved features enter the local custom motion library. Use separate recordings for practice and evaluation.
4. For comparison, enter a reviewed transcript and an independently obtained Google Pixel SL2T transcript for the same signing. Supply the signer's intended English. Word error rate uses normalized English words and can exceed 100%. A human-edited result measures the review workflow, not raw model accuracy. Check meaning, names and negation separately. Blank inputs are unscored.
5. Export JSON for timestamps, ranked labels, coverage per frame, transcripts and scores. No pixels or training vectors are included. Treat transcripts as private. Changing files clears the current review.

## Repository Structure

```text
├── README.md     # Project documentation & setup guide
├── index.html    # Main application layout, PWA meta tags, & Conversation Mode UI
├── style.css     # Responsive mobile-first styling, safe-area insets, & HUD themes
└── script.js     # MediaPipe Holistic tracking, DTW/TF.js/ONNX AI engine, & FSM logic
```

## Key Features

1. **Full Upper-Body, Face & Dual-Hand Tracking (MediaPipe Holistic):**
   - Tracks both hands, upper-body pose anchors (`Forehead`, `Chin`, `Chest`, `Neutral`), and facial Non-Manual Markers (eyebrow raise `[?]`, brow furrow, headshake `[NEG]`, head nod).
   - Includes a **Mobile Lite / High Detail** complexity toggle and frame concurrency lock optimized for iPhone Safari.
2. **Temporal Motion AI (DTW + TensorFlow.js + ONNX):**
   - **Built-in ASL Lexicon:** Full ASL fingerspelling alphabet (`A–Z`, including dynamic motion `J` & `Z`), numbers (`0–9`), single-hand signs, and two-hand relational signs (`MORE`, `WORK`, `FRIEND`, `MEET`, `DIFFERENT`, `WITH`, `ALL DONE`).
   - **Multi-Take Motion Sequence Recorder:** Record full 24-frame movement clips across varied angles and signing speeds, saved locally in `IndexedDB`.
   - **Banded Dynamic Time Warping (DTW):** Speed-tolerant motion matching across your recorded takes.
   - **In-Browser TensorFlow.js 1D-CNN:** Train a custom neural sequence classifier directly on your personal takes.
   - **External `.onnx` Model Loader:** Import custom PyTorch/ONNX models (`[1, 24, 64]` `float32` input tensor) trained on datasets like WLASL or ASL Citizen.
3. **Anti-Spam & Precision Safeguards:**
   - **Release-Locked Finite State Machine (`IDLE → DETECTING → COMMITTED → WAIT_FOR_RELEASE`):** Prevents held signs from repeating uncontrollably.
   - **Parallel 1-Hand & 2-Hand Auto Mode:** Evaluates dominant-hand and two-hand signs simultaneously with context-aware disambiguation (`V/2`, `W/6`, `F/OK`).
   - **Uncertain Queue & Non-Destructive Auto-Fix:** Low-margin predictions route to a tap-to-approve queue, and spelling suggestions always include 1-click **Undo**.
4. **Practice Test & Confusion Matrix:**
   - Blind practice drills calculate your real, validated pass/fail accuracy per sign rather than assumed confidence scores.
5. **Dual Output & Full-Screen Two-Way Conversation Mode:**
   - Displays raw `ASL Gloss` alongside editable `Natural English`.
   - Full-screen **Conversation Mode** pairs oversized captions and Text-to-Speech (TTS) with a two-way reply box (typing + Web Speech API voice-to-text) for communicating with hearing partners.

## Deploying Privately via GitHub Pages (For iPhone Safari)

> **Important:** iOS Safari blocks camera access on local `file://` pages and requires an `https://` origin.

1. Create a new repository on GitHub (set to **Private** if you want to keep the source code private).
2. Upload all four files (`README.md`, `index.html`, `style.css`, `script.js`) to the root of your repository.
3. Open **Settings → Pages** in your repository:
   - Under **Build and deployment → Source**, select **Deploy from a branch**.
   - Select the `main` branch and `/ (root)` folder, then click **Save**.
4. Wait 1–2 minutes for GitHub to publish your `https://<username>.github.io/<repo-name>/` URL.
5. Open that URL in **Safari** on your iPhone, tap **Start Camera**, and optionally tap **Share → Add to Home Screen** for a full-screen app experience.

## Privacy & Third-Party Libraries

- **Zero Server Telemetry:** All camera frames, landmarks, custom training clips, and transcripts stay inside your browser's memory and `IndexedDB`.
- **Open-Source Client Libraries (Loaded via CDN):**
  - `@mediapipe/holistic` & `@mediapipe/camera_utils` (Apache 2.0)
  - `@tensorflow/tfjs` (Apache 2.0)
  - `onnxruntime-web` (MIT)

