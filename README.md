# ASL Live Caption Studio v8.2

Experimental ASL candidate recognition for a live camera or a local video. Inspect the read-only raw gloss and review the English draft for errors. English output uses phrase rules. No trained ASL, fingerspelling or translation weights are bundled.

## v8.2 • Timed captions

Open Video lab and choose a recording of up to 60 seconds. Set the start and end using the playhead or enter the seconds. Open **Write captions**, enter an English caption and choose **Add caption**. No tracking scan or model is required for this step. Captions appear below the video to leave the face and hands visible. The replay controls support quarter, half, three-quarter and regular speed. Select a caption’s Play button to replay it. Choose Edit to revise text or timing. Undo retains up to 30 caption changes in this tab.

Download the **VTT** file before changing clips or closing the tab. It includes saved English captions only. Cue times use millisecond precision. This editor requires one caption at a time and allows adjacent captions. Scanning preserves these captions. JSON review exports also include saved captions in milliseconds. The English draft and ASL gloss remain separate.

Design references include the [W3C accessible media player guidance](https://www.w3.org/WAI/media/av/player/) and [WebVTT format](https://www.w3.org/TR/webvtt/).

## v8.1 • Review continuous signing

Open Video lab, select a local clip and choose Analyze clip. The expression timeline replays sustained face cues and tracking gaps at half speed even when the system has no hand label. Each interval lasts at least two samples and at least 120 ms. The original per-frame observations remain available in the JSON export. Facial cues can overlap multiple signs and require interpretation by a signer.

Review each candidate, correct its gloss and select Keep or Skip. Editing returns it to pending. For a missed sign, set the trim range, enter the gloss and choose Add at trim. The accepted sequence preserves repeats and sorts by start time. These edits leave the English draft, original candidate scores and training data unchanged.

Export JSON before rescanning or switching files. The export includes expressionRuns, reviewDecisions and acceptedGloss. Review intervals include the start and exclude the end. Keep exported data private if it contains sensitive signing.

## v8.0 practice studio

Open Practice studio under the camera. Choose one of five examples and move through the highlighted parts with Back and Next. Add example to gloss appends the whole sample with expression spans. The camera checks the current visible cue only. It cannot grade grammar or meaning. Live captioning continues while the studio is open.

- Set neutral face samples 12 valid frames of brow and eye geometry. Relax and face the camera. Stopping the camera clears calibration.
- Type a word into Practice A–Z. Use Next for each letter, including repeats. The optional camera guess uses the experimental handshape and J/Z motion rules independently of the model selected for captions.
- The initial word bank now has 1,062 entries, including campus, access, careers, sports and transit vocabulary. Train personal signs separately.
- Optional external reading at [HandSpeak](https://www.handspeak.com/) covers [yes/no questions](https://www.handspeak.com/topic/72/), [WH questions](https://www.handspeak.com/topic/73/) and [topics](https://www.handspeak.com/topic/39/). Links open only on request. No video, gloss or pose is sent to HandSpeak. No HandSpeak media or dataset is included or used for training.

## Gloss and expressions

- Type any word, name or phrase and press Add gloss. The transcript has no fixed word count. Open Word bank to search by category or tap a word. Word bank entries are writing aids. Personal dictionary additions stay in this browser.
- Tap A–Z to spell words, including repeats. Use Space to finish a word or Delete letter to correct it. Choose Letters for experimental A–Z camera suggestions and alphabet practice. J and Z rely on motion. Hand angle, depth and occlusion can make similar letters hard to distinguish. A loaded CTC model takes priority in Letters mode.
- In Auto, MOTHER, FATHER, THINK, EAT and WATER use experimental face-relative cues. Review before accepting. Choose Train typed word for custom signs, then My signs to match recorded examples without built-in candidates. Training labels retain the existing 40-character file format.
- The camera estimates brow position, eye aperture, mouth opening or rounding and head movement. These observations can be wrong, especially during blinks or changes of angle. Video Lab includes per-frame cues in its local review export. Cues are kept separate from English translation and do not determine intent or emotion.
- Open Facial expressions & mouth gestures to tag upcoming signs or replace annotations across a numbered range. Counts include punctuation and treat one fingerspelled word as one entry. Reset selection before replacing to clear a range. Copy with expressions preserves cues. Cheeks, gaze and MM, CHA and TH require manual annotation.

## Run and verify

Serve index.html, style.css and script.js together over HTTPS or use localhost for desktop development. For example, run `python3 -m http.server 8000 --bind 127.0.0.1` and open http://localhost:8000. Camera access requires permission. The browser downloads MediaPipe Holistic 0.5.1675471629, TensorFlow.js 4.20.0 and ONNX Runtime Web 1.18.0 from jsDelivr. Allow local blob workers, WASM and these dependency downloads.

```sh
node --check script.js
node --test tests/v6-regression.test.mjs tests/v7-regression.test.mjs
```

The tests use synthetic timestamps, landmarks, mock browser APIs and model sessions. They execute the embedded worker code in a VM. With the [training dependencies](training/README.md) installed, Node also launches Python to test feature parity, split enforcement, calibration and export with synthetic sequences. Python-dependent tests explicitly skip if dependencies are missing. Check the skip count. They do not measure recognition quality, real browser performance or device compatibility.

## v7.2 fingerspelling

1. Follow [the local training guide](training/README.md) or provide a compatible model. In Tab 3 select CTC [1,T,129] and start with 24 time steps. Load the ONNX file followed by its matching labels.json.
2. Switch to Letters. The 129 features combine 63 hand coordinates, 63 deltas and the three components of a palm normal. The original 63-channel model option still accepts normalized positions alone.
3. The live label previews the current beam. Local Agreement-2 aligns character spans using the CTC path and compares the shared prefix of successive overlapping windows. Only newly confirmed characters go to the transcript or review queue. A blank can separate two instances of the same letter. Practice and clip review keep the complete candidate. Letters that never appear in two accepted windows may be lost, especially at the ends. Timing errors can still cause omissions or repeats.
4. Optional dictionary weighting is off by default. It gives a small ranking bonus to the current word when it matches a prefix in the built-in or personal trie. It does not exclude unfamiliar words. Keep it off for names or identifiers. Spelling suggestions at word boundaries remain separate.

The v7.1.1 fixes preserve dwell when workers replace pending frames, compare beam log masses relative to their maximum, and let heuristic candidates survive an uncertain personal classifier. The absolute geometric score threshold still rejects weak CTC predictions. The pose gate uses fingertip-to-knuckle distances. Accepted margins from 0.15 up to 0.22 can show a close-alternative cue. Timed-out sends have a rejection handler and the local voice cache listens for changes.

## Camera and capture

1. Choose a signing hand. Auto keeps the current primary hand when a second hand appears. A brief disappearance during a two-hand sign pauses capture. The release lock tolerates 150 ms of missing hands and clears after 250 ms of visible unmatched hands.
2. Select Auto, Letters or Numbers. The top matches are ranking signals. The face and head badges show geometric cues. They do not insert punctuation or negation.
3. Record one gesture per take. Each take uses 24 sample positions separated by 50 ms, spanning 1.15 seconds. Capture restarts after a gap over 150 ms. Framing, distance and speed still matter.
4. Try separate recordings in Blind Practice. Review close matches, names, numbers and possible negation before using the English draft.

Stopping cancels the active frame, clears histories and releases the camera. A three-second watchdog covers the send and result callback. Timeout retires the stale tracker. A slow initial asset download may require a retry. A backward clock clears motion histories.

## Sampling and inference

Live and clip inputs use timestamped features and linear interpolation on a right-aligned 20 Hz grid. A gap over 150 ms invalidates the affected window. New training examples and DTW/TF.js predictions require full windows. The isolated ONNX paths can warm up using edge padding to preserve v6 behavior. Warm-up predictions are discarded. Old motion-library takes retain their original sampling because they lack timestamps. Re-record them for consistent timing.

| Input | Output | Use |
| --- | --- | --- |
| Float32 [1,24,64] | [1,classes] logits | Legacy hand, location and facial features |
| Float32 [1,T,161] | [1,classes] logits | Anatomical left and right channels |
| Float32 [1,T,63] | [1,time,vocabulary] logits or log probabilities | CTC in Letters mode |
| Float32 [1,T,129] | [1,T,28] logits for the supplied trainer | CTC position, delta and palm normal |

For variable lengths choose 4–256 time steps. Supply one input and one output. Every successful model replacement clears all labels. Load a JSON string array in exact class order after loading the model. Output width and label count must agree. For CTC use a blank at index 0 and distinct single characters, for example `["_","A","B","L"," "]`. The 21 XYZ landmarks are wrist-relative, normalized by palm length and mirrored in X for the left hand. The prefix beam decoder merges holds and preserves blank-separated repeats. It examines rolling windows and can repeat or miss text at boundaries. It needs compatible trained weights. A 135-feature encoder is incompatible.

The 161-channel layout stores upper body points 0,11,12,13,14,15,16,23,24 in slots 0–26, wrist-relative left and right hand XYZ in 27–89 and 90–152, and masks in 153–154. Masks indicate missing (0), estimated (0.5) or observed (1). The final six channels hold brow raise, brow furrow, head shake, nod, mouth opening and face presence. Shoulder width has a 0.06 floor. Raw observation counts exclude interpolation.

DTW scoring and ONNX WASM run in local workers. Each worker accepts one active job and retains only the newest waiting job. ONNX uses one WASM thread. If Worker is absent the same operations run locally on the main thread. TF.js and MediaPipe remain on the main thread.

## Unknown decisions and personalized training

A pose gate checks hand shape energy and wrist height or motion. An ambiguous learned distribution is rejected for a top score below 0.75, margin below 0.15 or normalized entropy above 0.55. Combined ranking also checks the best distinct alternatives. Isolated signs use dwell. Live CTC spelling uses two-window agreement and the review threshold. These are experimental filters. They can miss static signs, reject ambiguous pairs or accept unfamiliar movements. The personal classifier can fit a temperature when enough takes exist. The Python trainer embeds a validation-fitted temperature in exported logits. Rule rankings and decoder beam scores remain uncalibrated.

In Tab 3 train with at least two signs and two independent takes per sign. The most recent fifth of each class, at least one take, stays out for final validation. With at least three takes in every class, one additional take per class is reserved to fit a temperature by negative log likelihood. Otherwise temperature stays at 1. Only training takes receive a small in-plane rotation. The report shows held-out top-1 precision, recall and F1 for each class and their unweighted Macro-F1. Missed classes score zero. Training accuracy is separate. This measures the personal classifier alone, before rejection. Reused recordings and same-signer evaluation can inflate scores.

The trained model, label order, temperature and report persist together at `indexeddb://asl-personal-v1` and restore at startup. Retrain after changing your library. Deleting a take does not remove an existing model. Clearing browser site data removes the saved model and local examples. Export examples first if needed.

## Video Lab

Choose a browser-playable local clip up to 60 seconds. The muted inline player attempts play and pause before scanning. At 6 fps adjacent samples are about 167 ms apart, so choose 12 or 24 fps for training and temporal inference. At 12 fps a single missed sample already exceeds 150 ms. Use 24 fps for more gap tolerance.

Select a timeline marker or candidate button to replay at half speed. Focus the video or Review and trim controls and use the left and right arrow keys. Each step follows the selected sample interval. A variable-rate source may seek to the nearest available decoded frame. Set start and end to preview a non-destructive trim. For training choose 1.15–4 seconds with at least 70% hand coverage and tracking through the end. The final complete 24-sample window is saved. Choose a different clip for testing.

JSON review exports include timestamps, candidate labels, tracking coverage, transcripts and word error measurements. They exclude video pixels and raw training vectors. Motion-library exports contain personal feature vectors. Keep both exports private.

## Privacy and release checks

Video, pose data and model execution stay on the device. The app includes no remote inference endpoint. Speech controls require a local English voice or a browser that supports local-only recognition. Type replies when unavailable. Dependency downloads require network access.

Before release, test on iPhone Safari and desktop browsers. Check stop/restart, camera flip, held signs, sustained inference, four model schemas, local model restoration after reload, trim controls, a DON'T label export/import and a variable-frame-rate clip. Evaluate accuracy with independent examples and Deaf signer review. No real-device or signer benchmark is claimed here.

## Dataset boundaries

No datasets are distributed here. [FSboard](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Georg_FSboard_Over_3_CVPR_2025_supplemental.pdf) is CC BY 4.0. Retain attribution and check participant rights. Keep [How2Sign](https://how2sign.github.io/), [ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/), [WLASL](https://github.com/dxli94/WLASL) and [OpenASL](https://github.com/chevalierNoir/OpenASL/blob/main/LICENSE.md) in noncommercial research workflows. Check each release for additional use and redistribution restrictions before training. Separate evaluation signers and phrases from training.