# Local FSboard fingerspelling training

This directory contains a CPU training pipeline for the **alphabetic subset** of FSboard. It does not contain recordings or production weights. It recognizes fingerspelled characters and spaces. It cannot translate continuous ASL.

## Environment

Run these commands from the repository root in a clean Python 3.12 virtual environment. The training path was smoke-tested with Python 3.12.16, NumPy 2.3.5, PyTorch 2.6.0+cpu, ONNX 1.17.0 and ONNX Runtime 1.20.1 on Linux.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
python -m pip install numpy==2.3.5 onnx==1.17.0 onnxruntime==1.20.1
node --check script.js
node --test
```

The Node suite runs a tiny synthetic Python training and export test when dependencies are available. The generated files are temporary. Use the same Python executable for python3 and python.

## Prepare data locally

Use an authorized local copy of [FSboard, Georg et al., CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Georg_FSboard_Over_3_Million_Characters_of_ASL_Fingerspelling_Collected_via_CVPR_2025_paper.pdf). The [dataset card](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Georg_FSboard_Over_3_CVPR_2025_supplemental.pdf) credits Google and Deaf Professional Arts Network and describes the [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/). Retain attribution, license and a description of preprocessing changes. Respect participant rights. Keep local recordings, manifests, landmarks and checkpoints outside public repositories.

Map the release metadata into a UTF-8 CSV with this exact header. These example rows illustrate the input contract. They are not actual FSboard records.

```csv
split,signer,hand,path,text
train,signer001,R,clips/a.mp4,HELLO
val,signer002,L,clips/b.mp4,BOOK
test,signer003,R,clips/c.mp4,GO HOME
```

Use the official signer-disjoint partitions, stable participant IDs across sessions and the actual signing hand (anatomical L or R). Preserve official phrase separation. The loader checks signer overlap after trimming and case folding, duplicate paths and missing splits. It cannot detect incorrect IDs or copied clips with different names. Paths resolve relative to the manifest. Do not assign a random split per clip.

**Option A — local video.** Use unmirrored, correctly oriented clips with one selected hand. Use a separate Python environment for MediaPipe Solutions to avoid dependency conflicts. The adapter uses the bundled Holistic complexity-1 model and timestamps supplied by OpenCV. Verify decoder timestamp support on a sample before full preprocessing.

```sh
python3 -m venv .extract
.extract/bin/python -m pip install numpy==1.26.4 mediapipe==0.10.21 opencv-contrib-python==4.11.0.86
.extract/bin/python training/train_fingerspelling_ctc.py /data/clips.csv --prepare --out /data/fs20
```

Choose a new output directory. Review excluded.csv, including coverage per signer, before training. Unsupported text, missing hand endpoints, invalid time, gaps above 150 ms and insufficient CTC steps are excluded. If any split becomes empty, preparation fails. Missing files are errors. The real MP4 adapter requires local validation. The automated tests inject synthetic landmarks.

**Option B — existing landmarks.** Supply data.csv directly, replacing each video path with one NPZ per phrase. Each NPZ needs a strictly increasing ms vector of shape [N] in milliseconds and xyz of shape [N,21,3] in MediaPipe hand order, before wrist normalization or mirroring. Use NaN for missing observations. Only ASCII letters and spaces are supported. Filter whole out-of-vocabulary recordings with an exclusion log. Never remove digits or punctuation from the target while keeping their signing in the input.

## Train, calibrate and evaluate

```sh
python training/train_fingerspelling_ctc.py /data/fs20/data.csv --out /data/run72 --seed 72 --epochs 20 --batch 16 --threads 1
```

- Position is wrist-relative XYZ divided by max(0.04, distance from wrist to point 9). Left X is negated. Linear interpolation uses a 50 ms grid ending at the last observation and never bridges gaps above 150 ms.
- Each row contains 63 positions, 63 first differences (zero at sequence start), then the unit cross product of wrist-relative points 5 and 17. A degenerate normal becomes zero. Training uses full phrases. Browser windows reset the first delta, so compare windowed behavior separately.
- Train uses a width-5 temporal convolution, a bidirectional GRU with 96 units per direction and a 28-class CTC head. Sequence lengths mask padding. The vocabulary is blank underscore, A–Z, then space. The validation split selects a scalar temperature by minimum summed CTC loss over a fixed grid. Exported logits include the temperature.
- The test split is evaluated after fitting. metrics.json records seed, settings, manifest hash, split sizes, validation objectives and held-out corpus CER for each export. CER is total character edits divided by total reference characters, including spaces. It is a ratio. The offline greedy decoder has no trie or streaming agreement. Results on this filtered subset are not directly comparable to full FSboard benchmarks.
- weights.pt stores the PyTorch state. ctc.onnx is float32. ctc.int8.onnx applies dynamic INT8 quantization to dense MatMul weights only. Convolution and GRU stay in float for portability. Both use batch 1 with dynamic time, input [1,T,129] and output [1,T,28]. The script checks the ONNX graphs and executes both at T=24 and 37. Load one model and labels.json in Tab 3 under CTC [1,T,129], then select Letters.

Keep a copy of the input manifest and dependency versions for comparisons. Do not tune on the held-out test split. Test mobile latency, real signer performance, repeated letters and names separately before deployment.
