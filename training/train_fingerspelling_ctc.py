"""Local FSboard landmark training and ONNX export. See training/README.md."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import string
import numpy as np

VOCAB = list("_" + string.ascii_uppercase + " ")
SPLITS = ("train", "val", "test")


def features(ms, xyz, side):
    """Match script.js canonicalize -> right-aligned 20 Hz -> handFeatures129."""
    ms, xyz = np.asarray(ms, dtype=float), np.asarray(xyz, dtype=float)
    if ms.ndim != 1 or xyz.shape != (len(ms), 21, 3) or side not in ("L", "R"):
        raise ValueError("Expected timestamps, [N,21,3] and L/R")
    if not np.isfinite(ms).all() or np.any(np.diff(ms) <= 0):
        raise ValueError("Expected strictly increasing timestamps in ms")
    valid = np.isfinite(xyz).all(axis=(1, 2))
    if not valid.any() or not valid[0] or not valid[-1]:
        raise ValueError("Missing endpoint")
    ms, xyz = ms[valid], xyz[valid]
    if (np.diff(ms) > 150).any():
        raise ValueError("Tracking gap over 150 ms")
    xyz = xyz - xyz[:, :1]
    xyz /= np.maximum(.04, np.linalg.norm(xyz[:, 9], axis=1))[:, None, None]
    if side == "L":
        xyz[:, :, 0] *= -1
    grid = ms[-1] - 50 * np.arange(int((ms[-1] - ms[0]) // 50), -1, -1)
    flat = xyz.reshape(-1, 63).astype(np.float32)
    pos = np.stack([np.interp(grid, ms, col) for col in flat.T], axis=1).astype(np.float32)
    delta = np.diff(pos, axis=0, prepend=pos[:1])
    normal = np.cross(pos[:, 15:18].astype(float), pos[:, 51:54].astype(float))
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    normal = np.divide(normal, length, out=np.zeros_like(normal), where=length > 1e-8)
    return np.concatenate([pos, delta, normal], axis=1).astype(np.float32)


def manifest(path, allow_other=False):
    groups = {k: [] for k in SPLITS}
    owners, files = {}, set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            split = row["split"].strip()
            signer = row["signer"].strip().casefold()
            file = (path.parent / row["path"]).resolve()
            if not signer or split not in groups or row["hand"] not in ("L", "R"):
                raise ValueError("Invalid signer, split or hand")
            if owners.setdefault(signer, split) != split:
                raise ValueError("Signer leakage across splits")
            if file in files:
                raise ValueError("Duplicate recording path")
            files.add(file)
            text = " ".join(row["text"].split())
            if not allow_other and not re.fullmatch("[A-Za-z ]+", text):
                raise ValueError("Use the alphabetic subset only. Do not strip digits or punctuation.")
            if allow_other:
                groups[split].append((file, row["hand"], text.upper() if text.isascii() else text, signer))
            else:
                groups[split].append((file, row["hand"], text.upper()))
    if not all(groups.values()):
        raise ValueError("Need nonempty train, val and test splits")
    return groups


def extract_video(file, hand):
    """Extract the requested anatomical side from a local, unmirrored clip."""
    import cv2
    import mediapipe as mp
    if not file.is_file():
        raise FileNotFoundError(file)
    cap = cv2.VideoCapture(str(file))
    times, points = [], []
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open {file}")
        with mp.solutions.holistic.Holistic(model_complexity=1, min_detection_confidence=.55,
                                             min_tracking_confidence=.55) as tracker:
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                times.append(cap.get(cv2.CAP_PROP_POS_MSEC))
                result = tracker.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                found = result.left_hand_landmarks if hand == "L" else result.right_hand_landmarks
                points.append([[p.x, p.y, p.z] for p in found.landmark] if found
                              else np.full((21, 3), np.nan))
    finally:
        cap.release()
    return np.asarray(times), np.asarray(points, dtype=np.float32)


def prepare(path, dest, extractor=extract_video):
    """Preserve source partitions and explicitly account for exclusions."""
    groups = manifest(path, allow_other=True)
    dest.mkdir(exist_ok=False, parents=True)
    with (dest / "data.csv").open("w", newline="") as good, (dest / "excluded.csv").open("w", newline="") as bad:
        accepted, excluded = csv.writer(good), csv.writer(bad)
        accepted.writerow(["split", "signer", "hand", "path", "text"])
        excluded.writerow(["split", "path", "reason"])
        for split, records in groups.items():
            for idx, (file, hand, text, signer) in enumerate(records):
                if not re.fullmatch("[A-Z ]+", text):
                    excluded.writerow([split, file, "outside alphabet"])
                    continue
                ms, xyz = extractor(file, hand)
                try:
                    x = features(ms, xyz, hand)
                    if len(x) < len(text) + sum(a == b for a, b in zip(text, text[1:])):
                        raise ValueError("Insufficient CTC steps")
                except ValueError as error:
                    excluded.writerow([split, file, str(error)])
                    continue
                name = f"{split}-{idx}.npz"
                np.savez_compressed(dest / name, ms=ms, xyz=xyz)
                accepted.writerow([split, signer, hand, name, text])
    manifest(dest / "data.csv")


def sample(item):
    file, hand, text = item
    with np.load(file, allow_pickle=False) as data:
        x = features(data["ms"], data["xyz"], hand)
    y = [VOCAB.index(c) for c in text]
    if len(x) < len(y) + sum(a == b for a, b in zip(y, y[1:])):
        raise ValueError(f"Insufficient CTC steps in {file}")
    return x, y


def edit_distance(ref, hyp):
    row = list(range(len(hyp) + 1))
    for c in ref:
        nxt = [row[0] + 1]
        for j, d in enumerate(hyp):
            nxt.append(min(nxt[-1] + 1, row[j+1] + 1, row[j] + (c != d)))
        row = nxt
    return row[-1]


def greedy(logits):
    out, prev = [], 0
    for idx in logits.argmax(axis=-1):
        if idx and idx != prev:
            out.append(int(idx))
        prev = idx
    return out


def run(args):
    import torch
    from torch import nn
    from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import quantize_dynamic, QuantType

    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)
    data = manifest(args.manifest)
    dest = args.out
    dest.mkdir(exist_ok=True, parents=True)

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(nn.Conv1d(129, 96, 5, padding=2), nn.ReLU())
            self.rnn = nn.GRU(96, 96, batch_first=True, bidirectional=True)
            self.head = nn.Sequential(nn.Linear(192, 128), nn.ReLU(), nn.Linear(128, len(VOCAB)))
            self.register_buffer("temperature", torch.tensor(1.0))

        def forward(self, x, lengths=None):
            x = self.conv(x.transpose(1, 2)).transpose(1, 2)
            if lengths is not None:
                x = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
            x, _ = self.rnn(x)
            if lengths is not None:
                x, _ = pad_packed_sequence(x, batch_first=True)
            return self.head(x) / self.temperature

    def batches(rows):
        for i in range(0, len(rows), args.batch):
            xs, ys = zip(*(sample(item) for item in rows[i:i+args.batch]))
            x = pad_sequence([torch.from_numpy(t) for t in xs], batch_first=True)
            yield (x, torch.tensor([len(t) for t in xs]),
                   torch.tensor([v for seq in ys for v in seq]), torch.tensor([len(t) for t in ys]))

    model = Encoder()
    objective = nn.CTCLoss(blank=0, reduction="sum")
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    for epoch in range(args.epochs):
        rng.shuffle(data["train"])
        total = 0.
        model.train()
        for x, lengths, y, counts in batches(data["train"]):
            optimizer.zero_grad()
            logits = model(x, lengths).transpose(0, 1)
            loss = objective(logits.log_softmax(-1), y, lengths, counts)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite CTC loss")
            (loss / counts.sum()).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total += loss.item()
        print(f"epoch={epoch+1} train_ctc_sum={total:.6f}")

    model.eval()
    scores = {t: 0. for t in (1., .5, .75, 1.25, 1.5, 2., 3., 4.)}
    with torch.no_grad():
        for x, lengths, y, counts in batches(data["val"]):
            logits = model(x, lengths).transpose(0, 1)
            for t in scores:
                scores[t] += objective((logits/t).log_softmax(-1), y, lengths, counts).item()
    best = min(scores, key=scores.get)
    model.temperature.fill_(best)
    torch.save(model.state_dict(), dest / "weights.pt")
    raw, quant = dest / "ctc.onnx", dest / "ctc.int8.onnx"
    torch.onnx.export(model, (torch.zeros(1, 24, 129),), str(raw), opset_version=17,
                      input_names=["hand"], output_names=["logits"], dynamo=False,
                      dynamic_axes={"hand": {1: "T"}, "logits": {1: "T"}})
    onnx.checker.check_model(str(raw))
    # Keep recurrent and convolution operators portable. Quantize dense weights only.
    quantize_dynamic(str(raw), str(quant), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"])
    onnx.checker.check_model(str(quant))
    if not any(n.op_type == "MatMulInteger" for n in onnx.load(str(quant)).graph.node):
        raise RuntimeError("No quantized dense layer found")
    (dest / "labels.json").write_text(json.dumps(VOCAB), encoding="utf-8")
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    report = {"seed": args.seed, "epochs": args.epochs, "batch": args.batch, "threads": args.threads,
              "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              "sequences": {k: len(v) for k, v in data.items()}, "temperature": best,
              "validation_ctc_sum": scores, "held_out": {}}
    for artifact in [raw, quant]:
        session = ort.InferenceSession(str(artifact), options, providers=["CPUExecutionProvider"])
        for size in [24, 37]:
            probe = np.zeros((1, size, 129), dtype=np.float32)
            out = session.run(None, {"hand": probe})[0]
            if out.shape != (1, size, len(VOCAB)) or not np.isfinite(out).all():
                raise ValueError("Invalid dynamic ONNX output")
        errors = chars = 0
        for item in data["test"]:
            x, y = sample(item)
            result = session.run(None, {"hand": x[None]})[0][0]
            if not np.isfinite(result).all():
                raise ValueError("Non-finite test output")
            errors += edit_distance(y, greedy(result))
            chars += len(y)
        report["held_out"][artifact.name] = {"edits": errors, "characters": chars, "greedy_cer": errors/chars}
    summary = json.dumps(report, indent=2, allow_nan=False)
    (dest / "metrics.json").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true", help="Convert local video CSV to NPZ and exit")
    parser.add_argument("--seed", type=int, default=72)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.threads) < 1:
        parser.error("epochs, batch and threads must be positive")
    if args.prepare:
        prepare(args.manifest, args.out)
    else:
        run(args)
