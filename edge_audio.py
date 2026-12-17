"""Train, benchmark, and run a CPU-only spoken-digit classifier."""

import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from math import gcd
from pathlib import Path, PurePosixPath
import platform
import re
from time import perf_counter, perf_counter_ns
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy import fft, signal
from scipy.io import wavfile


DATA_URL = "https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/refs/tags/v1.0.9"
DATA_SHA = "73e416b9a691483782a97e61ee1857117298fae6d39479a0be99a6f7a1490a89"
SAMPLE_RATE = 8000
FRAME = 200
HOP = 80
FFT_SIZE = 256
DEMO_SPEAKER = "yweweler"
TEMPORAL_BINS = 12
TRAIN_SNRS = (10, 20, 5)
WAV_NAME = re.compile(r"([0-9])_([a-z]+)_[0-9]+\.wav")
MAX_WAV_BYTES = 4 * 1024 * 1024
DEFAULT_OUTPUT = Path("results")


def mel_filters():
    frequencies = np.fft.rfftfreq(FFT_SIZE, 1 / SAMPLE_RATE)
    low, high = 2595 * np.log10(1 + np.array([80, 3800]) / 700)
    edges = 700 * (10 ** (np.linspace(low, high, 28) / 2595) - 1)
    rising = (frequencies - edges[:-2, None]) / np.diff(edges)[:-1, None]
    falling = (edges[2:, None] - frequencies) / np.diff(edges)[1:, None]
    return np.maximum(0, np.minimum(rising, falling)).astype(np.float32)


FILTERS = mel_filters()
WINDOW = np.hanning(FRAME).astype(np.float32)


def read_wav(data):
    if len(data) > MAX_WAV_BYTES:
        raise ValueError("WAV exceeds 4 MiB.")
    rate, samples = wavfile.read(BytesIO(data))
    if not 8000 <= rate <= 96000:
        raise ValueError("Use a WAV sample rate from 8 to 96 kHz.")
    if not 0 < len(samples) <= 3 * rate:
        raise ValueError("Record a single digit in a WAV of at most 3 seconds.")
    if samples.ndim == 2 and samples.shape[1] not in (1, 2):
        raise ValueError("Use mono or stereo audio.")
    if samples.dtype == np.uint8:
        samples = (samples.astype(np.float32) - 128) / 128
    elif np.issubdtype(samples.dtype, np.signedinteger):
        samples = samples.astype(np.float32) / np.float32(-np.iinfo(samples.dtype).min)
    elif np.issubdtype(samples.dtype, np.floating):
        samples = samples.astype(np.float32)
    else:
        raise ValueError("Use PCM or floating-point WAV audio.")
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if not np.isfinite(samples).all():
        raise ValueError("WAV contains non-finite samples.")
    if rate != SAMPLE_RATE:
        divisor = gcd(rate, SAMPLE_RATE)
        samples = signal.resample_poly(samples, SAMPLE_RATE // divisor, rate // divisor)
    return samples


def extract_features(samples):
    samples = samples - np.mean(samples)
    peak = np.max(np.abs(samples))
    if peak < 1e-5:
        raise ValueError("No audible signal in WAV.")
    active = np.flatnonzero(np.abs(samples) > peak * 0.055)
    segment = samples[max(0, active[0] - HOP):active[-1] + HOP + 1] / peak
    emphasized = np.concatenate((segment[:1], segment[1:] - 0.97 * segment[:-1]))
    emphasized = np.pad(emphasized, (0, max(0, FRAME + 3 * HOP - len(emphasized))))
    frames = np.lib.stride_tricks.sliding_window_view(emphasized, FRAME)[::HOP]
    spectrum = np.abs(fft.rfft(frames * WINDOW, n=FFT_SIZE)) ** 2
    log_mel = np.log(np.maximum(spectrum @ FILTERS.T, 1e-7))
    cepstra = fft.dct(log_mel, type=2, axis=1, norm="ortho")[:, 1:14]
    positions = np.linspace(0, len(cepstra) - 1, TEMPORAL_BINS)
    left = positions.astype(np.int32)
    right = np.minimum(left + 1, len(cepstra) - 1)
    fraction = (positions - left).astype(np.float32)[:, None]
    timeline = cepstra[left] * (1 - fraction) + cepstra[right] * fraction
    pooled = [part.mean(axis=0) for part in np.array_split(cepstra, 4)]
    return np.concatenate([timeline.ravel(), *pooled, cepstra.std(axis=0)]).astype(np.float32)


def quantize_columns(weights):
    scales = np.maximum(np.max(np.abs(weights), axis=0) / 127, 1e-12)
    return np.rint(weights / scales).clip(-127, 127).astype(np.int8), scales


def integer_layer(values, weight, weight_scale, bias):
    scale = np.maximum(np.max(np.abs(values), axis=-1, keepdims=True) / 127, 1e-12)
    quantized = np.rint(values / scale).clip(-127, 127).astype(np.int32)
    accumulators = quantized @ weight
    return accumulators.astype(np.float32) * scale * weight_scale + bias


@dataclass
class Model:
    params: dict

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            params = {key: archive[key] for key in archive.files}
        for key in ("q1", "q2"):
            if key in params:
                params[key] = params[key].astype(np.int32)
        return cls(params)

    def logits(self, features):
        p = self.params
        features = (features - p["mean"]) / p["std"]
        if "q1" in p:
            hidden = np.maximum(integer_layer(features, p["q1"], p["s1"], p["b1"]), 0)
            return integer_layer(hidden, p["q2"], p["s2"], p["b2"])
        hidden = np.maximum(features @ p["w1"] + p["b1"], 0)
        return hidden @ p["w2"] + p["b2"]

    def predict(self, features):
        return np.argmax(self.logits(features), axis=-1)


def read_data(archive_path):
    raw = archive_path.read_bytes()
    if sha256(raw).hexdigest() != DATA_SHA:
        raise ValueError("Dataset SHA-256 does not match FSDD v1.0.9.")
    rows = []
    with ZipFile(BytesIO(raw)) as archive:
        for name in sorted(archive.namelist()):
            entry = PurePosixPath(name)
            match = WAV_NAME.fullmatch(entry.name)
            if entry.parent.name == "recordings" and match:
                digit, speaker = match.groups()
                rows.append((entry.name, int(digit), speaker, archive.read(name)))
    if len(rows) != 2500 or len({row[2] for row in rows}) != 5:
        raise ValueError("Expected FSDD v1.0.9 with 2,500 clips and five speakers.")
    return rows


def fetch(path):
    if path.exists():
        read_data(path)
        return
    with urlopen(DATA_URL, timeout=45) as response:
        raw = response.read(40 * 1024 * 1024)
    if sha256(raw).hexdigest() != DATA_SHA:
        raise ValueError("Downloaded dataset did not pass the SHA-256 check.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)


def fit(features, labels):
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(features)
    net = MLPClassifier(hidden_layer_sizes=(64,), max_iter=170, n_iter_no_change=14,
                        tol=0.0003, alpha=0.003, random_state=42)
    net.fit(scaler.transform(features), labels)
    w1, w2 = (w.astype(np.float32) for w in net.coefs_)
    b1, b2 = (b.astype(np.float32) for b in net.intercepts_)
    common = dict(mean=scaler.mean_.astype(np.float32), std=scaler.scale_.astype(np.float32),
                  b1=b1, b2=b2)
    q1, s1 = quantize_columns(w1)
    q2, s2 = quantize_columns(w2)
    fp = dict(common, w1=w1, w2=w2)
    quantized = dict(common, q1=q1, s1=s1, q2=q2, s2=s2)
    return fp, quantized


def with_noise(samples, snr, rng):
    noise = rng.standard_normal(len(samples)).astype(np.float32)
    target = np.sqrt(np.mean(samples**2)) * 10 ** (-snr / 20)
    return samples + noise * (target / np.sqrt(np.mean(noise**2)))


def cpu_name():
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def benchmark(models, clips):
    prepared = [extract_features(read_wav(clip)) for clip in clips]
    durations = {name: {"head": [], "wav": []} for name in models}
    for name, model in models.items():
        for clip, item in zip(clips[:30], prepared[:30]):
            model.predict(item)
            model.predict(extract_features(read_wav(clip)))
    order = list(models.items())
    for repeat in range(3):
        ordered = order if repeat % 2 == 0 else order[::-1]
        for clip, item in zip(clips, prepared):
            for name, model in ordered:
                start = perf_counter_ns()
                model.predict(item)
                durations[name]["head"].append((perf_counter_ns() - start) / 1e6)
                start = perf_counter_ns()
                model.predict(extract_features(read_wav(clip)))
                durations[name]["wav"].append((perf_counter_ns() - start) / 1e6)
    return {
        name: {stage: {"p50_ms": float(np.median(samples)), "p95_ms": float(np.percentile(samples, 95)),
                       "count": len(samples)} for stage, samples in stages.items()}
        for name, stages in durations.items()
    }


def run_experiment(archive_path, output):
    import sklearn
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    from threadpoolctl import threadpool_limits

    begin = perf_counter()
    rows = read_data(archive_path)
    output.mkdir(parents=True, exist_ok=True)
    labels = np.array([row[1] for row in rows])
    speakers = np.array([row[2] for row in rows])
    recordings = [read_wav(row[3]) for row in rows]
    scores = []
    all_predictions = {}
    with threadpool_limits(limits=1):
        evaluation_rng = np.random.default_rng(42)
        augmentation_rng = np.random.default_rng(123)
        features = {"clean": np.stack([extract_features(samples) for samples in recordings])}
        for snr in (15, 5):
            features[f"awgn_{snr}db"] = np.stack(
                [extract_features(with_noise(samples, snr, evaluation_rng)) for samples in recordings]
            )
        for speaker in sorted(set(speakers)):
            test = speakers == speaker
            training_audio = [samples for samples, voice in zip(recordings, speakers) if voice != speaker]
            training_features = [features["clean"][~test]]
            for snr in TRAIN_SNRS:
                training_features.append(np.stack(
                    [extract_features(with_noise(samples, snr, augmentation_rng)) for samples in training_audio]
                ))
            clean_fp, _ = fit(training_features[0], labels[~test])
            fp, quantized = fit(np.concatenate(training_features), np.tile(labels[~test], len(training_features)))
            models = {"clean_only_fp32": Model(clean_fp), "fp32": Model(fp), "int8": Model(quantized)}
            if speaker == DEMO_SPEAKER:
                np.savez(output / "fp32.npz", **fp)
                np.savez(output / "int8.npz", **quantized)
                demo = output / "samples"
                demo.mkdir(exist_ok=True)
                for filename, _, voice, audio in rows:
                    if voice == speaker and filename.endswith("_0.wav"):
                        (demo / filename).write_bytes(audio)
                clips = [row[3] for row in rows if row[2] == speaker]
                timing = benchmark({name: Model.load(output / f"{name}.npz") for name in ("fp32", "int8")}, clips)
            for condition, vectors in features.items():
                for name, model in models.items():
                    prediction = model.predict(vectors[test])
                    all_predictions.setdefault((condition, name), np.empty_like(labels))[test] = prediction
                    scores.append(dict(speaker=speaker, condition=condition, model=name,
                                       n=int(test.sum()), accuracy=accuracy_score(labels[test], prediction),
                                       macro_f1=f1_score(labels[test], prediction, average="macro")))
    with (output / "speaker_scores.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    report = {
        "dataset": "FSDD v1.0.9",
        "split": "leave-one-speaker-out",
        "training_noise_snrs_db": TRAIN_SNRS,
        "clip_count": len(rows),
        "speakers": sorted(set(speakers)),
        "demo_heldout_speaker": DEMO_SPEAKER,
        "cpu": cpu_name(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "warm_benchmark_ms": timing,
        "model_bytes": {name: (output / f"{name}.npz").stat().st_size for name in ("fp32", "int8")},
        "aggregate": [
            dict(condition=condition, model=name, accuracy=accuracy_score(labels, prediction),
                 macro_f1=f1_score(labels, prediction, average="macro"))
            for (condition, name), prediction in all_predictions.items()
        ],
        "clean_int8_confusion_matrix": confusion_matrix(labels, all_predictions[("clean", "int8")]).tolist(),
        "experiment_seconds": perf_counter() - begin,
    }
    print(json.dumps(report, indent=2))
    (output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    download = commands.add_parser("fetch", help="Download and verify the FSDD dataset.")
    download.add_argument("--dataset", type=Path, default=Path("data/fsdd.zip"))
    train = commands.add_parser("train", help="Run speaker-held-out training and CPU benchmarks.")
    train.add_argument("--dataset", type=Path, default=Path("data/fsdd.zip"))
    train.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    predict = commands.add_parser("predict", help="Recognize one spoken digit from a WAV.")
    predict.add_argument("wav", type=Path)
    predict.add_argument("--model", type=Path, default=DEFAULT_OUTPUT / "fp32.npz")
    args = cli.parse_args()
    try:
        if args.command == "fetch":
            fetch(args.dataset)
            print(f"Verified {args.dataset}")
        elif args.command == "train":
            run_experiment(args.dataset, args.output)
        else:
            if args.wav.stat().st_size > MAX_WAV_BYTES:
                raise ValueError("WAV exceeds 4 MiB.")
            model = Model.load(args.model)
            features = extract_features(read_wav(args.wav.read_bytes()))
            print(json.dumps({"digit": int(model.predict(features))}))
    except (OSError, ValueError, EOFError, KeyError) as error:
        cli.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
