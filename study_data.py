"""Fetch and verify the reference datasets used by the chapter notebooks."""
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.request import urlopen

import numpy as np


COMPANION = (
    "https://raw.githubusercontent.com/iamtrask/Grokking-Deep-Learning/"
    "e665168b4aefe3256360951504103cf98827ca51/"
)
SOURCES = {
    "mnist.npz": (
        "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
        "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1",
    ),
    "reviews.txt": (
        COMPANION + "reviews.txt",
        "d7c2f21e5c8f5240859910ba5331b9baa88310aa978dbd8747ebd4ff6ebbefa6",
    ),
    "labels.txt": (
        COMPANION + "labels.txt",
        "301d18424e95957a000293f5d8393239451d7f54622a8f21613172aebe64ca06",
    ),
    "shakespear.txt": (
        COMPANION + "shakespear.txt",
        "c879e55c5e318b9d978064e246306e01d60be15a50f64d9438daeaeacbc119e8",
    ),
    "ham.txt": (
        COMPANION + "ham.txt",
        "5847a3f2858c09b3189bb91cf98abff6ec90e9e85b54b696837be37e1b54b7c2",
    ),
    "spam.txt": (
        COMPANION + "spam.txt",
        "e5152010eac51ae9db110580114f43f821ca3eb0db7ffb47f274304935809e10",
    ),
    "qa1_single-supporting-fact_train.txt": (
        COMPANION + "tasksv11/en/qa1_single-supporting-fact_train.txt",
        "c64ba9b1a49bbb111ffc4cd2ae4f129d25c012399dd7ade9679eea464b9afb05",
    ),
    "qa1_single-supporting-fact_test.txt": (
        COMPANION + "tasksv11/en/qa1_single-supporting-fact_test.txt",
        "55acf66cef2f6d798e2aa1d056e1ec8f24e910ea9215b639450574321132959b",
    ),
}


def data_path(name):
    """Return a verified local file, downloading it on the first use."""
    url, expected_hash = SOURCES[name]
    default = Path(__file__).resolve().parent / ".data"
    cache = Path(os.environ.get("GROKKING_DATA_DIR", default)).expanduser()
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / name
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected_hash:
        return path

    for attempt in range(3):
        try:
            with urlopen(url, timeout=60) as response:
                payload = response.read()
            if hashlib.sha256(payload).hexdigest() != expected_hash:
                raise ValueError(f"Checksum mismatch for {name}")
            break
        except OSError as error:
            if attempt == 2:
                raise OSError(f"Could not fetch {name} from {url}") from error
            sleep(2 ** attempt)

    with NamedTemporaryFile(dir=cache, delete=False) as temp:
        temp_path = Path(temp.name)
        temp.write(payload)
    try:
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
    return path


def mnist_sample(train_count, validation_count, test_count, seed=2026):
    """Draw disjoint train and validation rows and an official test subset."""
    rng = np.random.default_rng(seed)
    with np.load(data_path("mnist.npz"), allow_pickle=False) as data:
        order = rng.permutation(len(data["y_train"]))
        train = order[:train_count]
        validation = order[train_count:train_count + validation_count]
        test = rng.permutation(len(data["y_test"]))[:test_count]
        x_train, y_train = data["x_train"], data["y_train"]
        x_test, y_test = data["x_test"], data["y_test"]
        return tuple(
            (images[indices].astype(np.float32) / 255, labels[indices].astype(int))
            for images, labels, indices in (
                (x_train, y_train, train),
                (x_train, y_train, validation),
                (x_test, y_test, test),
            )
        )
