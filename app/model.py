"""CPU inference for the pinned California Housing MLP (no pickle at runtime)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

REPO = "shalev396/california-housing"
REVISION = "3b04cdba5f8f9433bb135dfc3be2ef5c64ff5179"
WEIGHTS_SHA256 = "9ba86a3eca5919bd6355f6ba81ce720fe507cf48eebcd77095da4d0e37ca0938"
SCALER_SHA256 = "c852a26aa5d11bd18dcdaa3c339888d409f53e9b579130764f7bbc022a02f387"
FEATURES = ("MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude")
ENGINEERED = FEATURES + ("rooms_per_household", "bedrooms_per_room", "population_per_household")
LAYERS = ((0, 11, 256), (3, 256, 128), (6, 128, 64), (9, 64, 1))
MAX_BATCH = 256


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def feature_matrix(rows: np.ndarray) -> np.ndarray:
    """Use float64 preprocessing, matching the source model, then cast before MLP."""
    x = np.asarray(rows, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 8 or not 1 <= x.shape[0] <= MAX_BATCH:
        raise ValueError(f"expected [N, 8], 1 <= N <= {MAX_BATCH}")
    if not np.isfinite(x).all() or np.any(np.abs(x) > np.finfo(np.float32).max):
        raise ValueError("input must contain finite FP32-representable numbers")
    if np.any(x[:, 2] <= 0):
        raise ValueError("AveRooms must be positive")
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        try:
            return np.column_stack((x, x[:, 2], x[:, 3] / x[:, 2], x[:, 5]))
        except FloatingPointError as exc:
            raise ValueError("invalid feature ratio") from exc


class HousingModel:
    def __init__(self, tensors: dict, mean: list | np.ndarray, scale: list | np.ndarray):
        self.mean = np.array(mean, dtype=np.float64, copy=True)
        self.scale = np.array(scale, dtype=np.float64, copy=True)
        if self.mean.shape != (11,) or self.scale.shape != (11,) or not np.isfinite(self.mean).all() or not np.isfinite(self.scale).all() or np.any(self.scale <= 0):
            raise ValueError("invalid scaler parameters")
        expected = {f"net.{i}.{suffix}" for i, _, _ in LAYERS for suffix in ("weight", "bias")}
        if set(tensors) != expected:
            raise ValueError("unexpected tensor names")
        layers = []
        for i, n_in, n_out in LAYERS:
            w, b = (np.array(tensors[f"net.{i}.{s}"], copy=True) for s in ("weight", "bias"))
            if w.shape != (n_out, n_in) or b.shape != (n_out,) or w.dtype != np.float32 or b.dtype != np.float32 or not np.isfinite(w).all() or not np.isfinite(b).all():
                raise ValueError(f"invalid weights in layer {i}")
            w.flags.writeable = b.flags.writeable = False
            layers.append((w, b))
        self.layers = tuple(layers)
        self.mean.flags.writeable = self.scale.flags.writeable = False

    @classmethod
    def load(cls, directory: str | Path) -> HousingModel:
        directory = Path(directory)
        weights = directory / "model.safetensors"
        scaler = directory / "scaler.json"
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("repo") != REPO or manifest.get("revision") != REVISION or manifest.get("source_scaler_sha256") != SCALER_SHA256:
            raise ValueError("unexpected model provenance")
        if sha256(weights) != WEIGHTS_SHA256 or sha256(scaler) != manifest.get("scaler_json_sha256"):
            raise ValueError("artifact checksum mismatch")
        params = json.loads(scaler.read_text(encoding="utf-8"))
        if params["features"] != list(ENGINEERED):
            raise ValueError("unexpected feature order")
        return cls(load_file(str(weights)), params["mean"], params["scale"])

    def predict_value(self, rows: np.ndarray) -> np.ndarray:
        """Return [N,1] predictions in $100k, clipped at zero as upstream."""
        x = feature_matrix(rows)
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                x = ((x - self.mean) / self.scale).astype(np.float32)
                for j, (w, b) in enumerate(self.layers):
                    x = x @ w.T + b
                    if j < len(self.layers) - 1:
                        x = np.maximum(x, np.float32(0))
                    if not np.isfinite(x).all():
                        raise ValueError("non-finite intermediate result")
        except FloatingPointError as exc:
            raise ValueError("input outside numerical inference range") from exc
        return np.maximum(x.astype(np.float64), 0.0)

    def predict_usd(self, rows: np.ndarray) -> np.ndarray:
        return np.round(self.predict_value(rows) * 100_000, 2)
