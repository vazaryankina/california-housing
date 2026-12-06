"""Prepare immutable runtime artifacts and check numerical parity with PyTorch.
Run in a disposable, unprivileged environment: upstream joblib is a pickle.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import urllib.request
import warnings
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from app.model import (REPO, REVISION, WEIGHTS_SHA256, SCALER_SHA256, FEATURES,
                       ENGINEERED, LAYERS, HousingModel, sha256)


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def retrieve(name, dest, source):
    if source:
        shutil.copyfile(source / name, dest)
    else:
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read(2_000_001)
        if len(data) > 2_000_000:
            raise ValueError(f"unexpected file size: {name}")
        dest.write_bytes(data)


def parity(model, scaler, tensors):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    modules = []
    for i, n_in, n_out in LAYERS:
        modules.append(nn.Linear(n_in, n_out))
        if i != 9:
            modules.extend((nn.ReLU(), nn.Dropout(0.15)))
    net = nn.Sequential(*modules)
    net.load_state_dict({k.removeprefix("net."): torch.from_numpy(v.copy()) for k, v in tensors.items()}, strict=True)
    net.eval()
    rng = np.random.default_rng(42)
    # Synthetic test inputs in plausible ranges; not a model-quality dataset.
    low = [0.5, 1, 1, 0.3, 10, 0.5, 32, -125]
    high = [15, 52, 15, 3, 10000, 8, 42, -114]
    rows = np.vstack((json.loads(Path("examples/rows.json").read_text()), rng.uniform(low, high, size=(128, 8))))
    # Independent reference preprocessing based on the published feature formulas.
    cols = {key: rows[:, j] for j, key in enumerate(FEATURES)}
    cols.update(rooms_per_household=cols["AveRooms"], bedrooms_per_room=cols["AveBedrms"] / cols["AveRooms"], population_per_household=cols["AveOccup"])
    matrix = np.stack([cols[k] for k in ENGINEERED], axis=1)
    with torch.inference_mode():
        ref = net(torch.as_tensor(scaler.transform(matrix), dtype=torch.float32)).numpy().astype(np.float64).clip(min=0)
    actual = model.predict_value(rows)
    np.testing.assert_allclose(actual, ref, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(model.predict_value(rows[:1]), actual[:1], rtol=1e-5, atol=1e-6)
    return {"passed": True, "rows": len(rows), "rtol": 1e-5, "atol_target_units": 1e-6,
            "max_abs_difference_usd": float(np.max(np.abs(actual-ref)) * 100_000),
            "example_predictions_usd": model.predict_usd(rows[:2]).ravel().tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trust-upstream-pickle", action="store_true", help="explicitly trust the pinned upstream scaler after reviewing provenance")
    p.add_argument("--source-dir", type=Path, help="optional directory with manually downloaded pinned files")
    p.add_argument("--output", type=Path, default=Path("models/california-housing"))
    args = p.parse_args()
    if not args.trust_upstream_pickle:
        p.error("joblib can execute code; review the source and use a disposable environment, then explicitly pass --trust-upstream-pickle")
    if args.output.exists():
        p.error("output already exists; choose a fresh directory")
    import joblib
    import sklearn
    from sklearn.preprocessing import StandardScaler
    import torch
    import safetensors
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        temp = Path(temp)
        raw, bundle = temp / "raw", temp / "bundle"
        raw.mkdir(); bundle.mkdir()
        for name in ("model.safetensors", "scaler.joblib", "config.json", "LICENSE"):
            retrieve(name, raw / name, args.source_dir)
        for name, expected in (("model.safetensors", WEIGHTS_SHA256), ("scaler.joblib", SCALER_SHA256)):
            if sha256(raw / name) != expected:
                raise ValueError(f"SHA256 mismatch: {name}")
        cfg = json.loads((raw / "config.json").read_text())
        if cfg["features"] != list(ENGINEERED) or cfg["raw_features"] != list(FEATURES) or cfg["in_features"] != 11 or cfg["hidden_units"] != [256,128,64] or cfg["dropout"] != 0.15 or cfg["target_unit_usd"] != 100000:
            raise ValueError("unexpected upstream configuration")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            scaler = joblib.load(raw / "scaler.joblib")
        if type(scaler) is not StandardScaler or scaler.n_features_in_ != 11 or not scaler.with_mean or not scaler.with_std:
            raise ValueError("unexpected scaler")
        tensors = load_file(str(raw / "model.safetensors"))
        model = HousingModel(tensors, scaler.mean_, scaler.scale_)
        results = parity(model, scaler, tensors)
        for name in ("model.safetensors", "config.json", "LICENSE"):
            shutil.copyfile(raw / name, bundle / name)
        save_json(bundle / "scaler.json", {"features": list(ENGINEERED), "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()})
        save_json(bundle / "manifest.json", {"repo": REPO, "revision": REVISION, "weights_sha256": WEIGHTS_SHA256,
                  "source_scaler_sha256": SCALER_SHA256, "scaler_json_sha256": sha256(bundle / "scaler.json"),
                  "config_sha256": sha256(bundle / "config.json"),
                  "preparation_versions": {"numpy": np.__version__, "scikit-learn": sklearn.__version__, "joblib": joblib.__version__, "torch": torch.__version__, "safetensors": safetensors.__version__},
                  "upstream_versions": cfg.get("versions", {}), "load_warnings": [str(w.message) for w in caught]})
        save_json(bundle / "parity.json", results)
        HousingModel.load(bundle)  # Verify the runtime-only loader before publishing locally.
        bundle.rename(args.output)
    print(json.dumps(results, indent=2))
    print(f"Prepared and verified: {args.output}")


if __name__ == "__main__":
    main()
