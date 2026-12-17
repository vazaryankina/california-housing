"""Run the existing bounded HTTP fuzz suite with a same-container direct oracle.
Only the project's own loopback service is tested; no image changes are needed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scripts.fuzz_api import run

ORACLE = r'''
import json, os, sys
import numpy as np
from app.model import HousingModel
model = HousingModel.load(os.environ.get("MODEL_PATH", "/app/models/california-housing"))
print(json.dumps({"ready": True}), flush=True)
for line in sys.stdin:
    rows = np.asarray(json.loads(line), dtype=np.float32)
    try:
        result = {"predictions": model.predict_usd(rows).tolist()}
    except ValueError as exc:
        result = {"invalid_input": str(exc)}
    print(json.dumps(result, allow_nan=False), flush=True)
'''


class DockerOracle:
    def __init__(self, container: str):
        self.process = subprocess.Popen(
            ["docker", "exec", "-i", container, "python", "-u", "-c", ORACLE],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
        )

    def _read(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"Docker oracle closed its output (exit={self.process.poll()})")
        try:
            return json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError("Invalid JSON from Docker oracle") from exc

    def __enter__(self):
        try:
            if self._read() != {"ready": True}:
                raise RuntimeError("Docker oracle startup failed")
            return self
        except BaseException:
            self.close()
            raise

    def predict_usd(self, rows):
        try:
            self.process.stdin.write(json.dumps(np.asarray(rows, dtype=np.float32).tolist(), allow_nan=False) + "\n")
            self.process.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise RuntimeError("Docker oracle communication failed") from exc
        result = self._read()
        if "invalid_input" in result:
            raise ValueError(result["invalid_input"])
        if "predictions" not in result:
            raise RuntimeError("Unexpected Docker oracle response")
        return np.asarray(result["predictions"], dtype=np.float64)

    def close(self):
        try:
            self.process.stdin.close()
        except OSError:
            pass
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()

    def __exit__(self, *exc):
        self.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--container", default="housing-dz1")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--seed", type=int, default=1024)
    p.add_argument("--rounds", type=int, choices=range(1,1001), default=1000, metavar="1..1000")
    p.add_argument("--report", default="reports/fuzz/fuzz_same_runtime_seed1024.json")
    args = p.parse_args()
    info = json.loads(subprocess.check_output(["docker", "inspect", args.container], text=True))[0]
    if not info["State"]["Running"]:
        raise SystemExit("The Docker container is not running")
    bindings = info["NetworkSettings"]["Ports"].get("8000/tcp") or []
    if not any(b["HostPort"] == str(args.port) and b["HostIp"] in {"127.0.0.1", "0.0.0.0"} for b in bindings):
        raise SystemExit("Container port mapping does not match the loopback HTTP target")
    with DockerOracle(args.container) as oracle:
        report = run(oracle, port=args.port, seed=args.seed, rounds=args.rounds)
    report["counts"].setdefault("failed", 0)
    report["reference"] = {"kind": "direct_inference_same_container", "container_id": info["Id"], "image_id": info["Image"], "rtol": 1e-5, "atol_usd": 0.01}
    after = json.loads(subprocess.check_output(["docker", "inspect", args.container], text=True))[0]
    report["container_state"] = {"running": after["State"]["Running"], "oom_killed": after["State"]["OOMKilled"], "restart_count_before": info["RestartCount"], "restart_count_after": after["RestartCount"], "same_start_time": after["State"]["StartedAt"] == info["State"]["StartedAt"], "same_container": after["Id"] == info["Id"]}
    state = report["container_state"]
    report["passed"] = bool(report["passed"] and state["running"] and not state["oom_killed"] and state["same_start_time"] and state["same_container"] and state["restart_count_before"] == state["restart_count_after"])
    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Report: {path}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
