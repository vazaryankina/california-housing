import json
import subprocess
import sys
import time

BASE = [
    "kubectl",
    "--context=mlops",
    "-n", "mlops-dev",
]


def get(*args):
    return json.loads(
        subprocess.check_output(
            BASE + ["get", *args, "-o", "json"],
            text=True,
        )
    )


def pods():
    return [
        p for p in get("pods", "-l", "app=inference")["items"]
        if not p["metadata"].get("deletionTimestamp")
    ]


def ready(pod):
    return any(
        c["type"] == "Ready" and c["status"] == "True"
        for c in pod["status"].get("conditions", [])
    )


def job_signature():
    job = get("job", "model-download")
    return (
        job["metadata"]["uid"],
        job["status"].get("succeeded"),
        job["status"].get("completionTime"),
    )


def pvc_signature():
    pvc = get("pvc", "inference-data")
    return (
        pvc["metadata"]["uid"],
        pvc["spec"]["volumeName"],
        pvc["status"]["phase"],
    )


before = pods()
assert len(before) == 2
assert all(ready(p) for p in before)

deployment = get("deployment", "inference")
container = deployment["spec"]["template"]["spec"]["containers"][0]

assert "readinessProbe" in container
assert "livenessProbe" in container

print("PASS: readiness and liveness probes configured", flush=True)

old_uids = {p["metadata"]["uid"] for p in before}
old_job = job_signature()
old_pvc = pvc_signature()

assert old_job[1] == 1
assert old_pvc[2] == "Bound"

victim = before[0]["metadata"]["name"]

print("Initial Pods:", flush=True)
for p in before:
    print(p["metadata"]["name"], flush=True)

print("Deleting:", victim, flush=True)

subprocess.run(
    BASE + ["delete", "pod", victim, "--timeout=90s"],
    check=True,
)

deadline = time.monotonic() + 180

while time.monotonic() < deadline:
    current = pods()
    current_uids = {p["metadata"]["uid"] for p in current}

    if (
        len(current) == 2
        and all(ready(p) for p in current)
        and len(current_uids - old_uids) == 1
        and len(current_uids & old_uids) == 1
    ):
        break

    time.sleep(2)
else:
    raise RuntimeError("Deployment recovery timeout")

print("Recovered Pods:", flush=True)
for p in current:
    print(p["metadata"]["name"], flush=True)

assert job_signature() == old_job
assert pvc_signature() == old_pvc

print("PASS: two Ready replicas restored", flush=True)
print("PASS: original PVC preserved", flush=True)
print("PASS: model-download Job was not rerun", flush=True)

subprocess.run(
    [sys.executable, "-m", "scripts.check_k8s_pvc"],
    check=True,
)

print("PASS: deployment recovery completed successfully")
