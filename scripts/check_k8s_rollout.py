import json
import subprocess

BASE = ["kubectl", "--context=mlops", "-n", "mlops-dev"]

IMAGE_V1 = (
    "ghcr.io/vazaryankina/california-housing:1.1.0"
    "@sha256:59c7a34b6387ac4532cb583b1e5ba4870bb064bef05ff4136e49d98373cfcd25"
)

IMAGE_V2 = (
    "ghcr.io/vazaryankina/california-housing:1.2.0"
    "@sha256:f0b01567fa4a6b091c802415a5fdae3f49ba533dbd4bba6a18345a5f0a291bc2"
)


def run(*args):
    subprocess.run(BASE + list(args), check=True)


def get(*args):
    return json.loads(
        subprocess.check_output(
            BASE + ["get", *args, "-o", "json"],
            text=True,
        )
    )


def rollout_status():
    run("rollout", "status", "deployment/inference", "--timeout=300s")


def storage_signature():
    pvc = get("pvc", "inference-data")
    job = get("job", "model-download")

    return (
        pvc["metadata"]["uid"],
        pvc["spec"]["volumeName"],
        job["metadata"]["uid"],
        job["status"]["completionTime"],
    )


def check_version(expected_version, expected_image):
    pods = [
        p for p in get("pods", "-l", "app=inference")["items"]
        if not p["metadata"].get("deletionTimestamp")
    ]

    assert len(pods) == 2

    for pod in pods:
        name = pod["metadata"]["name"]

        assert any(
            c["type"] == "Ready" and c["status"] == "True"
            for c in pod["status"]["conditions"]
        )

        container = next(
            c for c in pod["spec"]["containers"]
            if c["name"] == "inference"
        )

        assert container["image"] == expected_image

        result = subprocess.check_output(
            BASE + [
                "exec", name, "-c", "inference", "--",
                "python", "-c",
                "import urllib.request; "
                "print(urllib.request.urlopen("
                "'http://127.0.0.1:8000/v2/models/california-housing', "
                "timeout=10).read().decode())"
            ],
            text=True,
        )

        metadata = json.loads(result)

        assert metadata["name"] == "california-housing"
        assert metadata["versions"] == [expected_version]

        print(name, "MODEL_VERSION:", metadata["versions"], flush=True)

    print(f"PASS: both replicas serve version {expected_version}", flush=True)


print("\n=== BASELINE ===", flush=True)
rollout_status()
check_version("1", IMAGE_V1)

deployment = get("deployment", "inference")
revision = deployment["metadata"]["annotations"][
    "deployment.kubernetes.io/revision"
]

original_storage = storage_signature()

print("\n=== ROLLING UPDATE ===", flush=True)

run(
    "set", "image", "deployment/inference",
    f"inference={IMAGE_V2}",
)

try:
    rollout_status()
    check_version("2", IMAGE_V2)
    assert storage_signature() == original_storage

    print("PASS: rolling update completed", flush=True)

finally:
    print("\n=== ROLLBACK ===", flush=True)

    run(
        "rollout", "undo", "deployment/inference",
        f"--to-revision={revision}",
    )

    rollout_status()
    check_version("1", IMAGE_V1)

    assert storage_signature() == original_storage

    print("PASS: rollback completed", flush=True)

run("rollout", "history", "deployment/inference")

print("PASS: PVC and Job preserved", flush=True)
print("PASS: complete version transition 1 -> 2 -> 1")
