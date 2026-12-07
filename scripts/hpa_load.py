import json
import time
import http.client
from concurrent.futures import ThreadPoolExecutor

HOST = "inference"
PORT = 8000
WORKERS = 16
DURATION = 180
BATCH = 256

row = [8.33, 41, 6.98, 1.02, 322, 2.56, 37.88, -122.23]

payload = json.dumps({
    "inputs": [{
        "name": "features",
        "datatype": "FP32",
        "shape": [BATCH, 8],
        "data": row * BATCH
    }]
}).encode()

deadline = time.monotonic() + DURATION


def worker():
    success = rejected = errors = 0
    conn = None

    while time.monotonic() < deadline:
        try:
            if conn is None:
                conn = http.client.HTTPConnection(
                    HOST, PORT, timeout=5
                )

            conn.request(
                "POST",
                "/v2/models/california-housing/infer",
                body=payload,
                headers={"Content-Type": "application/json"}
            )

            response = conn.getresponse()
            response.read()

            if response.status == 200:
                success += 1
            elif response.status == 503:
                rejected += 1
            else:
                errors += 1

            if (success + rejected + errors) % 50 == 0:
                conn.close()
                conn = None

        except Exception:
            errors += 1
            if conn:
                conn.close()
            conn = None
            time.sleep(0.1)

    if conn:
        conn.close()

    return success, rejected, errors


print("Starting HPA inference load", flush=True)
print(f"Workers: {WORKERS}, batch: {BATCH}", flush=True)

with ThreadPoolExecutor(max_workers=WORKERS) as pool:
    results = list(pool.map(lambda _: worker(), range(WORKERS)))

success, rejected, errors = map(sum, zip(*results))

print(json.dumps({
    "successful_requests": success,
    "rejected_503": rejected,
    "errors": errors,
    "processed_rows": success * BATCH
}, indent=2))

assert success > 0
