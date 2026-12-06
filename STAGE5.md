# Stage 5 — Docker

This update is applied to the existing project. It does not replace downloaded weights, application code or the venv. `reports/fuzz_local_summary.json` aggregates 12 runs from the supplied Mac terminal transcript; the first two runs share seeds with later runs, so these are executed checks, not unique cases.

## Build (Docker Desktop running)

```sh
docker version
docker buildx version
docker buildx build --platform linux/amd64 --load -t california-housing:1.0.0 .
```

Target amd64 is provisional until the course confirms its runner architecture. On Apple Silicon this may use emulation. Do not compare benchmark numbers under emulation with native x86. Build a native local tag if required for performance testing and document the architecture.

```sh
docker image inspect california-housing:1.0.0 --format '{{.Os}}/{{.Architecture}} size={{.Size}} bytes user={{.Config.User}}'
docker run -d --name housing-dz1 --platform linux/amd64 --cpus=4 --memory=4g --read-only --tmpfs /tmp:rw,noexec,nosuid,size=64m --cap-drop=ALL --security-opt=no-new-privileges -p 127.0.0.1:8001:8000 california-housing:1.0.0
docker logs housing-dz1
curl -fsS http://127.0.0.1:8001/v2/health/ready
python -m scripts.check_api --url http://127.0.0.1:8001
docker exec housing-dz1 python -m pip list --format=json > reports/container-packages.json
docker exec housing-dz1 python -m pip check
docker stats --no-stream housing-dz1
```

4 GiB is an intentionally smaller local limit, not the course's 16 GiB. If Docker Desktop has sufficient memory and CPUs, reproduce the course limits with `--memory=16g`. The actual registry compressed size will be checked after publishing; `docker image inspect` reports local size, not registry transfer size. `docker scout sbom --format spdx local://california-housing:1.0.0 > reports/sbom.spdx.json` generates a full SBOM if Docker Scout is installed. `pip list` is only a Python inventory, not an SBOM.

The runtime pins include direct and transitive dependencies; image digest and wheel hashes remain unpinned. The build is not tested here (no Docker engine). Do not label the image approved until the instructor clarifies NumPy and transitive packages, and the OIP platform value `numpy_safetensors` (honest custom backend identifier, but not one of the enumerated platform names). The current code is unchanged; if strict platform enumeration is required, use a real compatible backend rather than relabeling it.
