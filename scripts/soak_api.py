"""Bounded endurance test of the existing local housing-dz1 container."""
from __future__ import annotations
import argparse
import asyncio
from pathlib import Path
import time
from scripts import load_api


async def run(seconds: int, report: Path) -> int:
    # Reuse the same loopback-only target, container identity checks,
    # prediction validation, health probes and CPU/RAM sampler.
    args = argparse.Namespace(clients=[5], seconds=seconds, report=report)
    started = time.monotonic()
    print(f'Soak test: 5 clients, {seconds}s, local housing-dz1 only', flush=True)
    async def progress():
        while True:
            await asyncio.sleep(60)
            print(f'Elapsed: {int(time.monotonic() - started)}s; benchmark still running', flush=True)
    task = asyncio.create_task(progress())
    try:
        return await load_api.main(args)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=int, choices=[60, 600, 1800], default=1800)
    parser.add_argument('--report', type=Path, default=Path('reports/load/load_soak_30min.json'))
    args = parser.parse_args()
    return asyncio.run(run(args.seconds, args.report))


if __name__ == '__main__':
    raise SystemExit(cli())
