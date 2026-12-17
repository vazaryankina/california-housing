"""Bounded batch benchmark for the local housing-dz1 container only."""
from __future__ import annotations
import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import csv
import json
import math
from pathlib import Path
import time
import httpx
from scripts import load_api as common

CLIENTS = 5
BATCHES = (1, 16, 64, 128, 256)


def payload(n):
    return {'id': 'batch-demo', 'inputs': [{'name': 'features', 'datatype': 'FP32',
            'shape': [n, 8], 'data': common.ROW * n}]}


def valid(r, n, reference=None):
    try:
        obj = r.json()
        if r.status_code != 200 or obj['model_name'] != 'california-housing' or obj['model_version'] != '1' or obj['id'] != 'batch-demo' or len(obj['outputs']) != 1:
            return False
        o = obj['outputs'][0]
        if o['name'] != 'price_usd' or o['datatype'] != 'FP64' or o['shape'] != [n, 1] or len(o['data']) != n:
            return False
        return all(type(x) in (float, int) and math.isfinite(x) and (reference is None or math.isclose(x, reference, rel_tol=1e-5, abs_tol=.01)) for x in o['data'])
    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
        return False


async def phase(n, seconds):
    counts = Counter(); all_ms = []; ok_ms = []; samples = []; stop = asyncio.Event()
    limits = httpx.Limits(max_connections=CLIENTS, max_keepalive_connections=CLIENTS)
    data = payload(n)
    async with httpx.AsyncClient(base_url=common.BASE, timeout=5, limits=limits, trust_env=False) as client, httpx.AsyncClient(base_url=common.BASE, timeout=3, trust_env=False) as monitor:
        single = await monitor.post(common.INFER, json=payload(1))
        if not valid(single, 1): raise RuntimeError('Invalid single-row reference')
        ref = single.json()['outputs'][0]['data'][0]
        warm = await monitor.post(common.INFER, json=data)
        if not valid(warm, n, ref): raise RuntimeError('Batch preflight failed')
        start = time.perf_counter(); deadline = start + seconds
        async def sample():
            while not stop.is_set():
                record = {'elapsed_s': round(time.perf_counter()-start, 3), **await common.probe(monitor)}
                try:
                    obj = json.loads(await asyncio.to_thread(common.docker, 'stats', '--no-stream', '--format', '{{json .}}', common.CONTAINER))
                    record.update(cpu_percent=obj['CPUPerc'], memory_usage=obj['MemUsage'], memory_percent=obj['MemPerc'], pids=obj['PIDs'])
                except Exception as exc:
                    record['stats_error'] = str(exc)
                samples.append(record)
                try: await asyncio.wait_for(stop.wait(), timeout=2)
                except TimeoutError: pass
        async def worker():
            while time.perf_counter() < deadline:
                t = time.perf_counter()
                try:
                    r = await client.post(common.INFER, json=data)
                    ms = (time.perf_counter()-t)*1000
                    all_ms.append(ms); counts[str(r.status_code)] += 1
                    if r.status_code == 200 and valid(r, n, ref):
                        counts['valid_200'] += 1; ok_ms.append(ms)
                    elif r.status_code == 503:
                        try: good = r.json().get('error') == 'Inference capacity exhausted'
                        except (ValueError, AttributeError): good = False
                        counts['controlled_503' if good else 'other_503'] += 1
                except httpx.RequestError:
                    all_ms.append((time.perf_counter()-t)*1000); counts['transport_error'] += 1
        task = asyncio.create_task(sample())
        try: await asyncio.gather(*(worker() for _ in range(CLIENTS)))
        finally:
            elapsed = time.perf_counter()-start; stop.set(); await task
        post = await common.probe(monitor)
        try: recovered = valid(await monitor.post(common.INFER, json=data), n, ref)
        except httpx.RequestError: recovered = False
    total = len(all_ms); good = counts['valid_200']; controlled = counts['controlled_503']; unexpected = total-good-controlled
    healthy = bool(samples) and all(s['live'] and s['ready'] for s in samples) and post['live'] and post['ready']
    complete = bool(samples) and all('stats_error' not in s for s in samples)
    return dict(batch=n, clients=CLIENTS, planned_seconds=seconds, elapsed_seconds=round(elapsed,3), attempts=total,
                successful_requests=good, successful_rows=good*n, controlled_503=controlled, unexpected=unexpected,
                success_percent=round(100*good/total,4) if total else 0, successful_rps=round(good/elapsed,2),
                rows_per_second=round(good*n/elapsed,2), statuses=dict(counts), latency_all=common.metrics(all_ms),
                latency_success=common.metrics(ok_ms), health_ok=healthy, recovery_ok=recovered, stats_complete=complete,
                samples=samples, passed=bool(good and unexpected==0 and healthy and recovered and complete))


def save(report, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2)+'\n')
    fields = ['batch','clients','elapsed_seconds','attempts','successful_requests','successful_rows','controlled_503','unexpected','success_percent','successful_rps','rows_per_second','p50_ms','p95_ms','p99_ms','health_ok','recovery_ok','stats_complete','passed']
    with path.with_suffix('.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for p in report['phases']:
            w.writerow({k:p.get(k,p['latency_success'].get(k)) for k in fields})


async def run(args):
    before = await asyncio.to_thread(common.snapshot)
    if not before['running'] or before['oom'] or before['health'] != 'healthy': raise RuntimeError('Container must be healthy before benchmark')
    report = dict(started_utc=datetime.now(timezone.utc).isoformat(), target=common.BASE, mode='closed_loop_repeated_row_batch', container_before=before, phases=[], passed=False)
    for i, n in enumerate(args.batches):
        try: p = await phase(n,args.seconds)
        except Exception as exc:
            report['error'] = repr(exc); save(report,args.report); raise
        report['phases'].append(p)
        report['container_after'] = await asyncio.to_thread(common.snapshot)
        report['container_unchanged'] = common.unchanged(before,report['container_after'])
        report['passed'] = all(q['passed'] for q in report['phases']) and report['container_unchanged'] and len(report['phases'])==len(args.batches)
        save(report,args.report)
        print(json.dumps({k:v for k,v in p.items() if k!='samples'}),flush=True)
        if not p['passed'] or not report['container_unchanged']: break
        if i+1<len(args.batches): await asyncio.sleep(3)
    print('Report:',args.report,flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batches', nargs='+', type=int, choices=BATCHES, default=list(BATCHES))
    parser.add_argument('--seconds', type=int, default=30)
    parser.add_argument('--report', type=Path, default=Path('reports/load/load_batches.json'))
    args = parser.parse_args()
    if not 1<=args.seconds<=60 or not 1<=len(args.batches)<=5: parser.error('Use 1–60 seconds and 1–5 batch stages')
    raise SystemExit(asyncio.run(run(args)))
