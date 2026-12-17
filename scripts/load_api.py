"""Bounded, closed-loop benchmark for our local housing-dz1 container only."""
from __future__ import annotations
import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import csv
import json
import math
from pathlib import Path
import subprocess
import time
import httpx

BASE = 'http://127.0.0.1:8001'
CONTAINER = 'housing-dz1'
INFER = '/v2/models/california-housing/infer'
ROW = [8.33, 41, 6.98, 1.02, 322, 2.56, 37.88, -122.23]


def docker(*args):
    return subprocess.check_output(['docker', *args], text=True, timeout=10).strip()


def snapshot():
    obj = json.loads(docker('inspect', CONTAINER))[0]
    state = obj['State']
    ports = obj['NetworkSettings']['Ports'].get('8000/tcp') or []
    if not any(p['HostIp'] == '127.0.0.1' and p['HostPort'] == '8001' for p in ports):
        raise RuntimeError('Expected container binding 127.0.0.1:8001 -> 8000')
    return dict(id=obj['Id'], image=obj['Image'], running=state['Running'],
                health=state.get('Health', {}).get('Status'), oom=state['OOMKilled'],
                started_at=state['StartedAt'], restarts=obj['RestartCount'],
                nano_cpus=obj['HostConfig']['NanoCpus'], memory_limit_bytes=obj['HostConfig']['Memory'])


def unchanged(a,b):
    return (a['id'],a['image'],a['started_at'],a['restarts']) == (b['id'],b['image'],b['started_at'],b['restarts']) and b['running'] and not b['oom'] and b['health']=='healthy'


def percentile(values, p):
    if not values: return None
    a = sorted(values)
    return round(a[max(0, math.ceil(len(a)*p/100)-1)], 3)


def metrics(values):
    return dict(mean_ms=round(sum(values)/len(values),3) if values else None,
                p50_ms=percentile(values,50),p95_ms=percentile(values,95),p99_ms=percentile(values,99),
                max_ms=round(max(values),3) if values else None)


def valid(r, expected_id='load-demo'):
    obj = r.json()
    if obj['model_name'] != 'california-housing' or obj['model_version'] != '1' or obj['id'] != expected_id: return False
    if len(obj['outputs']) != 1: return False
    o = obj['outputs'][0]
    return (o['name']=='price_usd' and o['datatype']=='FP64' and o['shape']==[1,1]
            and len(o['data'])==1 and type(o['data'][0]) in (int,float) and math.isfinite(o['data'][0]))


async def probe(client):
    result = {}
    for key in ('live','ready'):
        t=time.perf_counter()
        try:
            r=await client.get('/v2/health/'+key)
            result[key] = r.status_code == 200 and r.json().get(key) is True
        except Exception:
            result[key] = False
        result[key+'_ms'] = round((time.perf_counter()-t)*1000,3)
    return result


async def phase(clients, seconds, label):
    counts=Counter(); all_ms=[]; ok_ms=[]; samples=[]; stop=asyncio.Event()
    limits=httpx.Limits(max_connections=clients,max_keepalive_connections=clients)
    payload={'id':'load-demo','inputs':[{'name':'features','datatype':'FP32','shape':[1,8],'data':ROW}]}
    async with httpx.AsyncClient(base_url=BASE,timeout=5,limits=limits,trust_env=False) as client, httpx.AsyncClient(base_url=BASE,timeout=3,trust_env=False) as monitor:
        baseline=await monitor.post(INFER,json=payload)
        baseline.raise_for_status()
        if not valid(baseline): raise RuntimeError('Invalid baseline response')
        reference=baseline.json()['outputs'][0]['data'][0]
        start=time.perf_counter(); deadline=start+seconds
        async def sample():
            while not stop.is_set():
                record={'elapsed_s':round(time.perf_counter()-start,3), **await probe(monitor)}
                try:
                    raw=await asyncio.to_thread(docker,'stats','--no-stream','--format','{{json .}}',CONTAINER)
                    obj=json.loads(raw)
                    record.update(cpu_percent=obj['CPUPerc'],memory_usage=obj['MemUsage'],memory_percent=obj['MemPerc'],pids=obj['PIDs'])
                except Exception as exc:
                    record['stats_error']=str(exc)
                samples.append(record)
                try: await asyncio.wait_for(stop.wait(),timeout=2)
                except TimeoutError: pass
        async def worker():
            while time.perf_counter()<deadline:
                t=time.perf_counter()
                try:
                    r=await client.post(INFER,json=payload)
                    ms=(time.perf_counter()-t)*1000
                    all_ms.append(ms); counts[str(r.status_code)]+=1
                    if r.status_code==200:
                        try: good=valid(r) and math.isclose(r.json()['outputs'][0]['data'][0],reference,rel_tol=1e-5,abs_tol=.01)
                        except (ValueError,TypeError,KeyError,IndexError): good=False
                        counts['valid_200' if good else 'invalid_200']+=1
                        if good: ok_ms.append(ms)
                    elif r.status_code==503:
                        try: good=r.json().get('error')=='Inference capacity exhausted'
                        except (ValueError,AttributeError): good=False
                        counts['controlled_503' if good else 'other_503']+=1
                except httpx.RequestError as exc:
                    all_ms.append((time.perf_counter()-t)*1000); counts['transport_error']+=1
        task=asyncio.create_task(sample())
        try: await asyncio.gather(*(worker() for _ in range(clients)))
        finally:
            elapsed=time.perf_counter()-start; stop.set(); await task
        post=await probe(monitor)
        try:
            r=await monitor.post(INFER,json=payload)
            recovered=r.status_code==200 and valid(r) and math.isclose(r.json()['outputs'][0]['data'][0],reference,rel_tol=1e-5,abs_tol=.01)
        except Exception: recovered=False
    total=len(all_ms); good=counts['valid_200']; controlled=counts['controlled_503']
    unexpected=total-good-controlled
    healthy=bool(samples) and all(s['live'] and s['ready'] for s in samples) and post['live'] and post['ready']
    return dict(label=label,clients=clients,planned_seconds=seconds,elapsed_seconds=round(elapsed,3),
                attempts=total,valid_predictions=good,controlled_503=controlled,unexpected=unexpected,
                success_percent=round(100*good/total,4) if total else 0,
                attempts_rps=round(total/elapsed,2),successful_rps=round(good/elapsed,2),
                statuses=dict(counts),latency_all=metrics(all_ms),latency_success=metrics(ok_ms),
                health_ok=healthy,recovery_ok=recovered,stats_complete=bool(samples) and all('stats_error' not in s for s in samples),samples=samples,
                passed=bool(total and good and unexpected==0 and healthy and recovered and samples and all('stats_error' not in s for s in samples)))


def save(report, path):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    with path.with_suffix('.csv').open('w',newline='') as f:
        fields=['label','clients','elapsed_seconds','attempts','valid_predictions','controlled_503','unexpected','success_percent','attempts_rps','successful_rps','p50_ms','p95_ms','p99_ms','health_ok','recovery_ok','stats_complete','passed']
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for p in report['phases']:
            w.writerow({k:p.get(k,p['latency_success'].get(k)) for k in fields})


async def main(args):
    before=await asyncio.to_thread(snapshot)
    if not before['running'] or before['oom'] or before['health']!='healthy': raise RuntimeError('Container must be healthy before benchmark')
    report={'started_utc':datetime.now(timezone.utc).isoformat(),'target':BASE,'mode':'closed_loop_single_row','container_before':before,'phases':[],'passed':False}
    for c in args.clients:
        p=await phase(c,args.seconds,f'clients-{c}')
        report['phases'].append(p)
        report['container_after']=await asyncio.to_thread(snapshot)
        report['container_unchanged']=unchanged(before,report['container_after'])
        report['passed']=all(q['passed'] for q in report['phases']) and report['container_unchanged'] and len(report['phases'])==len(args.clients)
        save(report,args.report)
        print(json.dumps({k:v for k,v in p.items() if k!='samples'},ensure_ascii=False),flush=True)
        if not p['passed'] or not report['container_unchanged']: break
        if c!=args.clients[-1]: await asyncio.sleep(3)
    print('Report:',args.report,flush=True)
    return 0 if report['passed'] else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clients',nargs='+',type=int,default=[1,5,10,25,50,100,200])
    parser.add_argument('--seconds',type=int,default=60)
    parser.add_argument('--report',type=Path,default=Path('reports/load/load_steps.json'))
    args=parser.parse_args()
    if not 1<=args.seconds<=60 or not 1<=len(args.clients)<=7 or any(not 1<=c<=200 for c in args.clients): parser.error('Use 1–60 seconds, 1–7 stages and 1–200 local clients')
    raise SystemExit(asyncio.run(main(args)))
