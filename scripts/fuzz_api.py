"""Bounded, deterministic HTTP correctness tests for the project's own loopback service."""
from __future__ import annotations
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import random
import time
import math
import httpx
import numpy as np
from app.model import HousingModel, MAX_BATCH

ROW = [8.33, 41, 6.98, 1.02, 322, 2.56, 37.88, -122.23]


def payload(rows, ident, nested=False):
    return {'id': ident, 'inputs': [{'name': 'features', 'datatype': 'FP32',
        'shape': [len(rows), 8], 'data': rows if nested else [v for row in rows for v in row]}]}


def run(model, port=8000, seed=42, rounds=500):
    rng = random.Random(seed)
    totals, statuses, categories = Counter(), Counter(), Counter()
    failures = []
    start = time.monotonic()
    with httpx.Client(base_url=f'http://127.0.0.1:{port}', timeout=10, trust_env=False) as client:
        server = client.get('/v2'); server.raise_for_status()
        name = server.json()['name']
        base = f'/v2/models/{name}'
        meta = client.get(base); meta.raise_for_status(); metadata = meta.json()
        if metadata['inputs'] != [{'name':'features','datatype':'FP32','shape':[-1,8]}] or metadata['outputs'] != [{'name':'price_usd','datatype':'FP64','shape':[-1,1]}]:
            raise RuntimeError(f'Unexpected metadata: {metadata}')
        version = metadata['versions'][0]

        def case(label, category, method, path, expected, p=None, raw=None, headers=None, rows=None):
            totals['total'] += 1
            categories[category] += 1
            try:
                kwargs = {'headers': headers or {}}
                if raw is not None: kwargs['content'] = raw
                elif p is not None: kwargs['json'] = p
                r = client.request(method, path, **kwargs)
                statuses[str(r.status_code)] += 1
                if r.status_code != expected:
                    raise AssertionError(f'expected HTTP {expected}, received {r.status_code}: {r.text[:160]}')
                result = r.json()
                if expected >= 400:
                    assert set(result) == {'error'} and isinstance(result['error'], str), 'invalid error schema'
                elif rows is not None:
                    assert result['id'] == p['id'] and result['model_name'] == name and result['model_version'] == version
                    assert len(result['outputs']) == 1
                    t = result['outputs'][0]
                    assert t['name'] == 'price_usd' and t['datatype'] == 'FP64' and t['shape'] == [len(rows), 1]
                    assert len(t['data']) == len(rows) and all(type(v) in (int,float) and math.isfinite(v) and v >= 0 for v in t['data'])
                    predicted = model.predict_usd(np.asarray(rows, dtype=np.float32)).ravel()
                    np.testing.assert_allclose(t['data'], predicted, rtol=1e-5, atol=.01)
                elif path.endswith('/ready'):
                    assert result.get('ready', result.get('live')) is True
                elif path.endswith('/live'):
                    assert result.get('live') is True
                totals['passed'] += 1
            except (AssertionError, KeyError, ValueError, TypeError, httpx.HTTPError, IndexError) as exc:
                totals['failed'] += 1
                failures.append({'case':label,'detail':str(exc)[:500]})

        def good(label, rows, nested=False, versioned=False, category='valid'):
            p = payload(rows,label,nested)
            if versioned: p['outputs'] = [{'name':'price_usd'}]
            case(label,category,'POST',base+(f'/versions/{version}' if versioned else '')+'/infer',200,p=p,rows=rows)

        def recovery(label):
            for path in ['/v2/health/live','/v2/health/ready',base+'/ready']:
                case(label+path,'recovery','GET',path,200)
            good(label,[ROW],category='recovery')

        recovery('initial')
        for n in (1,2,16,128,MAX_BATCH):
            for nested in (False,True):
                good(f'batch-{n}-{nested}',[ROW]*n,nested,True,'boundary')
        for i in range(rounds):
            n = rng.choice([1,1,2,4,8,16])
            rows = [[rng.uniform(.5,15),rng.uniform(1,52),rng.uniform(.1,50),rng.uniform(.1,8),rng.uniform(1,10000),rng.uniform(.1,30),rng.uniform(32,42),rng.uniform(-125,-114)] for _ in range(n)]
            good(f'random-{i}',rows,bool(i%2),bool(i%3==0))
            p = payload(rows,f'invalid-{i}')
            t = p['inputs'][0]
            mutation = i%10
            if mutation == 0: t['shape']=[n,7]
            elif mutation == 1: t['data'].pop()
            elif mutation == 2: t['data'][0]='bad'
            elif mutation == 3: t['data'][0]=True
            elif mutation == 4: t['data'][0]=None
            elif mutation == 5: t['data'][2]=0
            elif mutation == 6: t['datatype']='INT32'
            elif mutation == 7: t['name']='unknown'
            elif mutation == 8: p['outputs']=[{'name':'unknown'}]
            else: t['shape']=[MAX_BATCH+1,8]
            case(f'invalid-{i}','invalid','POST',base+'/infer',400,p=p)
            if (i+1)%100==0: recovery(f'checkpoint-{i+1}')
        for i,value in enumerate([-100.0,0.0,1e-30,1e30, float(np.finfo(np.float32).max)]):
            for feature in (0,2):
                row=ROW.copy(); row[feature]=value
                try: model.predict_usd(np.asarray([row],dtype=np.float32)); valid=True
                except ValueError: valid=False
                ident=f'numeric-{i}-{feature}'
                if valid: good(ident,[row],category='boundary')
                else: case(ident,'boundary','POST',base+'/infer',400,p=payload([row],ident))
        for i,raw in enumerate([b'{',b'null',b'[]',b'\xff',b'{"inputs":[],"inputs":[]}',b'{"x":NaN}',b'{"x":Infinity}']):
            case(f'json-{i}','invalid','POST',base+'/infer',400,raw=raw,headers={'content-type':'application/json'})
        case('body-limit','boundary','POST',base+'/infer',413,raw=b' '* (128*1024+1),headers={'content-type':'application/json'})
        case('content-type','invalid','POST',base+'/infer',415,raw=b'{}',headers={'content-type':'text/plain'})
        case('unknown-model','invalid','POST','/v2/models/unknown/infer',404,p=payload([ROW],'unknown'))
        case('unknown-version','invalid','GET',base+'/versions/unknown',404)
        recovery('final')
    return {'passed':totals['failed']==0,'seed':seed,'rounds':rounds,'model_name':name,'model_version':version,'metadata':metadata,'counts':dict(totals),'http_statuses':dict(statuses),'categories':dict(categories),'duration_seconds':round(time.monotonic()-start,3),'failures':failures}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8000)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--rounds',type=int,choices=range(1,1001),default=500,metavar='1..1000')
    parser.add_argument('--model-path',default='models/california-housing')
    parser.add_argument('--report',default='reports/fuzz/fuzz_report.json')
    args=parser.parse_args()
    result=run(HousingModel.load(args.model_path),args.port,args.seed,args.rounds)
    result['counts'].setdefault('failed',0)
    path=Path(args.report); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(result,indent=2,ensure_ascii=False)); print(f'Report: {path}')
    raise SystemExit(0 if result['passed'] else 1)

if __name__=='__main__': main()
