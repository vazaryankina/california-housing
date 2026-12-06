"""Check a running local service using the prepared real model and OIP JSON."""
import argparse
import json
from pathlib import Path
import httpx
import numpy as np
from app.model import HousingModel


def main():
    p=argparse.ArgumentParser(); p.add_argument('--url',default='http://127.0.0.1:8000'); p.add_argument('--name',default='california-housing'); p.add_argument('--model-path',default='models/california-housing'); args=p.parse_args()
    model=HousingModel.load(args.model_path)
    payload=json.loads(Path('examples/request.json').read_text())
    rows=np.asarray(payload['inputs'][0]['data'],dtype=np.float32).reshape(-1,8)
    expected=model.predict_usd(rows).ravel()
    base=f'/v2/models/{args.name}'
    with httpx.Client(base_url=args.url,timeout=10,trust_env=False) as c:
        for path in ['/v2','/v2/health/live','/v2/health/ready',base,base+'/ready']:
            r=c.get(path); r.raise_for_status(); print(path,r.status_code,r.json())
        version=c.get(base).json()['versions'][0]
        for path in [base+'/infer',base+f'/versions/{version}/infer']:
            r=c.post(path,json=payload); r.raise_for_status(); out=r.json(); print(json.dumps(out,indent=2)); assert out['id']==payload['id']; assert out['model_name']==args.name; assert out['model_version']==version
            t=out['outputs'][0]; assert t['shape']==[len(rows),1] and t['datatype']=='FP64'
            np.testing.assert_allclose(t['data'],expected,rtol=1e-5,atol=.01)
        bad=json.loads(json.dumps(payload)); bad['inputs'][0]['shape']=[99,8]
        r=c.post(base+'/infer',json=bad); assert r.status_code==400 and 'error' in r.json()
        assert c.get('/v2/health/ready').status_code==200
    print('PASS: real model HTTP parity, versioned inference, validation and readiness')

if __name__=='__main__': main()
