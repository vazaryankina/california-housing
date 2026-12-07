"""Verify DB-backed predictions on every inference replica, restoring the test row."""
import argparse
import json
import math
import subprocess
from pathlib import Path

REMOTE = '''
import copy, json, math, sys, urllib.request
p = json.load(sys.stdin)
url = 'http://127.0.0.1:8000/v2/models/california-housing/infer'
def predict(payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req, timeout=15) as response:
        result = json.load(response)
    assert result['outputs'][0]['shape'] == [1,1]
    return result['outputs'][0]['data'][0]
expected = copy.deepcopy(p['payload'])
expected.pop('parameters')
expected['inputs'][0]['data'][0] = p['medinc']
actual = predict(p['payload'])
reference = predict(expected)
assert math.isclose(actual, reference, rel_tol=1e-5, abs_tol=.01), (actual,reference)
print(json.dumps({'actual':actual,'expected':reference}))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--context',default='mlops')
    parser.add_argument('--namespace',default='mlops-dev')
    args = parser.parse_args()
    base = ['kubectl','--context',args.context,'-n',args.namespace]
    def run(*cmd, stdin=None):
        return subprocess.run(base+list(cmd),input=stdin,text=True,stdout=subprocess.PIPE,check=True,timeout=60).stdout
    def sql(statement):
        return run('exec','deployment/feature-db','--','sh','-ec',
                   'PGPASSWORD="$POSTGRES_PASSWORD" psql -h feature-db -U "$POSTGRES_USER" -d "$POSTGRES_DB" -X -qAt -v ON_ERROR_STOP=1 -c "$1"',
                   'sh',statement).strip()
    payload = json.loads(Path('examples/request_db.json').read_text())
    assert payload['parameters']['feature_id'] == 'housing-001'
    original = float(sql("SELECT medinc FROM housing_features WHERE feature_id='housing-001';"))
    assert math.isfinite(original)
    def update(value):
        # Only local finite numeric values, no user-provided SQL fragments.
        assert math.isfinite(value)
        sql(f"UPDATE housing_features SET medinc={value!r} WHERE feature_id='housing-001';")
    def pods():
        items = json.loads(run('get','pods','-l','app=inference','-o','json'))['items']
        return {p['metadata']['name']: p['metadata']['uid'] for p in items if not p['metadata'].get('deletionTimestamp') and any(c['type']=='Ready' and c['status']=='True' for c in p['status'].get('conditions',[]))}
    baseline = pods()
    assert len(baseline)==2, baseline
    results = {}
    try:
        for medinc in (3.0,8.0):
            update(medinc)
            assert float(sql("SELECT medinc FROM housing_features WHERE feature_id='housing-001';")) == medinc
            assert pods() == baseline, 'Inference Pods changed during test'
            results[medinc] = {}
            for name in sorted(baseline):
                result = json.loads(run('exec','-i',name,'-c','inference','--','python','-c',REMOTE,stdin=json.dumps({'payload':payload,'medinc':medinc})))
                results[medinc][name] = result['actual']
                print(name,'MedInc:',medinc,'prediction:',result['actual'], 'reference:',result['expected'],flush=True)
        for name in baseline:
            assert not math.isclose(results[3.0][name],results[8.0][name],rel_tol=1e-5,abs_tol=.01), name
        assert pods() == baseline
        print('PASS: same request, updated DB feature, changed prediction on both replicas')
    finally:
        update(original)
        print('Restored original MedInc:',original)

if __name__=='__main__':
    main()
