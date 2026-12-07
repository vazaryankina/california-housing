"""Check both inference replicas against their shared read-only PVC."""
import argparse
import json
import math
import subprocess
from pathlib import Path

REMOTE = '''
import hashlib, json, os, sys, urllib.request
from pathlib import Path
import numpy as np
from app.model import HousingModel, WEIGHTS_SHA256
path = Path(os.environ['MODEL_PATH'])
assert path == Path('/model-store/california-housing'), path
assert os.statvfs(path).f_flag & os.ST_RDONLY, 'PVC is not mounted read-only'
weights = hashlib.sha256((path / 'model.safetensors').read_bytes()).hexdigest()
assert weights == WEIGHTS_SHA256
model = HousingModel.load(path)
payload = json.load(sys.stdin)
rows = np.asarray(payload['inputs'][0]['data'], dtype=np.float32).reshape(-1, 8)
base = 'http://127.0.0.1:8000/v2/models/' + os.environ['MODEL_NAME']
with urllib.request.urlopen(base, timeout=10) as response:
    metadata = json.load(response)
assert metadata['name'] == os.environ['MODEL_NAME']
request = urllib.request.Request(base + '/infer', data=json.dumps(payload).encode(), headers={'Content-Type':'application/json'}, method='POST')
with urllib.request.urlopen(request, timeout=10) as response:
    result = json.load(response)
assert result['model_name'] == metadata['name']
assert result['id'] == payload['id']
out = result['outputs'][0]
assert out['shape'] == [len(rows), 1] and out['datatype'] == 'FP64'
np.testing.assert_allclose(out['data'], model.predict_usd(rows).ravel(), rtol=1e-5, atol=.01)
print(json.dumps({'path':str(path), 'read_only':True, 'weights_sha256':weights, 'scaler_sha256':hashlib.sha256((path / 'scaler.json').read_bytes()).hexdigest(), 'predictions':out['data']}))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--context', default='mlops')
    parser.add_argument('--namespace', default='mlops-dev')
    args = parser.parse_args()
    base = ['kubectl', '--context', args.context, '-n', args.namespace]

    def read(*cmd, stdin=None):
        return subprocess.run(base + list(cmd), input=stdin, text=True, stdout=subprocess.PIPE, check=True, timeout=60).stdout

    claim = json.loads(read('get', 'pvc', 'inference-data', '-o', 'json'))
    assert claim['status']['phase'] == 'Bound'
    job = json.loads(read('get', 'job', 'model-download', '-o', 'json'))
    assert any(c['type'] == 'Complete' and c['status'] == 'True' for c in job['status'].get('conditions', []))
    print('PVC:', claim['spec']['volumeName'], 'UID:', claim['metadata']['uid'])
    print('Job UID:', job['metadata']['uid'], 'succeeded:', job['status'].get('succeeded'), 'completion:', job['status'].get('completionTime'))
    pods = json.loads(read('get', 'pods', '-l', 'app=inference', '-o', 'json'))['items']
    pods = [p for p in pods if not p['metadata'].get('deletionTimestamp')]
    assert len(pods) == 2, f'Expected two replicas, found {len(pods)}'
    request = Path('examples/request.json').read_text()
    results = []
    for pod in sorted(pods, key=lambda p: p['metadata']['name']):
        name = pod['metadata']['name']
        assert any(c['type'] == 'Ready' and c['status'] == 'True' for c in pod['status']['conditions']), name
        result = json.loads(read('exec', '-i', name, '-c', 'inference', '--', 'python', '-c', REMOTE, stdin=request))
        print(name, json.dumps(result, ensure_ascii=False))
        results.append(result)
    for key in ('weights_sha256', 'scaler_sha256'):
        assert results[0][key] == results[1][key], key
    assert len(results[0]['predictions']) == len(results[1]['predictions'])
    assert all(math.isclose(a, b, rel_tol=1e-5, abs_tol=.01) for a,b in zip(results[0]['predictions'], results[1]['predictions']))
    print('PASS: both replicas read the same model from the read-only PVC and perform inference')


if __name__ == '__main__':
    main()
