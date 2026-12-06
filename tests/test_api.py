"""HTTP contract tests using synthetic weights; real-model smoke is separate."""
import copy
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from fastapi.testclient import TestClient
from app.backend import create_app, MAX_BODY
from app.model import HousingModel, LAYERS

BASE = '/v2/models/california-housing'
ROW = [8.33, 41, 6.98, 1.02, 322, 2.56, 37.88, -122.23]


def synthetic():
    weights = {}
    for i, a, b in LAYERS:
        weights[f'net.{i}.weight'] = np.zeros((b,a), dtype=np.float32)
        weights[f'net.{i}.bias'] = np.zeros(b, dtype=np.float32)
    weights['net.9.bias'][0] = 2.5
    return HousingModel(weights, np.zeros(11), np.ones(11))


def payload():
    return {'id':'test', 'inputs':[{'name':'features','datatype':'FP32','shape':[1,8],'data':ROW.copy()}]}


@pytest.fixture
def client(monkeypatch):
    for key in ('MODEL_NAME','MODEL_VERSION','MODEL_PATH','MAX_INFLIGHT'):
        monkeypatch.delenv(key, raising=False)
    with TestClient(create_app(lambda _: synthetic())) as c:
        yield c


def test_metadata(client):
    assert client.get('/v2').json() == {'name':'california-housing','version':'1','extensions':[]}
    metadata = client.get(BASE).json()
    assert metadata['inputs'] == [{'name':'features','datatype':'FP32','shape':[-1,8]}]
    assert metadata['outputs'] == [{'name':'price_usd','datatype':'FP64','shape':[-1,1]}]
    assert client.get(BASE+'/versions/1').json() == metadata


@pytest.mark.parametrize('path', ['/v2/health/live','/v2/health/ready',BASE+'/ready',BASE+'/versions/1/ready'])
def test_health(client,path):
    assert client.get(path).status_code == 200


@pytest.mark.parametrize('nested', [False, True])
@pytest.mark.parametrize('batch', [1,2,256])
def test_infer(client,nested,batch):
    p=payload(); p['inputs'][0].update(shape=[batch,8], data=[ROW]*batch if nested else ROW*batch)
    p['outputs']=[{'name':'price_usd'}]
    r=client.post(BASE+'/versions/1/infer',json=p)
    assert r.status_code == 200, r.text
    assert r.json()=={'id':'test','model_name':'california-housing','model_version':'1','outputs':[{'name':'price_usd','datatype':'FP64','shape':[batch,1],'data':[250000.0]*batch}]}


@pytest.mark.parametrize('change', [
    {'shape':[0,8]}, {'shape':[257,8]}, {'shape':[1,7]}, {'shape':[True,8]}, {'shape':[1.0,8]}, {'shape':[1,8,1]}, {'shape':[-1,8]},
    {'shape':[2,8]}, {'datatype':'INT32'}, {'name':'wrong'}, {'data':[]}, {'data':ROW[:-1]}, {'data':ROW+[0]},
    {'data':[True]+ROW[1:]}, {'data':['8.33']+ROW[1:]}, {'data':[None]+ROW[1:]}, {'data':[1e100]+ROW[1:]},
    {'data':[1,2,0,4,5,6,7,8]}, {'data':[1,2,-1,4,5,6,7,8]}, {'data':[[ROW]]}, {'extra':1},
])
def test_bad_tensor(client,change):
    p=payload(); p['inputs'][0].update(change)
    r=client.post(BASE+'/infer',json=p)
    assert r.status_code==400 and set(r.json())=={'error'}


@pytest.mark.parametrize('p', [{}, [], None, {'inputs':[]}, {'inputs':[{},{}]}, {'inputs':[None]}, {'inputs':[{}]},
                               {**payload(),'id':123}, {**payload(),'outputs':[{'name':'other'}]}, {**payload(),'parameters':{'x':1}}])
def test_bad_envelope(client,p):
    r=client.post(BASE+'/infer',content=json.dumps(p),headers={'Content-Type':'application/json'})
    assert r.status_code==400 and 'error' in r.json()


@pytest.mark.parametrize('body',[b'{',b'\xff',b'{"inputs":[],"inputs":[]}',b'{"x":NaN}',b'{"x":Infinity}', b'['*2000+b']'*2000])
def test_bad_json(client,body):
    r=client.post(BASE+'/infer',content=body,headers={'content-type':'application/json'})
    assert r.status_code==400 and 'error' in r.json()


def test_body_limits(client):
    assert client.post(BASE+'/infer',content=b'x'*(MAX_BODY+1),headers={'content-type':'application/json'}).status_code==413
    assert client.post(BASE+'/infer',content=b'{}').status_code==415
    assert client.post(BASE+'/infer',content=b'{}',headers={'content-type':'application/json','content-encoding':'gzip'}).status_code==415


def test_wrong_model(client):
    for path in ['/v2/models/wrong',BASE+'/versions/2',BASE+'/versions/2/ready']:
        assert client.get(path).status_code==404
    assert client.post(BASE+'/versions/2/infer',json=payload()).status_code==404


def test_random_valid_and_recovery(client):
    rng=random.Random(42)
    for _ in range(100):
        p=payload(); p['inputs'][0]['data']=[rng.uniform(-100,100) for _ in range(8)]
        p['inputs'][0]['data'][2]=rng.uniform(.01,100)
        assert client.post(BASE+'/infer',json=p).status_code==200
        p['inputs'][0]['shape']=[rng.randint(257,10000000),8]
        assert client.post(BASE+'/infer',json=p).status_code==400
    assert client.get('/v2/health/ready').status_code==200
    assert client.post(BASE+'/infer',json=payload()).status_code==200


def test_config(monkeypatch,tmp_path):
    monkeypatch.setenv('MODEL_NAME','renamed'); monkeypatch.setenv('MODEL_VERSION','2'); monkeypatch.setenv('MODEL_PATH',str(tmp_path))
    seen=[]
    def load(p): seen.append(p); return synthetic()
    with TestClient(create_app(load)) as c:
        assert c.get('/v2/models/renamed').json()['versions']==['2']
        assert c.get(BASE).status_code==404
    assert seen==[tmp_path]


def test_startup_failure():
    def load(p): raise FileNotFoundError('missing')
    with pytest.raises(FileNotFoundError):
        with TestClient(create_app(load)): pass


def test_overload_and_recovery(monkeypatch):
    monkeypatch.setenv('MAX_INFLIGHT','1')
    entered=threading.Event(); release=threading.Event()
    m=synthetic(); predict=m.predict_usd
    def slow(rows):
        entered.set(); assert release.wait(5); return predict(rows)
    with TestClient(create_app(lambda _: m)) as c:
        m.predict_usd=slow
        with ThreadPoolExecutor(max_workers=1) as pool:
            first=pool.submit(c.post,BASE+'/infer',json=payload())
            try:
                assert entered.wait(5)
                r=c.post(BASE+'/infer',json=payload()); assert r.status_code==503
                assert c.get('/v2/health/live').status_code==200
                assert c.get('/v2/health/ready').status_code==200
            finally: release.set()
            assert first.result().status_code==200
        assert c.post(BASE+'/infer',json=payload()).status_code==200


def test_invalid_unicode_id(client):
    p=payload(); p['id']='\ud800'
    r=client.post(BASE+'/infer',content=json.dumps(p),headers={'content-type':'application/json'})
    assert r.status_code==400 and 'error' in r.json()


def test_chunked_body_limit(client):
    def chunks():
        for _ in range(3): yield b'x'*(MAX_BODY//2)
    r=client.post(BASE+'/infer',content=chunks(),headers={'content-type':'application/json'})
    assert r.status_code==413
