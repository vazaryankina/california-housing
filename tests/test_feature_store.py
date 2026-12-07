import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from app.backend import create_app
from app.feature_store import FeatureStore, UnknownFeature, FeatureStoreUnavailable

URL = '/v2/models/california-housing/infer'
ROW = [8.33, 41, 6.98, 1.02, 322, 2.56, 37.88, -122.23]

class Model:
    def predict_usd(self, rows):
        return np.asarray(rows, dtype=np.float64)[:, :1] * 100000


def payload(parameters=None, n=1):
    result = {'inputs': [{'name':'features','datatype':'FP32','shape':[n,8],'data':ROW*n}]}
    if parameters is not None:
        result['parameters'] = parameters
    return result


@pytest.fixture
def enabled(monkeypatch):
    for key, value in {'DB_HOST':'feature-db','DB_NAME':'features','DB_USER':'test-user','DB_PASSWORD':'test-password','MODEL_NAME':'california-housing','MODEL_VERSION':'1'}.items():
        monkeypatch.setenv(key, value)
    state = {'value':3.0, 'calls':[]}
    def lookup(self, feature_id):
        state['calls'].append(feature_id)
        if feature_id == 'missing':
            raise UnknownFeature()
        if feature_id == 'unavailable':
            raise FeatureStoreUnavailable()
        return state['value']
    monkeypatch.setattr(FeatureStore, 'lookup_medinc', lookup)
    with TestClient(create_app(lambda _: Model())) as c:
        yield c, state


def test_dynamic_lookup(enabled):
    c, state = enabled
    assert c.get('/v2').json()['extensions'] == ['feature_store']
    p = payload({'feature_id':'housing-001'})
    assert c.post(URL,json=p).json()['outputs'][0]['data'] == [300000.0]
    state['value'] = 8.0
    assert c.post(URL,json=p).json()['outputs'][0]['data'] == [800000.0]
    assert state['calls'] == ['housing-001'] * 2
    assert c.post(URL,json=payload()).status_code == 200
    assert len(state['calls']) == 2


@pytest.mark.parametrize('parameters', [{'feature_id':None},{'feature_id':True},{'feature_id':1},{'feature_id':''},{'feature_id':'a'*129},{'feature_id':"x' OR 1=1"},{'feature_id':'x','extra':1}])
def test_invalid_id(enabled, parameters):
    c, state = enabled
    assert c.post(URL,json=payload(parameters)).status_code == 400
    assert not state['calls']


def test_single_row_only(enabled):
    c, state = enabled
    assert c.post(URL,json=payload({'feature_id':'housing-001'},2)).status_code == 400
    assert not state['calls']


def test_lookup_errors_and_health(enabled):
    c, state = enabled
    for feature_id, status in [('missing',404),('unavailable',503)]:
        r=c.post(URL,json=payload({'feature_id':feature_id}))
        assert r.status_code == status and set(r.json()) == {'error'}
    state['value'] = float('inf')
    assert c.post(URL,json=payload({'feature_id':'housing-001'})).status_code == 503
    assert c.get('/v2/health/ready').status_code == 200
    assert c.post(URL,json=payload()).status_code == 200


def test_disabled(monkeypatch):
    monkeypatch.delenv('DB_HOST',raising=False)
    with TestClient(create_app(lambda _: Model())) as c:
        assert c.get('/v2').json()['extensions'] == []
        assert c.post(URL,json=payload({'feature_id':'housing-001'})).status_code == 400
        assert c.post(URL,json=payload()).status_code == 200


def test_sql_parameter_binding_and_connection_close(monkeypatch):
    connect = MagicMock()
    conn = connect.return_value
    cursor = conn.cursor.return_value.__enter__.return_value
    cursor.fetchone.return_value = (3.0,)
    monkeypatch.setitem(sys.modules,'psycopg2',SimpleNamespace(connect=connect,Error=RuntimeError))
    store = FeatureStore('feature-db','features','user','password')
    assert store.lookup_medinc('housing-001') == 3.0
    cursor.execute.assert_called_once_with('SELECT medinc FROM housing_features WHERE feature_id = %s', ('housing-001',))
    conn.close.assert_called_once()
    assert connect.call_args.kwargs['password'] == 'password'
    assert 'password' not in repr(store)
