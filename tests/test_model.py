"""Synthetic unit tests only; real weights are checked by prepare_model."""
import numpy as np
import pytest
from app.model import HousingModel, feature_matrix, LAYERS

ROW = [8.33, 41, 6.98, 1.02, 322, 2.56, 37.88, -122.23]


def tensors():
    rng = np.random.default_rng(42)
    result = {}
    for i, n_in, n_out in LAYERS:
        result[f"net.{i}.weight"] = rng.normal(0, .03, (n_out, n_in)).astype(np.float32)
        result[f"net.{i}.bias"] = rng.normal(0, .03, n_out).astype(np.float32)
    return result


def test_feature_order():
    got = feature_matrix([ROW])
    np.testing.assert_allclose(got[0], ROW + [ROW[2], ROW[3]/ROW[2], ROW[5]])


@pytest.mark.parametrize("rows", [[], [ROW[:7]], [ROW + [0]], [[0]*8], [[1,2,-1,4,5,6,7,8]], [[1,2,1,4,5,6,7,float('nan')]], [[1,2,1,4,5,6,7,float('inf')]], [[1,2,1,4,5,6,7,1e100]], [ROW]*257])
def test_invalid(rows):
    with pytest.raises(ValueError):
        feature_matrix(rows)


def test_batch_and_reference():
    import torch
    from torch import nn
    torch.set_num_threads(1)
    weights = tensors()
    m = HousingModel(weights, np.arange(11), np.arange(1,12))
    modules = []
    for i, a, b in LAYERS:
        modules.append(nn.Linear(a,b))
        if i != 9:
            modules.extend((nn.ReLU(), nn.Dropout(.15)))
    net = nn.Sequential(*modules)
    net.load_state_dict({k[4:]: torch.from_numpy(v) for k,v in weights.items()})
    net.eval()
    rows = np.array([ROW, [4.445,52,5.5346,1.1509,742,2.3333,37.77,-122.43]])
    x = (feature_matrix(rows)-np.arange(11))/np.arange(1,12)
    with torch.inference_mode():
        expected = net(torch.tensor(x, dtype=torch.float32)).numpy().clip(min=0)
    np.testing.assert_allclose(m.predict_value(rows), expected, atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(m.predict_value(rows[:1]), m.predict_value(rows)[:1], atol=1e-6, rtol=1e-5)
    assert m.predict_usd(rows).shape == (2,1)


def test_known_output_and_clipping():
    w = {k: np.zeros_like(v) for k,v in tensors().items()}
    w['net.9.bias'][0] = 2.5
    assert HousingModel(w, np.zeros(11), np.ones(11)).predict_usd([ROW])[0,0] == 250000
    w['net.9.bias'][0] = -1
    assert HousingModel(w, np.zeros(11), np.ones(11)).predict_usd([ROW])[0,0] == 0


@pytest.mark.parametrize('defect', ['missing','shape','nan','dtype','scale'])
def test_invalid_artifact(defect):
    w = tensors(); scale = np.ones(11)
    if defect == 'missing': del w['net.0.bias']
    if defect == 'shape': w['net.0.bias'] = np.zeros(1, dtype=np.float32)
    if defect == 'nan': w['net.0.bias'][0] = np.nan
    if defect == 'dtype': w['net.0.bias'] = w['net.0.bias'].astype(np.float64)
    if defect == 'scale': scale[0] = 0
    with pytest.raises(ValueError): HousingModel(w,np.zeros(11),scale)


def test_missing_bundle(tmp_path):
    with pytest.raises(FileNotFoundError): HousingModel.load(tmp_path)
