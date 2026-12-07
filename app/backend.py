"""Open Inference Protocol V2 JSON/HTTP service."""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Callable

# Set before importing numpy; override explicitly via configuration if needed.
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(key, '1')

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect
from app.model import HousingModel, MAX_BATCH
from app.feature_store import FeatureStore, UnknownFeature, FeatureStoreUnavailable

LOG = logging.getLogger('uvicorn.error')
INPUT, OUTPUT = 'features', 'price_usd'
MAX_BODY = 128 * 1024
BODY_TIMEOUT = 5.0
FP32_MAX = float(np.finfo(np.float32).max)
WARMUP = [[8.33, 41, 6.98, 1.02, 322, 2.56, 37.88, -122.23]]


def error(status: int, message: str, headers=None):
    return JSONResponse({'error': message}, status_code=status, headers=headers)


def bad(message):
    raise HTTPException(400, message)


def fields(value, required, optional=()):
    if not isinstance(value, dict) or not set(required) <= value.keys() or value.keys() - set(required) - set(optional):
        bad('Invalid object fields')


def parameters(obj, allow_feature_id=False):
    if 'parameters' in obj:
        p = obj['parameters']
        if not isinstance(p, dict) or any(type(v) not in (str, int, float, bool) or (type(v) is float and not math.isfinite(v)) for v in p.values()):
            bad('Invalid parameters')
        if p:
            if not allow_feature_id or set(p) != {'feature_id'}:
                bad('Unsupported parameters')
            if type(p['feature_id']) is not str or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', p['feature_id']):
                bad('Invalid feature_id')


def validate(payload, allow_feature_id=False):
    fields(payload, ('inputs',), ('id', 'outputs', 'parameters'))
    parameters(payload, allow_feature_id)
    if 'id' in payload and (type(payload['id']) is not str or len(payload['id']) > 256):
        bad('id must be a string of at most 256 characters')
    if 'id' in payload:
        try:
            payload['id'].encode('utf-8')
        except UnicodeEncodeError:
            bad('id must be valid Unicode')
    inputs = payload['inputs']
    if not isinstance(inputs, list) or len(inputs) != 1:
        bad('Exactly one input tensor is required')
    tensor = inputs[0]
    fields(tensor, ('name', 'shape', 'datatype', 'data'), ('parameters',))
    parameters(tensor)
    if tensor['name'] != INPUT or tensor['datatype'] != 'FP32':
        bad('Expected features tensor with datatype FP32')
    shape = tensor['shape']
    if not isinstance(shape, list) or len(shape) != 2 or any(type(d) is not int for d in shape) or not 1 <= shape[0] <= MAX_BATCH or shape[1] != 8:
        bad(f'Expected shape [N, 8], 1 <= N <= {MAX_BATCH}')
    n = shape[0]
    if payload.get('parameters', {}).get('feature_id') is not None and n != 1:
        bad('feature_id requires a single input row')
    data = tensor['data']
    if not isinstance(data, list):
        bad('data must be an array')
    if len(data) == n and all(isinstance(row, list) and len(row) == 8 for row in data):
        data = [v for row in data for v in row]
    if len(data) != n * 8:
        bad('data length does not match shape')
    for value in data:
        if type(value) not in (float, int) or not -FP32_MAX <= value <= FP32_MAX:
            bad('data must contain finite FP32 numbers')
    if 'outputs' in payload:
        outputs = payload['outputs']
        if not isinstance(outputs, list) or len(outputs) != 1:
            bad('Expected exactly one requested output')
        fields(outputs[0], ('name',), ('parameters',))
        parameters(outputs[0])
        if outputs[0]['name'] != OUTPUT:
            bad('Unknown output tensor')
    return np.asarray(data, dtype=np.float32).reshape(n, 8)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key')
        result[key] = value
    return result


def invalid_constant(value):
    raise ValueError('Non-finite JSON constant')


async def read_json(request):
    if request.headers.get('content-type', '').split(';')[0].strip().lower() != 'application/json':
        raise HTTPException(415, 'Expected application/json')
    if request.headers.get('content-encoding', 'identity').lower() != 'identity':
        raise HTTPException(415, 'Compressed request bodies are not supported')
    length = request.headers.get('content-length')
    if length is not None:
        if not length.isascii() or not length.isdecimal() or len(length) > 10:
            bad('Invalid Content-Length')
        if int(length) > MAX_BODY:
            raise HTTPException(413, 'Request body too large')
    body = bytearray()
    try:
        async with asyncio.timeout(BODY_TIMEOUT):
            async for chunk in request.stream():
                if len(body) + len(chunk) > MAX_BODY:
                    raise HTTPException(413, 'Request body too large')
                body.extend(chunk)
    except TimeoutError:
        raise HTTPException(408, 'Request body timeout') from None
    except ClientDisconnect:
        raise HTTPException(400, 'Client disconnected') from None
    try:
        return json.loads(body.decode('utf-8'), parse_constant=invalid_constant, object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        bad('Invalid JSON')


def create_app(loader: Callable = HousingModel.load) -> FastAPI:
    name = os.getenv('MODEL_NAME', 'california-housing')
    version = os.getenv('MODEL_VERSION', '1')
    model_path = Path(os.getenv('MODEL_PATH', 'models/california-housing'))
    capacity = int(os.getenv('MAX_INFLIGHT', '16'))
    feature_store = FeatureStore.from_env()
    if not name or '/' in name or not version or '/' in version or not 1 <= capacity <= 128:
        raise ValueError('Invalid service configuration')

    @asynccontextmanager
    async def lifespan(app):
        app.state.model = None
        app.state.inflight = 0
        model = loader(model_path)
        model.predict_usd(WARMUP)
        app.state.model = model
        LOG.info('model_ready name=%s version=%s', name, version)
        try:
            yield
        finally:
            app.state.model = None

    app = FastAPI(title='California Housing OIP V2', lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        return error(exc.status_code, str(exc.detail), exc.headers)

    @app.get('/v2')
    async def server_metadata():
        return {'name': name, 'version': version, 'extensions': ['feature_store'] if feature_store else []}

    @app.get('/v2/health/live')
    async def live():
        return {'live': True}

    @app.get('/v2/health/ready')
    async def ready():
        ok = getattr(app.state, 'model', None) is not None
        return JSONResponse({'live': ok, 'ready': ok}, status_code=200 if ok else 503)

    def check(model_name, model_version):
        if model_name != name or (model_version is not None and model_version != version):
            raise HTTPException(404, 'Unknown model or version')

    @app.get('/v2/models/{model_name}')
    @app.get('/v2/models/{model_name}/versions/{model_version}')
    async def metadata(model_name: str, model_version: str | None = None):
        check(model_name, model_version)
        return {'name': name, 'versions': [version], 'platform': 'numpy_safetensors',
                'inputs': [{'name': INPUT, 'datatype': 'FP32', 'shape': [-1, 8]}],
                'outputs': [{'name': OUTPUT, 'datatype': 'FP64', 'shape': [-1, 1]}]}

    @app.get('/v2/models/{model_name}/ready')
    @app.get('/v2/models/{model_name}/versions/{model_version}/ready')
    async def model_ready(model_name: str, model_version: str | None = None):
        check(model_name, model_version)
        ok = getattr(app.state, 'model', None) is not None
        return JSONResponse({'name': name, 'ready': ok}, status_code=200 if ok else 503)

    @app.post('/v2/models/{model_name}/infer')
    @app.post('/v2/models/{model_name}/versions/{model_version}/infer')
    async def infer(request: Request, model_name: str, model_version: str | None = None):
        check(model_name, model_version)
        model = getattr(app.state, 'model', None)
        if model is None:
            return error(503, 'Model not ready')
        # Atomic within one event loop: no await between check and increment.
        if app.state.inflight >= capacity:
            return error(503, 'Inference capacity exhausted', {'Retry-After': '1'})
        app.state.inflight += 1
        start = time.perf_counter()
        status = 200
        try:
            payload = await read_json(request)
            rows = validate(payload, allow_feature_id=feature_store is not None)
            feature_id = payload.get('parameters', {}).get('feature_id')
            if feature_id is not None:
                try:
                    medinc = await run_in_threadpool(feature_store.lookup_medinc, feature_id)
                except UnknownFeature:
                    raise HTTPException(404, 'Unknown feature_id') from None
                except FeatureStoreUnavailable:
                    raise HTTPException(503, 'Feature store unavailable') from None
                if not math.isfinite(medinc) or not -FP32_MAX <= medinc <= FP32_MAX:
                    raise HTTPException(503, 'Invalid stored feature')
                rows[0, 0] = medinc
            try:
                prediction = await run_in_threadpool(model.predict_usd, rows)
            except ValueError:
                raise HTTPException(400, 'Input outside supported numerical domain') from None
            if prediction.shape != (len(rows), 1) or not np.isfinite(prediction).all():
                raise RuntimeError('Invalid model output')
            result = {'model_name': name, 'model_version': version,
                      'outputs': [{'name': OUTPUT, 'datatype': 'FP64', 'shape': [len(rows), 1], 'data': prediction.ravel().tolist()}]}
            if 'id' in payload:
                result['id'] = payload['id']
            return result
        except HTTPException as exc:
            status = exc.status_code
            raise
        except Exception:
            status = 500
            LOG.exception('inference_failure')
            return error(500, 'Internal inference error')
        finally:
            app.state.inflight -= 1
            LOG.debug('inference version=%s status=%s duration_ms=%.3f', version, status, (time.perf_counter()-start)*1000)

    return app


app = create_app()
