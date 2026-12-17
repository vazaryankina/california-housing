# California Housing — MLOps HW1 & HW2

Сервис прогнозирования медианной стоимости жилья на основе
предобученной MLP-модели. В рамках первого домашнего задания
реализованы inference API, контейнеризация, CI/CD и нагрузочное
тестирование. Во втором задании — развёртывание сервиса в
Kubernetes, автоматическое масштабирование и интеграция
с базой признаков.

## Модель

Используется модель [shalev396/california-housing](https://huggingface.co/shalev396/california-housing),
опубликованная на Hugging Face под лицензией MIT.

| Характеристика | Значение |
|---|---|
| Архитектура | MLP (11–256–128–64–1), ReLU |
| Количество параметров | 44 289 |
| Формат весов | Safetensors |
| Inference | NumPy |
| Revision | `3b04cdba5f8f9433bb135dfc3be2ef5c64ff5179` |

На вход модель принимает восемь признаков:

`MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`,
`Population`, `AveOccup`, `Latitude`, `Longitude`.

Перед инференсом выполняются преобразование признаков
и стандартизация в соответствии с исходной моделью.

Модель обучена на данных переписи населения Калифорнии
1990 года. Результат представляет собой оценку медианной
стоимости жилья в районе в долларах 1990 года.

## Inference API

HTTP API реализован на FastAPI в соответствии с
KServe Open Inference Protocol v2.

| Tensor | Datatype | Shape |
|---|---|---|
| `features` | FP32 | `[N, 8]` |
| `price_usd` | FP64 | `[N, 1]` |

Поддерживается batch inference (от 1 до 256 объектов).
Входные значения должны быть конечными и представимыми
в FP32, `AveRooms` — строго положительным.

Доступные endpoints:

| Method | Endpoint |
|---|---|
| GET | `/v2` |
| GET | `/v2/health/live` |
| GET | `/v2/health/ready` |
| GET | `/v2/models/california-housing` |
| GET | `/v2/models/california-housing/ready` |
| POST | `/v2/models/california-housing/infer` |

Примеры запросов находятся в каталоге [`examples/`](examples/).

## Запуск в Docker

Образы опубликованы в публичном
[GitHub Container Registry](https://github.com/vazaryankina/california-housing/pkgs/container/california-housing)
для архитектур `linux/amd64` и `linux/arm64`.

| Tag | Назначение |
|---|---|
| `1.1.0` | Загрузка модели на PVC |
| `1.3.0` | Основная версия сервиса |
| `1.4.0` | Версия для проверки rollout и rollback |

Запуск основной версии:

```bash
docker run --rm \
  --name california-housing \
  --cpus=4 \
  --memory=16g \
  -p 8000:8000 \
  ghcr.io/vazaryankina/california-housing:1.3.0
```

Проверка готовности сервиса и получение метаданных:

```bash
curl -fsS http://localhost:8000/v2/health/ready
curl -fsS http://localhost:8000/v2/models/california-housing
```

Пример inference-запроса:

```bash
curl -fsS \
  -H 'Content-Type: application/json' \
  --data-binary @examples/request.json \
  http://localhost:8000/v2/models/california-housing/infer
```

Прогноз для двух объектов из примера:

```json
[420683.19, 331777.33]
```

Размер сжатых слоёв образа `1.3.0` в registry составляет
около 77 MB для amd64 и 76 MB для arm64.
PyTorch в runtime-образ не включён.

## Kubernetes

Манифесты находятся в каталоге [`k8s/`](k8s/).
Развёртывание проверено на Minikube с Kubernetes v1.34.1.

### Компоненты

| Ресурс | Назначение |
|---|---|
| Deployment `inference` | Две реплики inference-сервиса |
| Service `inference` | ClusterIP, порт 8000 |
| ConfigMap `inference-config` | MODEL_NAME и MODEL_PATH |
| PVC `inference-data` | Хранение файлов модели, 100 MiB |
| Job `model-download` | Загрузка и проверка модели |
| HPA `inference` | Масштабирование от 2 до 3 реплик |
| Deployment `feature-db` | PostgreSQL |
| Secret `inference-db` | Учётные данные PostgreSQL |

Образы inference и model-download зафиксированы по digest.
Модель загружается на PVC один раз и монтируется
в inference-контейнеры в режиме readOnly.

Ресурсы одной реплики inference:

| | Requests | Limits |
|---|---:|---:|
| CPU | 250m | 1 |
| Memory | 128Mi | 512Mi |

Для проверки состояния контейнеров настроены readiness
и liveness probes. Целевая утилизация CPU для HPA — 60%
от requests.

### Развёртывание

Для запуска необходим Kubernetes-кластер с доступным
StorageClass, Metrics Server и доступом к Hugging Face и GHCR.

Создание namespace и загрузка модели:

```bash
kubectl create namespace mlops-dev

kubectl -n mlops-dev apply -f k8s/pvc.yaml
kubectl -n mlops-dev apply -f k8s/configmap.yaml
kubectl -n mlops-dev apply -f k8s/model-download.yaml

kubectl -n mlops-dev wait \
  --for=condition=complete job/model-download \
  --timeout=360s
```

Создание Secret со случайными учётными данными:

```bash
kubectl -n mlops-dev create secret generic inference-db \
  --from-literal=username="user_$(openssl rand -hex 6)" \
  --from-literal=password="$(openssl rand -hex 24)" \
  --from-literal=database="features"
```

Развёртывание PostgreSQL:

```bash
kubectl -n mlops-dev apply -f k8s/db-init.yaml
kubectl -n mlops-dev apply -f k8s/db.yaml

kubectl -n mlops-dev rollout status \
  deployment/feature-db --timeout=180s
```

Развёртывание inference-сервиса:

```bash
kubectl -n mlops-dev apply -f k8s/deployment.yaml
kubectl -n mlops-dev apply -f k8s/service.yaml
kubectl -n mlops-dev apply -f k8s/hpa.yaml

kubectl -n mlops-dev rollout status \
  deployment/inference --timeout=300s

kubectl -n mlops-dev get deployment,pods,svc,pvc,job,hpa
```

Команды рассчитаны на чистое окружение. При наличии
Secret `inference-db` повторно создавать его не требуется.
Манифест `db-secret.yaml` не следует применять поверх
Secret со случайно сгенерированными credentials.

### Проверка сервиса

```bash
kubectl -n mlops-dev port-forward svc/inference 8000:8000
```

После этого API доступен по адресу `http://localhost:8000`.
Для проверки можно использовать те же запросы, что и при
запуске в Docker.

Внутри кластера сервис доступен по DNS-имени
`inference.mlops-dev.svc.cluster.local`.

### Feature DB

PostgreSQL используется для получения актуального значения
признака `MedInc` по идентификатору `feature_id`.

```bash
curl -fsS \
  -H 'Content-Type: application/json' \
  --data-binary @examples/request_db.json \
  http://localhost:8000/v2/models/california-housing/infer
```

При изменении значения признака в базе прогноз меняется
без перезапуска inference-сервиса.

| MedInc | Прогноз, USD |
|---:|---:|
| 3.0 | 242 808.10 |
| 8.0 | 411 757.61 |

PostgreSQL развёрнут как тестовая база с хранилищем
emptyDir. Постоянное хранение данных в рамках задания
не предусмотрено.

## CI/CD

Сборка и публикация образов автоматизированы с помощью
[GitHub Actions](https://github.com/vazaryankina/california-housing/actions).

Pipeline выполняет unit-тесты, сборку образов для amd64
и arm64, проверку размера образов, HTTP API и fuzzing.
При создании release-тега протестированные образы
публикуются в GHCR с multi-architecture manifest.

Конфигурация: [ci-cd.yml](.github/workflows/ci-cd.yml).

## Тестирование

Для локального запуска тестов используется Python 3.11
или 3.12:

```bash
python -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements-dev.txt
python -m pip install torch==2.10.0

python -m pytest -q
python -m scripts.smoke
```

PyTorch используется только в среде разработки для
сравнения результатов с исходной моделью.

### Результаты

Финальная серия локальных проверок проведена 17.12.2026.

| Проверка | Результат |
|---|---|
| Unit-тесты | 86 из 86 |
| Fuzzing (два seed) | 4 158 из 4 158 |
| Batch inference | Батчи 1–256 |
| Deployment | 2 готовые реплики |
| Rollout / rollback | Версии модели 1 → 2 → 1 |
| HPA | Масштабирование 2 → 3 → 2 |
| Feature DB | Проверена с временными credentials |
| Чистое развёртывание | Отдельный namespace и новый PVC |

В ходе нагрузочного тестирования дополнительно измерялись
пропускная способность, задержки, потребление CPU и RAM.
Историческая серия экспериментов включает 30-минутный
soak test.

Подробные результаты:

- [Нагрузочное тестирование](reports/LOAD_RESULTS.md)
- [Тестирование Kubernetes](reports/K8S_RESULTS.md)
- [Unit-тесты](reports/tests/pytest_final.txt)
- [Fuzzing: seed 42](reports/fuzz/fuzz_final_v1.3.0_seed42.json)
- [Fuzzing: seed 1024](reports/fuzz/fuzz_final_v1.3.0_seed1024.json)
- [SBOM: amd64](reports/sbom/sbom_v1.3.0_amd64.spdx.json)
- [SBOM: arm64](reports/sbom/sbom_v1.3.0_arm64.spdx.json)

Конфигурация для проверочного скрипта курса:
[`check.yaml`](check.yaml).

## Структура проекта

```text
.
├── app/                 # API и вычислительное ядро
├── docs/                # История разработки
├── examples/            # Примеры inference-запросов
├── k8s/                 # Kubernetes-манифесты
├── models/              # Артефакты модели
├── reports/             # Результаты тестирования и SBOM
├── scripts/             # Вспомогательные скрипты
├── tests/               # Автоматические тесты
├── .github/workflows/   # CI/CD
├── Dockerfile
└── check.yaml
```

История разработки сохранена в [`docs/development/`](docs/development/).

## Примечания

Подготовленная модель хранится в `models/california-housing/`.
Исходные веса сохранены без изменений, scaler преобразован
из joblib в JSON. При подготовке модели проверяются SHA-256
и соответствие результатов NumPy исходной модели.

Повторная подготовка выполняется скриптом
`scripts/prepare_model.py`. Поскольку исходный joblib-файл
может содержать исполняемый код, его десериализация
допустима только после проверки источника и в изолированной
среде.

Kubernetes-тесты проводились в одноузловом Minikube.
Для размещения реплик на разных узлах может потребоваться
другое решение для общего хранилища модели.

Результаты тестирования получены локально. Официальный
чекер курса не запускался. Допустимость runtime-зависимостей
numpy и psycopg2-binary и окончательная схема check.yaml
требуют подтверждения.
