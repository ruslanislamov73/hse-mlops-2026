# Сколько стоит ночь в Лондоне?

Учебный проект по MLOps на объявлениях Inside Airbnb. Оцениваем цену за ночь по характеристикам жилья. Основная метрика — MAE. Она показывает, на сколько денежных единиц в среднем ошибается прогноз.

## Данные и доступ

Нужен Python 3.12. Все команды выполняются из корня репозитория.
Данные загружаются через boto3 из `s3://mlops26-course-bucket/prepared/train.csv` в Yandex Object Storage.

Если файла `.env` ещё нет, выполните `cp .env.example .env`. Укажите в нём
`AWS_ACCESS_KEY_ID` (идентификатор) и `AWS_SECRET_ACCESS_KEY` (секрет).
Путь задают `S3_BUCKET`, `S3_KEY` и `S3_ENDPOINT_URL`. Для локального запуска в bash или zsh загрузите переменные в текущий терминал:

```bash
set -a
source .env
set +a
```

Держите ключи только локально. Не добавляйте в Git исходный CSV, обученную модель и хранилище экспериментов.

## Локальный запуск

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter nbconvert --execute --inplace --to notebook 01_training.ipynb
```

В VS Code можно выбрать ядро из `.venv` и выполнить все ячейки по порядку. Запускайте редактор из терминала с загруженными переменными. В `data.py` находятся чтение S3, списки признаков и разбиение 80/20. В `01_training.ipynb` сравниваются медиана и дерево решений.

В `model.py` собирается Pipeline. Команда ниже обучает случайный лес, сохраняет его вместе с предобработкой в `artifacts/model.pkl` и проверяет прогнозы после загрузки. Загружайте только собственные pickle-файлы.

```bash
jupyter nbconvert --execute --inplace --to notebook 02_pipeline.ipynb
```

## Обучение без Jupyter

`python train.py` загружает данные, обучает модель и выводит MAE и RMSE. Программа сохраняет `model.pkl` и `predictions.csv` в каталог `MODEL_DIR` (локально по умолчанию `artifacts`).

Для отдельного запуска обучения в Docker выполните `docker compose run --build --rm train`. Compose читает `.env` автоматически. В контейнере каталог `/models` подключён к именованному тому `models`, который остаётся после завершения процесса. Dockerfile копирует только код и списки зависимостей.

## Docker Compose и FastAPI

Запустите Docker Desktop. Если на Mac команда docker недоступна, выполните `export PATH="$HOME/.docker/bin:$PATH"`. Из корня проекта с настроенным `.env`:

```bash
docker compose up --build -d
docker compose ps -a
docker compose logs train
curl -sS http://127.0.0.1:8000/predict -H 'Content-Type: application/json' --data @request.json
```

Сначала `train` завершается с кодом 0. По условию `service_completed_successfully` запускается `api`. Общий том смонтирован в API только для чтения. При старте FastAPI один раз загружает Pipeline, доступ к S3 ему не нужен. Если процесс только запустился, дождитесь `Application startup complete` в `docker compose logs api`.

В `request.json` пример для двух гостей в Вестминстере. Ответ в фунтах за ночь — `{"prediction":249.32}`. Полная схема и интерактивная форма доступны на [странице API](http://127.0.0.1:8000/docs). Некорректные поля возвращают HTTP 422.

Остановить сервис можно командой `docker compose stop`. Перед защитой при уже созданных контейнерах достаточно `docker compose start api`. Для запуска без Docker при наличии локальной модели выполните `uvicorn api:app --port 8000` после остановки контейнера API.

## Эксперименты

```bash
jupyter nbconvert --execute --inplace --to notebook --ExecutePreprocessor.timeout=180 03_mlflow.ipynb
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5001
```

Вторая команда необязательна. В [интерфейсе MLflow](http://127.0.0.1:5001) откройте `london-nightly-price`. Параметры и метрики хранятся в SQLite, артефакт каждого запуска — в `mlruns`. Сравнение из `mlflow.search_runs` сохранено в ноутбуке. Два запуска используют одни и те же объявления.

| Модель | MAE, £ | RMSE, £ |
|---|---:|---:|
| Дерево | 113.61 | 713.70 |
| Случайный лес | 100.61 | 709.21 |

Для запуска только проверок предусмотрен сокращённый список `requirements-test.txt`. В нём нет MLflow и Jupyter.
