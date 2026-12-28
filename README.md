# Сколько стоит ночь в Лондоне?

Учебный проект по MLOps на объявлениях Inside Airbnb. Оцениваем цену за ночь по характеристикам жилья. Основная метрика — MAE. Она показывает, на сколько денежных единиц в среднем ошибается прогноз.

[Отчёт и результаты](REPORT.md) · [Проверки CI](https://github.com/ruslanislamov73/hse-mlops-2026/actions)

## Карта проекта

| Этап | Файлы |
|---|---|
| Загрузка и обучение | [data.py](data.py), [01_training.ipynb](01_training.ipynb) |
| Общий Pipeline | [model.py](model.py), [02_pipeline.ipynb](02_pipeline.ipynb) |
| Обучение и API | [train.py](train.py), [api.py](api.py), [compose.yaml](compose.yaml), [пример запроса](request.json) |
| Эксперименты и статистика | [03_mlflow.ipynb](03_mlflow.ipynb), [04_statistics.ipynb](04_statistics.ipynb) |
| Проверки и панель | [тесты](tests/test_project.py), [workflow](.github/workflows/tests.yml), [app.py](app.py) |

## Данные и доступ

Нужен Python 3.12. Все команды выполняются из корня репозитория.
Данные загружаются через boto3 из `s3://mlops26-course-bucket/prepared/listings.csv` в Yandex Object Storage.

Если окружение осталось от мартовской версии, замените в `.env` строку с ключом на `S3_KEY=prepared/listings.csv` и заново загрузите переменные. Одиночный снимок не подходит для временной проверки.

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

В VS Code можно выбрать ядро из `.venv` и выполнить все ячейки по порядку. Запускайте редактор из терминала с загруженными переменными. В `data.py` находятся чтение S3, списки признаков и разбиение по первому появлению listing_id. Обучаем на марте (5 724), сравниваем модели на июне (2 155 новых объявлений), проверяем на сентябре (1 107 новых объявлений). Пересечений ID нет. В `01_training.ipynb` сравниваются медиана и дерево решений.

В `model.py` собирается Pipeline. Команда ниже обучает случайный лес, сохраняет его вместе с предобработкой в `artifacts/model.pkl` и проверяет прогнозы после загрузки. Загружайте только собственные pickle-файлы.

```bash
jupyter nbconvert --execute --inplace --to notebook 02_pipeline.ipynb
```

## Обучение без Jupyter

`python train.py` загружает данные, обучает модель и выводит MAE, RMSE и R² по месяцам. Программа сохраняет `model.pkl`, июньские прогнозы `baseline.csv`, сентябрьские `new_sample.csv` и сентябрьские пары цена–прогноз `predictions.csv` в каталог `MODEL_DIR` (локально по умолчанию `artifacts`).

Для отдельного запуска обучения в Docker выполните `docker compose run --build --rm train`. Compose читает `.env` автоматически. В контейнере каталог `/models` подключён к именованному тому `models`, который остаётся после завершения процесса. Dockerfile копирует только код и списки зависимостей.

## Docker Compose и FastAPI

Запустите Docker Desktop. Если на Mac команда docker недоступна, выполните `export PATH="$HOME/.docker/bin:$PATH"`. Из корня проекта с настроенным `.env`:

```bash
docker compose up --build --force-recreate -d
docker compose ps -a
docker compose logs train
curl -sS http://127.0.0.1:8000/predict -H 'Content-Type: application/json' --data @request.json
```

Сначала `train` завершается с кодом 0. По условию `service_completed_successfully` запускается `api`. Общий том смонтирован в API только для чтения. При старте FastAPI один раз загружает Pipeline, доступ к S3 ему не нужен. Если процесс только запустился, дождитесь `Application startup complete` в `docker compose logs api`.

В `request.json` пример для двух гостей в Вестминстере. Ответ в фунтах за ночь — `{"prediction":256.58}`. Полная схема и интерактивная форма доступны на [странице API](http://127.0.0.1:8000/docs). Некорректные поля возвращают HTTP 422.

Остановить сервис можно командой `docker compose stop`. Перед защитой при уже созданных контейнерах достаточно `docker compose start api`. Для запуска без Docker при наличии локальной модели выполните `uvicorn api:app --port 8000` после остановки контейнера API.

## Эксперименты

```bash
jupyter nbconvert --execute --inplace --to notebook --ExecutePreprocessor.timeout=180 03_mlflow.ipynb
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5001
```

Вторая команда необязательна. В [интерфейсе MLflow](http://127.0.0.1:5001) откройте `london-listings-2026`. Параметры и метрики хранятся в SQLite, артефакт каждого запуска — в `mlruns`. Сравнение из `mlflow.search_runs` сохранено в ноутбуке. Два запуска используют одни и те же объявления.

| Модель | MAE июнь, £ | MAE сентябрь, £ | RMSE сентябрь, £ |
|---|---:|---:|---:|
| Дерево | 108.75 | 102.76 | 409.85 |
| Случайный лес | 96.80 | 93.29 | 403.49 |

Для запуска только проверок предусмотрен сокращённый список `requirements-test.txt`. В нём нет MLflow и Jupyter.

## Тесты и CI

```bash
python -m pip install -r requirements-test.txt
pytest -q
```

В `tests/test_project.py` S3 заменяется объектом в памяти, а модель обучается на шести мартовских строках. Восемь тестов проверяют разбиение по датам и ID, повторы, обучение медиан только на марте, чтение, состав признаков, обработка пропусков и новых категорий, совпадение прогнозов после pickle, ответы API 200 и 422. Workflow `.github/workflows/tests.yml` запускается на push и pull_request. [История запусков](https://github.com/ruslanislamov73/hse-mlops-2026/actions/workflows/tests.yml).

## Сравнение прогнозов

После установки основного `requirements.txt` выполните:

```bash
streamlit run app.py --server.address 127.0.0.1
```

Откройте [панель](http://127.0.0.1:8501). По умолчанию сравниваются июнь (`baseline.csv`) и сентябрь (`new_sample.csv`). В корне лежат прогнозы одного обученного леса без идентификаторов и фактических цен. После повторного обучения свежие файлы из `artifacts/` можно загрузить через боковую панель. Чтобы посмотреть только базу, снимите отметку «Показать сентябрь 2026».

CSV должен иметь заголовки и числовой столбец прогнозов. Поддерживаются запятая, точка с запятой и табуляция. Проверьте выбор столбца на боковой панели. Если в файле есть реальные цены, не выбирайте их вместо прогноза. Высота столбцов показывает долю объектов в общих интервалах. По линии можно прочитать долю объектов с прогнозом не выше выбранной цены.

## Статистическое расширение

`jupyter nbconvert --execute --inplace --to notebook 04_statistics.ipynb`

Гипотеза H₀ — ожидаемая разность абсолютных ошибок дерева и леса равна нулю. Альтернатива двусторонняя, уровень 5%. Парный bootstrap на 1 107 новых сентябрьских объявлениях (10 000 повторов) даёт снижение MAE на £9.47, 95%-й интервал от £5.30 до £13.73, приближённое p < 0.001 по центрированному bootstrap. Для похожих объявлений предпочтителен лес. Эффект относится к фиксированным моделям и сентябрьской выборке. Для переноса на будущие даты нужна отдельная проверка.
