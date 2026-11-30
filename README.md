# Лабораторная работа №2. Модель цены аренды квартиры

**Автор: Диденко Никита**

**Вариант 9**

---

## 1. Настройка окружения и запуск

- **Версия Python:** `3.13.18`
- **Установка зависимостей:**
  ```bash
  pip install -r requirements.txt
  ```
- **Откуда запускать Jupyter:** рекомендуется запускать из корня проекта (`lab2/`):
  ```bash
  jupyter lab
  ```
  Во всех ноутбуках настроено автоматическое определение корня проекта (`ROOT`), поэтому `import modules...` и относительные пути работают как при запуске из корня `lab2/`, так и при запуске напрямую из `lab2/notebooks/`.

### Порядок запуска

1. [`notebooks/01_preparation.ipynb`](notebooks/01_preparation.ipynb) — загрузка `data/raw/rent_v09.csv`, удаление точных дублей и удаление строк без таргета, отделение сырой тестовой выборки (`data/interim/test.csv`), разбиение на `train`/`valid`, аудит и разведочный анализ данных на `train`, сохранение `models/preprocessor_base.joblib` и выборок в `data/processed/`.
2. [`notebooks/02_feature_engineering.ipynb`](notebooks/02_feature_engineering.ipynb) — анализ нелинейностей (зависимость от года постройки, удалённость от центра, этажность, фото), заполнение пропусков по группам и новые признаки, полученные из логики рынка недвижимости (`modules/transformers.py`), сравнение 4 препроцессоров на 5-fold CV, сохранение `models/preprocessor_fe.joblib` и `models/preprocessor_poly.joblib`.
3. [`notebooks/03_modeling.ipynb`](notebooks/03_modeling.ipynb) — сравнение 13 моделей (`DummyRegressor`, линейные/регуляризованные модели, сплайны, полиномиальные взаимодействия, `DecisionTree`, `kNN`, `SVR`, `MLPRegressor`), подбор гиперпараметров лидера (`GridSearchCV`), интерпретация (`permutation_importance` и коэффициенты), анализ остатков, обучение финальной модели на `train + valid` и сохранение `models/best_model.joblib` и `models/model_info.json`.
4. Инференс на сырых тестовых данных:
   ```bash
   python inference.py --test_path data/interim/test.csv
   ```
   Скрипт загружает `models/best_model.joblib`, строит прогнозы через `predict`, считает `R²`, `MAE`, `RMSE` на всём тесте и сохраняет рядом с входным файлом:
   - `{test_filename}_predicts.csv` — исходная тестовая выборка с колонкой `predict`;
   - `{test_filename}_metrics.txt` — строка `R2=...|MAE=...|RMSE=...`.

---

## 2. Структура репозитория

```text
lab2/
├── README.md                              инструкция запуска, описание файлов и результатов
├── requirements.txt                       окружение с точными версиями
├── inference.py                           скрипт для предсказания на тестовых данных
├── .gitignore                             исключает папку data/ и кэши из git
├── modules/
│   ├── __init__.py                        инициализация пакета модулей
│   ├── style.py                           единая палитра и стиль графиков matplotlib
│   ├── plots.py                           функции графиков для визуализации
│   └── transformers.py                    константы, очистка аномалий, GroupMedianImputer, RentFeatureGenerator, сборка Pipeline
├── notebooks/
│   ├── 01_preparation.ipynb               аудит, разбиение train/valid/test, РАД, базовый препроцессор
│   ├── 02_feature_engineering.ipynb       исследование нелинейностей, конструирование признаков и сравнение препроцессоров
│   └── 03_modeling.ipynb                  сравнение моделей, выбор параметра, интерпретация, анализ остатков
├── models/
│   ├── best_model.joblib                  единый финальный Pipeline (предобработка + модель)
│   ├── model_info.json                    метаданные лучшей модели, гиперпараметры и метрики valid
│   ├── preprocessor_base.joblib           базовый препроцессор
│   ├── preprocessor_fe.joblib             препроцессор с доменными признаками
│   └── preprocessor_poly.joblib           препроцессор с доменными признаками и Poly2
└── data/                                  не отслеживается git (.gitignore)
    ├── raw/                               выданные файлы варианта (rent_v09.csv)
    ├── interim/                           сырая тестовая выборка (test.csv, train_raw.csv, valid_raw.csv) и выходы inference.py
    └── processed/                         подготовленные данные для моделирования train.csv и valid.csv
```

---

## 3. Выбранная модель и качество на тесте

- Выбранная модель: `Poly2 + Ridge` (`alpha = 210.0`) на базе `make_fe_preprocessor(mode="poly")` с логарифмированием целевой переменной `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)`.
- Основная метрика отбора: `RMSE` (₽), контролировались также `MAE` и `R²`.
- Воспроизводимость: во всех разбиениях и алгоритмах зафиксирован `RANDOM_STATE = 42`.
- Качество на отложенной тестовой выборке (`data/interim/test.csv`, 2 432 строки):
  - На сыром тесте: **`R2 = 0.8526` | `MAE = 4113.51 ₽` | `RMSE = 6827.85 ₽`**.
  - Диагностически при приведении единиц целевой переменной на тесте (`rent_rub < 5000 -> * 1000`): **`R2 = 0.9034` | `MAE = 3790.85 ₽` | `RMSE = 5480.63 ₽`**.

---

## 4. Использование ИИ-ассистентов

Использовался для:
- корректного создания и работы `modules/` (создание стилей, построение графиков), 
- генерации структуры ноутбуков, 
- оформления текстов (в том числе README), 
- консультирования по работе с библиотеками (scikit-learn, pandas).