# HW1 Regression Base

Решение базового домашнего задания по регрессии стоимости автомобилей.

Репозиторий: https://github.com/Egorov050/hw1-regression-base

## Демо приложения

Streamlit-приложение: https://hw1-regression-base-2jcjmca7yhx99d6t6egzdt.streamlit.app/

## Что внутри

- `HW1_Regression_base_solution.ipynb` — решение задания и расчёты;
- `car_price_model.pickle` — обученная модель;
- `app.py` — приложение Streamlit для прогноза цены;
- `car_features.py` — обработка признаков;
- `data/` — исходные train и test данные;
- `results/` — графики и таблица метрик;
- `tests/` — проверки модели и приложения.

## Результат

Финальная модель — Ridge-регрессия с категориальными признаками.

- Test R²: **0.626**;
- доля прогнозов с ошибкой не более 10%: **24.9%**.

Цены указаны в индийских рупиях. Данные исторические, поэтому приложение предназначено для учебной демонстрации.

## Как запустить ноутбук

```bash
python -m pip install -r requirements-notebook.txt
```

Для одного только приложения достаточно `requirements.txt`.

После установки откройте `HW1_Regression_base_solution.ipynb` и выполните ячейки по порядку.

## Как запустить приложение

```bash
streamlit run app.py
```

Приложение принимает данные одного автомобиля вручную или CSV-файл. Пример находится в `example_input.csv`.

## Проверка

```bash
pytest -q
```

Исходное задание: [HW1 Regression Base](https://github.com/Murcha1990/ML_AI26/blob/main/homeworks/base/HW1_Regression_with_inference_base.ipynb).
