# Хитбокс: прогнозирование хитов компьютерных игр (ROC-AUC)

Решение задачи предсказания успеха видеоигры до релиза (ансамбль `v7` из двух пробит-моделей и двух моделей `CatBoost`) и локальный веб-сервис «Хитбокс» для проверки игр и портфелей. Подробный разведочный анализ данных (EDA), обоснование выбора признаков и алгоритмов, а также журнал экспериментов находятся в ноутбуке [solution.ipynb](solution.ipynb).

## Состав репозитория

- [solution.ipynb](solution.ipynb) - полный воспроизводимый ноутбук (EDA, графики, обучение моделей, сравнение метрик, эксперименты и сохранение сабмита при `SEED = 42`).
- [main.py](main.py) - модуль с 5x10-Fold пайплайном обучения и инференса.
- [app.py](app.py) - локальный веб-сервер прототипа «Хитбокс» на базе сохранённой модели.
- [hitbox.html](hitbox.html) - веб-интерфейс сервиса.
- [start.bat](start.bat) - быстрый запуск веб-сервиса в Windows.
- [outputs/hitbox_ensemble_v7.pkl](outputs/hitbox_ensemble_v7.pkl) - сохранённый обученный ансамбль моделей.
- [outputs/submission.csv](outputs/submission.csv) - готовый файл с прогнозами для `test.csv`.
- [requirements.txt](requirements.txt) - список зависимостей Python.

## Установка зависимостей

Требуется Python 3.10 или новее.

```bash
python -m venv .venv
```

Активация окружения и установка пакетов:

Windows (cmd):
```bat
.venv\Scripts\activate
pip install -r requirements.txt
```

Linux / macOS:
```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Подготовка данных

Для запуска обучения (`main.py` или `solution.ipynb`) нужны официальные файлы `train.csv`, `test.csv` и `sample_submission_05.csv`. По умолчанию скрипты ищут их в папке `../case3-game/` относительно корня репозитория или рядом с `main.py`. Также путь к данным можно передать явно через аргумент `--data-dir`.

Для запуска веб-сервиса на готовой модели из [outputs/hitbox_ensemble_v7.pkl](outputs/hitbox_ensemble_v7.pkl) исходные CSV не требуются.

## Запуск веб-сервиса

Через скрипт в Windows (двойной клик по файлу или из терминала):
```bat
start.bat
```

Или напрямую через Python:
```bash
python app.py
```

После запуска откроется интерфейс по адресу `http://localhost:8000`. При необходимости переобучить сохранённый ансамбль с нуля используйте флаг:
```bash
python app.py --retrain
```

## Запуск Jupyter Notebook

```bash
jupyter notebook solution.ipynb
```

В интерфейсе Jupyter выберите `Kernel -> Restart & Run All`, чтобы выполнить все ячейки сверху вниз.

## Запуск обучения и генерации сабмита из консоли

Запуск со стандартным поиском данных:
```bash
python main.py
```

Запуск с явным указанием путей и параметров:
```bash
python main.py --data-dir "../case3-game" --output-dir "outputs" --sample-submission "../case3-game/sample_submission_05.csv" --folds 10 --repeats 5 --seed 42
```

Время полного прогона на 50 фолдах составляет около 6-7 минут, итоговый файл сохраняется в [outputs/submission.csv](outputs/submission.csv).
