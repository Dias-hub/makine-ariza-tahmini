# training/ — воспроизведение обучения · Eğitimin yeniden üretilmesi

Эта папка нужна, чтобы **весь расчёт (данные → модель → результаты) можно было запустить на своём компьютере**.
Она **никак не влияет на работающее приложение**: сервер (Render) использует только файлы в корне репозитория
(`main.py`, `features.py`, `models/`, `static/`, `requirements.txt`). Всё, что делают скрипты отсюда, пишется в папку `training/output/`.

*Bu klasör, tüm hesaplamayı (veri → model → sonuçlar) kendi bilgisayarda çalıştırabilmek içindir. Çalışan uygulamayı etkilemez; çıktılar `training/output/` klasörüne yazılır.*

## Что здесь · İçindekiler

| Файл | Назначение |
|---|---|
| `ai4i2020.csv` | Исходные данные (AI4I 2020, UCI) |
| `Makine_Ariza_Tahmini.ipynb` | **Ноутбук**: весь проект с таблицами и графиками (EDA, корреляции, регрессия, модели, результаты). Открывается прямо на GitHub с готовыми выводами |
| `01_split_eda.py` | Чтение данных, удаление утечки, разбиение 80/20, EDA (только на обучающей части) |
| `02_modeling.py` | Pipeline, три модели, GridSearchCV, сравнение 5×3, сохранение модели |
| `03_results.py` | Порог, тест (один раз), ошибки, важность признаков, шум и сдвиг |
| `04_build_deploy.py` | Сборка пакета для сервера (в `output/deploy/`, **не** в корень репозитория) |
| `features.py` | Три новых признака (одинаковы при обучении и в приложении) |
| `run_all.py` | Запускает 01 → 02 → 03 → 04 одной командой |
| `requirements-train.txt` | Библиотеки для обучения (отдельно от `requirements.txt` сервера) |

## Как запустить · Nasıl çalıştırılır

```bash
cd training
pip install -r requirements-train.txt

# вариант 1: всё сразу (около 1–2 минут)
python run_all.py

# вариант 2: по шагам
python 01_split_eda.py
python 02_modeling.py
python 03_results.py
python 04_build_deploy.py

# вариант 3: ноутбук
jupyter notebook Makine_Ariza_Tahmini.ipynb      # затем Kernel -> Restart & Run All
```

Проверено: Python 3.13, scikit-learn 1.9.1, pandas 3.0.5, numpy 2.5.3, matplotlib 3.11. Все случайности зафиксированы (`random_state=42`),
поэтому результаты воспроизводятся: тест PR-AUC = 0,8745; найдено 54 из 68 отказов (TN 1927, FP 5, FN 14, TP 54).

## Порядок мыслей · Mantık sırası
1. Выбрасываем идентификаторы и столбцы-типы отказа (утечка данных).
2. Делим 80/20 со стратификацией; **тест не трогаем** до самого конца.
3. EDA только на обучающей части.
4. Pipeline (признаки → предобработка → модель), чтобы ничего не «просачивалось» из валидации.
5. Dummy / логистическая регрессия / Random Forest; гиперпараметры подбираются на кросс-валидации внутри обучения.
6. Тест — один раз; ошибки, важность признаков, ограничения.

## Данные · Veri
AI4I 2020 Predictive Maintenance Dataset, S. Matzka, UCI Machine Learning Repository (id 601). Синтетический набор, учебное использование, источник указан в отчёте.
