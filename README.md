# Shift 2026 — прогноз риска серьёзной просрочки (90+ дней)

Соревнование: предсказать риск выхода заёмщика в серьёзную просрочку (**90+ дней**) по заявкам на займ.
Целевая переменная — флаг просрочки в течение 90 дней после выдачи. Метрика качества — **ROC-AUC**.

---

## 🏆 Лидерборд

![Leaderboard](leaderboard.png)

---

## 🧱 Стек

- **Язык / версия:** Python 3.11
- **Модель:** `CatBoostClassifier` (1.2.10)
- **Библиотеки:** `pandas`, `numpy`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`, `shap`, `statsmodels`, `fastparquet`
- Полный список — в [`requirements.txt`](requirements.txt).

---

## 📂 Структура проекта

```
.
├── README.md               # этот файл
├── requirements.txt        # зависимости
├── submission.csv          # итоговый прогноз (application_id, target)
├── leaderboard.png         # скриншот лидерборда
├── competition.ipynb       # итоговый ноутбук-решение
├── datasets/
│   ├── original/           # исходные данные конкурса
│   └── prepared/           # подготовленные ETL-датасеты (parquet)
└── notebooks/
    ├── 1_EDA.ipynb                # разведочный анализ
    ├── 2_ETL.ipynb                # очистка + feature engineering
    ├── 3_MODEL_baseline.ipynb     # бейзлайн CatBoost
    ├── 4_MODEL_catboost_tuning.ipynb  # тюнинг гиперпараметров
    ├── 5_FEATURE_SELECTION_rfe.ipynb        # отбор признаков (RFE)
    ├── 5.1_FEATURE_SELECTION_shap.ipynb     # отбор признаков (SHAP)
    ├── 6_MODEL_catboost.ipynb               # итоговая CatBoost
    ├── 6.1_MODEL_blend_catboost_rfe_shap.ipynb        # блендинг RFE+SHAP
    ├── 6.2_MODEL_blend_catboost_rfe_shap_mi.ipynb     # блендинг RFE+SHAP+MI
    ├── 6.3_MODEL_blend_catboost_rfe_shap_mi_oof.ipynb # финальный блендинг (OOF-веса)
    ├── features/            # модули генерации признаков
    └── utils/               # вспомогательные утилиты (трансформеры, импайтер и т.д.)
```

---

## 📊 Данные

Исходные данные:

| Файл | Описание |
|------|----------|
| `train.csv` | заявки с известной целевой переменной |
| `test.csv` | заявки, для которых нужно сделать прогноз |
| `transactions.csv` | транзакционная история клиента до даты заявки |
| `bureau.csv` | внешняя кредитная история |
| `previous_loans.csv` | прошлые займы клиента |
| `sample_submission.csv` | пример файла ответа |


---

## 🔄 Пайплайн решения

1. **EDA** (`1_EDA.ipynb`) — исследование данных, проверка на дубликаты, выявление ключевых факторов риска:
   тип продукта, возраст, финансовая нагрузка, прошлые просрочки, параметры кредитной истории, транзакционная активность, временные изменения кредитного риска.
2. **ETL** (`2_ETL.ipynb`) — приведение типов, обработка дубликатов и пропусков, выбросов, генерация признаков (включая модули `features/*.py`) и сохранение подготовленных датасетов в `datasets/prepared/`.
3. **Baseline** (`3_MODEL_baseline.ipynb`) — первая модель **CatBoost**: `ROC-AUC ≈ 0.8269`.
4. **Тюнинг** (`4_MODEL_catboost_tuning.ipynb`) — подбор гиперпараметров для ускорения дальнейшего обучения.
5. **Feature selection** — сокращение признакового пространства тремя методами:
   - `5_FEATURE_SELECTION_rfe.ipynb` — рекурсивное исключение признаков (RFE);
   - `5.1_FEATURE_SELECTION_shap.ipynb` — важность по SHAP.
6. **Модель CatBoost** (`6_MODEL_catboost.ipynb`) — обучение на отобранных признаках, временная кросс-валидация.
7. **Blending / ансамбль** — объединение предсказаний моделей, обученных на разных подмножествах признаков:
   - `6.1` — RFE + SHAP;
   - `6.2` — RFE + SHAP + MI;
   - `6.3` (**финальный**) — подбор оптимальных весов блендинга на OOF-предсказаниях.

### Итоги EDA
Основные группы факторов, влияющих на риск просрочки:
- тип продукта;
- возраст;
- финансовая нагрузка клиента;
- наличие предыдущих просрочек;
- параметры кредитной истории;
- транзакционная активность;
- временные изменения кредитного риска.

---

## 📈 Результаты (ROC-AUC)

| Этап | Ноутбук | ROC-AUC |
|------|---------|---------|
| Baseline | `3_MODEL_baseline.ipynb` | ≈ 0.8269 |
| CatBoost | `6_MODEL_catboost.ipynb` | ≈ 0.8375 |
| Blend RFE+SHAP | `6.1_MODEL_blend_catboost_rfe_shap.ipynb` | ≈ 0.8413 |
| Blend RFE+SHAP+MI | `6.2_MODEL_blend_catboost_rfe_shap_mi.ipynb` | ≈ 0.8378 |
| **Blend OOF (финал)** | `6.3_MODEL_blend_catboost_rfe_shap_mi_oof.ipynb` | **OOF ≈ 0.8336** |

Итоговое решение — **6.3**: блендинг трёх моделей CatBoost (RFE, SHAP, MI) с весами,
подобранными по оптимизации ROC-AUC на OOF-предсказаниях.

---

## 🚀 Воспроизведение

```bash
# 1. Установка зависимостей
pip install -r requirements.txt

# 2. Запуск ноутбуков последовательно (1 → 6.3)
jupyter notebook notebooks/
```

Финальный прогноз сохраняется в `notebooks/submission.zip` (архив с `submission.csv`)
и дублируется в корне как `submission.csv`.

---

## 📤 Формат сабмита

Файл `submission.csv` с колонками:
- `application_id` — идентификатор заявки из `test.csv`;
- `target` — предсказанная вероятность (0–1).

Пример:
```
application_id,target
1,0.78
2,0.23
3,0.91
```