# ДЗ_4 Мониторинг — Credit Model Monitoring

Практическая работа: построить систему мониторинга модели кредитного скоринга.

## Что сделано

1. Датасет `credit-g`: 1000 строк, 20 признаков; цель `good` / `bad`.
2. Обучен классификатор (`CatBoost`, если установлен; иначе `HistGradientBoosting`).
3. Смоделирован дрейф: `age +5` и изменение распределения целевых классов.
4. Посчитан дрейф: PSI/KS по признакам; предусмотрен запуск `Evidently`.
5. Посчитана fairness по `sex` (выводится из `personal_status`).
6. F1, recall, drift и fairness экспортируются в Prometheus; добавлены alert-правила.

## Запуск

```bash
pip install -r requirements.txt
python -m src.train
python -m src.monitor
python -m src.serve_metrics
```

Prometheus:

```bash
promtool check config prometheus/prometheus.yml
promtool check rules prometheus/alerts.yml
```

## Результаты

- Test ROC-AUC: 0.7521
- Recall: 0.8286
- Precision: 0.8056
- F1: 0.8169
- Drifted features: 2 (`age`, `credit_amount`)
- Age +5 shift: PSI 1.028 for `age`
- Target distribution: 70/30 -> 50/50
- Fairness recall gap by sex: 0.04 (clean), 0.09 (drifted)

## Файлы

- `src/common.py` — данные, модель, метрики
- `src/train.py` — обучение
- `src/monitor.py` — дрейф, fairness, Prometheus-файл, графики
- `src/serve_metrics.py` — HTTP `/metrics`
- `reports/monitoring_metrics.json` — итоговые метрики
- `reports/drift_report.json` — дрейф по признакам
- `reports/fairness_report.json` — fairness по полу
- `prometheus/prometheus.yml` — scrape-конфиг
- `prometheus/alerts.yml` — правила алертов
- `reports/psi.png`, `reports/fairness.png` — графики

> Учебный проект. Не для реального кредитного решения.
