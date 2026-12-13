# Детектор нейрослопа

Определяет, похож ли текст на сгенерированный. На публичной выборке PR-AUC — 0,889, F1 — 0,802.

## Запуск

Нужен Python 3.12. Модель работает на CPU без интернета.

```bash
python -m pip install -r requirements.txt
python predict.py --input input.jsonl --output predictions.csv
```

В `input.jsonl` на каждой строке — объект с `id` и `text`. На выходе CSV с `id,score,pred`. Метка `1` означает, что модель считает текст сгенерированным.

[Веса](detector.joblib) · [Отчёт](REPORT.md) · [Датасет](data/paired_corpus.parquet) · [Common Crawl](cc_share.csv) · [Как повторить эксперименты](REPRODUCE.md)
