# Детектор нейрослопа

Детектор для задания курса. Проверяет, похож ли текст на написанный языковой моделью.

## Запуск

Нужен Python 3.12. Веса лежат в файле [detector.joblib](detector.joblib).

```bash
python -m pip install -r requirements.txt
python predict.py --input input.jsonl --output predictions.csv
```

В каждой строке входного файла должны быть `id` и `text`. В выходном CSV `pred=1` означает, что детектор пометил текст как сгенерированный.

[Отчёт с результатами](REPORT.md), [датасет](data/paired_corpus.parquet) и [таблица по Common Crawl](cc_share.csv). Команды для повторения экспериментов лежат в [REPRODUCE.md](REPRODUCE.md).
