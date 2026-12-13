# Детектор нейрослопа

Принимает тексты на русском, английском и других языках. На 4 113 публичных документах получил **PR-AUC 0,889** и **F1 0,802** в групповой кросс-валидации.

## Как запустить

Нужен Python 3.12. Детектор работает на CPU без сети. [Веса](detector.joblib) уже лежат рядом с кодом.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python predict.py --input input.jsonl --output predictions.csv
```

Входной JSONL содержит `id` и `text`. В выходном CSV — `id,score,pred`. Чем выше `score`, тем больше текст похож на сгенерированный. `pred=1` означает срабатывание детектора.

## Как проверить

Возьмите `sample_input.jsonl` из [папки задания](https://drive.google.com/drive/folders/1ZUaKYoCDNjFp4iaxyY7tbgSiGPFEnSTo?usp=sharing) и подставьте его в команду запуска. Пример результата лежит в [sample_predictions.csv](sample_predictions.csv). Прогон всей публичной выборки занял 22 секунды на Apple M3 Pro. [Проверка через evaluate.py](REPRODUCE.md)

[Отчёт](REPORT.md) · [Данные](DATA_CARD.md) · [Команды экспериментов](REPRODUCE.md) · [Common Crawl](cc_share.csv)

## Как сдать

Выложите папку `detector` одним репозиторием. В ответе на задание в LMS укажите ссылку на репозиторий и прямую ссылку на [веса](detector.joblib). Проверьте, что организаторы могут открыть обе ссылки до конца проверки. Корпуса, отчёт и `cc_share.csv` уже лежат в папке проекта.
