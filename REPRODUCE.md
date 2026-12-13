# Воспроизведение исследования

Для разметки достаточно [README](README.md). Для экспериментов нужны Python 3.12 или 3.13, `curl` и `llama-server`. Мы использовали llama.cpp 1.1.1 (commit `1579b0254`) и Apple M3 Pro. Для E5 можно выбрать `--device cpu` или `--device cuda`. Генерации и скоры могут немного различаться между устройствами и версиями llama.cpp. Готовые корпуса и предсказания входят в архив.

## Проверка разметки

Положите `public.parquet` из [папки задания](https://drive.google.com/drive/folders/1ZUaKYoCDNjFp4iaxyY7tbgSiGPFEnSTo?usp=sharing) в корень проекта. Установите зависимости из README и запустите:

```bash
python -c 'import pandas as pd; pd.read_parquet("public.parquet", columns=["id", "text"]).to_json("public_input.jsonl", orient="records", lines=True, force_ascii=False)'
python predict.py --input public_input.jsonl --output public_check.csv
python evaluate.py --labels public.parquet --predictions public_check.csv
```

Эта проверка показывает, что оценщик принимает CSV. Для оценки качества используйте предсказания из `metrics/`: итоговые веса обучены на всей публичной выборке. Путь к другим весам можно передать через `--weights`. Контрольная сумма поставляемых весов указана в `weights.sha256`.

## Подготовка к экспериментам

```bash
python -m pip install -r requirements-research.txt
mkdir -p scratch/models scratch/embeddings
```

## 1. Автономный детектор и признаки

```bash
python train.py --public public.parquet --weights scratch/detector.joblib --validation scratch/public_oof.csv
python research/feature_variants.py --public public.parquet --method organizer --out scratch
for method in tfidf style diverse ensemble organizer; do
  python evaluate.py --labels public.parquet --predictions "scratch/public_oof_$method.csv"
done
```

`train.py` использует StratifiedGroupKFold с пятью фолдами и seed 42. URL нужен только для группировки, объединённой с точными нормализованными совпадениями текста. Рабочий порог подбирается по F1 на OOF, затем модели переобучаются на всей публичной выборке. Рецепт организаторов сохраняет их признаки и модель, но оценивается на тех же фолдах с тем же фиксированным порогом 0, что и прочие варианты.

## 2. Эмбеддинги, LLM-судья, общий тест и новые генераторы

```bash
python research/embeddings.py --data public.parquet data/paired_corpus.parquet data/stress_corpus.parquet --out-dir scratch/embeddings
python research/fetch_judge.py --out scratch/models/deepseek-r1-1.5b.gguf
python research/judge.py --data public.parquet --model scratch/models/deepseek-r1-1.5b.gguf --out scratch/judge_public.csv --parallel 24
python research/judge.py --data data/paired_corpus.parquet --model scratch/models/deepseek-r1-1.5b.gguf --out scratch/judge_corpus.csv --parallel 12
python research/judge.py --data data/stress_corpus.parquet --model scratch/models/deepseek-r1-1.5b.gguf --out scratch/judge_stress.csv --parallel 12
python research/compare.py public --data public.parquet --vectors scratch/embeddings/public.npz --judge scratch/judge_public.csv --out scratch
python research/compare.py matched --data data/paired_corpus.parquet --vectors scratch/embeddings/paired_corpus.npz --judge scratch/judge_corpus.csv --out scratch
python research/compare.py logo --data public.parquet --vectors scratch/embeddings/public.npz --judge scratch/judge_public.csv --out scratch
python research/stress_evaluate.py --public public.parquet --public-vectors scratch/embeddings/public.npz --data data/stress_corpus.parquet --vectors scratch/embeddings/stress_corpus.npz --weights detector.joblib --judge scratch/judge_stress.csv --out scratch
```

Дополнительный тест перефразирования использует фолды исходных документов. Успешные перефразирования строятся в `scratch` из публичных текстов.

```bash
python research/public_attack.py --public public.parquet --oof metrics/public_oof_ensemble.csv --models scratch/models --pairs scratch/public_attack_pairs.parquet --out scratch
```

E5 загружается с фиксированного коммита, указанного в скрипте. Судья может продолжать прерванный прогон из своего CSV для того же набора документов и тех же весов. LLM работает локально, в запрос включён фрагмент документа и инструкция выбрать A или B. Размеченные примеры в промпте отсутствуют. [multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base) · [DeepSeek-R1-Distill-Qwen-1.5B Q4_K_M](https://ollama.com/library/deepseek-r1:1.5b)

## 3. Сбор пар и стресс-данных с нуля

```bash
python research/snapshot_sources.py --out scratch/sources.jsonl --per-lang 48
for generator in Qwen2.5-0.5B-Instruct SmolLM2-360M-Instruct gemma-3-270m-it; do
  python research/generate.py --sources scratch/sources.jsonl --models scratch/models --generator "$generator" --out "scratch/gen_$generator.jsonl" --parallel 8
done
python research/assemble.py --sources scratch/sources.jsonl --generated scratch/gen_*.jsonl --out scratch/paired_corpus.parquet --audit scratch/corpus_audit.json
python research/stress_sources.py --out scratch/stress_sources.jsonl
python research/stress_generate.py --corpus scratch/paired_corpus.parquet --sources scratch/stress_sources.jsonl --models scratch/models --out scratch/stress_corpus.parquet
```

Скрипт генерации сам скачает GGUF нужных версий. HTML и API у стресс-источников могут измениться. Для точного повторения экспериментов на зафиксированных данных используйте поставляемые Parquet.

## 4. Common Crawl

Результат из поставляемых скоров без повторной загрузки текстов:

```bash
python research/prevalence.py --labels public.parquet --oof metrics/public_oof_ensemble.csv --weights detector.joblib --scores data/cc_scores.parquet --out scratch/cc_share.csv
python research/plot_prevalence.py --data scratch/cc_share.csv --out scratch/cc_share.png
```

Воспроизведение от диапазонов WET:

```bash
python research/crawl.py --manifest data/cc_manifest.csv --out scratch/cc_texts.jsonl
python research/prevalence.py --crawl scratch/cc_texts.jsonl --labels public.parquet --oof metrics/public_oof_ensemble.csv --weights detector.joblib --scores scratch/cc_scores.parquet --out scratch/cc_share.csv
```

Без `--manifest` скрипт выбирает фрагменты из доступного индекса. Для итоговых оценок к первому отбору с seed 42018 добавлены окна 2023–2025 годов с seed 42019. Итоговый манифест фиксирует оба отбора. В обеих командах оценки используются фиксированные 2 000 бутстрэп-повторов. Контрольные таблицы в архиве позволяют пересчитать результаты без доступа к текстам страниц.
