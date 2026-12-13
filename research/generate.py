"""Generate bilingual matched pairs with three pinned local GGUF models."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

import requests

MODELS = {
    "Qwen2.5-0.5B-Instruct": ("bartowski/Qwen2.5-0.5B-Instruct-GGUF", "41ba88dbac95fed2528c92514c131d73eb5a174b"),
    "SmolLM2-360M-Instruct": ("bartowski/SmolLM2-360M-Instruct-GGUF", "7be6f65f1db715fe5dc5a4634c0d459b4eed42ec"),
    "gemma-3-270m-it": ("lmstudio-community/gemma-3-270m-it-GGUF", "2a3f11cd1f383dc6fa7d34c34aef9e44d5bdedf2"),
}
GENERATORS = tuple(MODELS)
MODES = ("rewrite", "title", "continue", "summary")
SEED = 42


def model_path(directory, name):
    return directory / f"{name}-Q4_K_M.gguf"


def get_model(directory, name):
    path = model_path(directory, name)
    if path.exists():
        return path
    repo, commit = MODELS[name]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    subprocess.run(["curl", "-fLsS", "--retry", "3", "--retry-all-errors",
                    f"https://huggingface.co/{repo}/resolve/{commit}/{path.name}?download=true",
                    "-o", str(temporary)], check=True)
    temporary.replace(path)
    return path


class Server:
    def __init__(self, path, port, parallel, log):
        self.address = f"http://127.0.0.1:{port}"
        self.log = log.open("wb")
        self.process = subprocess.Popen(
            ["llama-server", "--host", "127.0.0.1", "--port", str(port),
             "-m", str(path), "-c", str(parallel * 2048), "--parallel", str(parallel),
             "-t", "4", "-ngl", "99", "--jinja", "--no-warmup"], stdout=self.log, stderr=self.log)
        for _ in range(90):
            if self.process.poll() is not None:
                break
            try:
                if requests.get(self.address + "/health", timeout=1).ok:
                    return
            except requests.RequestException:
                pass
            time.sleep(1)
        self.close()
        raise RuntimeError(f"llama-server startup failed; see {log}")

    def post(self, endpoint, payload):
        response = requests.post(self.address + endpoint, json=payload, timeout=240)
        response.raise_for_status()
        return response.json()

    def chat(self, prompt, **options):
        return self.post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": prompt}], "seed": SEED, **options
        })["choices"][0]

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait()
        self.log.close()


def clean(text):
    text = re.sub(r"(?m)^\s*(?:#{1,6}\s+|[-*•]\s+|\d+[.)]\s+)", "", text)
    text = re.sub(r"[\x60*]|\[(?:edit|править)\]", "", text, flags=re.I)
    return " ".join(text.split())


def crop_words(text, target):
    return " ".join(text.split()[:target])


def prompt_for(row, mode):
    text, title = row["text"], row["title"]
    if row["lang"] == "ru":
        action = {
            "rewrite": f"Перепиши этот текст другими словами, сохранив смысл.\n\n{text}",
            "title": f"Напиши энциклопедический текст на тему «{title}».",
            "continue": f"Продолжи этот энциклопедический текст, начни с нового предложения.\n\n{crop_words(text, 28)}",
            "summary": f"Кратко перескажи этот текст своими словами.\n\n{text}",
            "paraphrase": f"Перефразируй этот фрагмент, существенно меняя синтаксис.\n\n{text}",
            "edit": f"Выполни лёгкую литературную правку текста. Не добавляй новых фактов и сохрани авторский смысл.\n\n{text}",
        }[mode]
        return "Ответь только сплошным текстом на русском языке, примерно 105 слов. Без заголовка, списка и комментариев.\n\n" + action
    action = {
        "rewrite": f"Rewrite the passage in fresh words while preserving its meaning.\n\n{text}",
        "title": f"Write an encyclopedia passage on the topic: {title}.",
        "continue": f"Continue the encyclopedia passage from the next sentence.\n\n{crop_words(text, 28)}",
        "summary": f"Summarize this passage in your own words.\n\n{text}",
        "paraphrase": f"Paraphrase this passage, substantially changing sentence structure.\n\n{text}",
        "edit": f"Lightly copyedit this passage. Preserve the author's meaning and add no facts.\n\n{text}",
    }[mode]
    return "Return only plain running text in English, roughly 105 words. No heading, list, or commentary.\n\n" + action


def acceptable(text, lang):
    words = text.split()
    cyr = sum("а" <= c <= "я" or c == "ё" for c in text.lower())
    latin = len(re.findall(r"[a-z]", text.lower()))
    letters = max(1, cyr + latin)
    ratio = (cyr if lang == "ru" else latin) / letters
    return len(words) >= 38 and len(set(words)) / len(words) >= .38 and ratio >= .76


def generate_one(server, row, mode):
    prompt = prompt_for(row, mode)
    for temperature, seed in ((0.65, 42), (0.85, 43), (0.45, 44)):
        result = server.chat(prompt, max_tokens=260, temperature=temperature, seed=seed,
                             top_p=.9, frequency_penalty=.12)
        text = clean(result["message"]["content"] or "")
        if acceptable(text, row["lang"]):
            return dict(text=text, prompt=prompt, seed=seed, temperature=temperature)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--generator", choices=GENERATORS, required=True)
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--parallel", type=int, default=6)
    args = parser.parse_args()
    idx = GENERATORS.index(args.generator)
    rows = [json.loads(line) for line in args.sources.read_text().splitlines()]
    server = Server(get_model(args.models, args.generator), args.port, args.parallel, args.out.with_suffix(".log"))
    try:
        def run(row):
            mode = MODES[(int(row["group_id"].split("-")[1]) + int(row["lang"] == "ru") + idx) % len(MODES)]
            gen = generate_one(server, row, mode)
            return dict(group_id=row["group_id"], lang=row["lang"], mode=mode, generator=args.generator,
                        generation=gen, accepted=bool(gen))

        with args.out.open("w", encoding="utf-8") as file, ThreadPoolExecutor(args.parallel) as pool:
            for row in pool.map(run, rows):
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
                file.flush()
    finally:
        server.close()


def corpus_id(source, generator):
    return hashlib.sha256(f"{source['group_id']}/{source['lang']}/{generator}".encode()).hexdigest()[:20]


if __name__ == "__main__":
    main()
