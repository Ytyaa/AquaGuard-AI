"""Скачивание открытых фотографий по именам файлов Wikimedia Commons."""
import hashlib
from pathlib import Path
from urllib.parse import quote
from io import BytesIO
import csv
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent


def main():
    folder = ROOT / 'data/examples'
    folder.mkdir(exist_ok=True)
    with (ROOT / 'data/sources.csv').open(encoding='utf-8', newline='') as file:
        sources = list(csv.DictReader(file))
    failures = 0
    for source in sources:
        name = source['commons_file'].replace(' ', '_')
        digest = hashlib.md5(name.encode()).hexdigest()
        url = f'https://upload.wikimedia.org/wikipedia/commons/{digest[0]}/{digest[:2]}/{quote(name)}'
        target = folder / source['filename']
        try:
            response = requests.get(url, timeout=40, headers={'User-Agent': 'AquaGuardAI-Education/1.0 (manual student dataset retrieval)'})
            response.raise_for_status()
            image = Image.open(BytesIO(response.content))
            image.convert('RGB').save(target, quality=95)
            print('OK:', target)
        except Exception as exc:
            failures += 1
            print(f'Не удалось скачать {name}: {exc}. Откройте {source["page"]} вручную.')
    if failures:
        raise SystemExit(1)

if __name__ == '__main__':
    main()
