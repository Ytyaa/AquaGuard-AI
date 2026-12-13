"""Пакетная обработка папки: python run_batch.py data/examples --site demo --date 2026-12-13."""
import argparse
from pathlib import Path
import pandas as pd
from PIL import Image
from src.detector import load_model, detect, count_objects
from src.analytics import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--site', required=True)
    parser.add_argument('--date', required=True)
    parser.add_argument('--confidence', type=float, default=0.25)
    parser.add_argument('--output', type=Path, default=Path('results/run'))
    args = parser.parse_args()
    if not 0 < args.confidence <= 1:
        parser.error('confidence must be in (0, 1]')
    files = sorted(p for p in args.folder.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    if not files:
        parser.error('No images found')
    args.output.mkdir(parents=True, exist_ok=True)
    model = load_model()
    rows, objects = [], []
    for path in files:
        with Image.open(path) as image:
            detections, annotated = detect(model, image, args.confidence)
        trash, biota = count_objects(detections)
        row = dict(site=args.site, date=args.date, image=path.name, trash=trash, biota=biota)
        rows.append(row)
        objects.extend(dict(site=args.site, date=args.date, image=path.name, **obj) for obj in detections)
        annotated.save(args.output / f'{path.name}.annotated.png')
        print(path.name, 'trash:', trash, 'biota:', biota)
    pd.DataFrame(rows).to_csv(args.output / 'observations.csv', index=False)
    pd.DataFrame(objects, columns=['site','date','image','label','confidence','x1','y1','x2','y2']).to_csv(args.output / 'detections.csv', index=False)
    summarize(rows).to_csv(args.output / 'report.csv', index=False)

if __name__ == '__main__':
    main()
