"""Course evaluation entry points; inference requires only NumPy and Pillow."""
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from model_definition import DigitCNN


def load_model(model_dir):
    return DigitCNN.load(model_dir)


def predict(model, image_dir, output_csv):
    files = sorted(path for path in Path(image_dir).iterdir()
                   if path.is_file() and path.suffix.lower() == '.png')
    with open(output_csv, 'w', newline='', encoding='utf-8') as out:
        writer = csv.writer(out)
        writer.writerow(['filename', 'predicted_label'])
        for start in range(0, len(files), 64):
            batch = files[start:start + 64]
            images = []
            for path in batch:
                with Image.open(path) as image:
                    images.append(np.asarray(image.convert('L')))
            labels = model.predict(np.stack(images))
            writer.writerows((path.name, int(label)) for path, label in zip(batch, labels))
