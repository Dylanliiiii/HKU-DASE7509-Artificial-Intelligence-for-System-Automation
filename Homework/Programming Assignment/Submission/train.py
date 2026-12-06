"""Train both depths on a shared stratified split and test the validation winner."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np

from model_definition import DigitCNN, cross_entropy


MNIST_SHA256 = '731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1'
SEED = 7509


def stratified_split(labels):
    rng = np.random.default_rng(SEED)
    counts = np.bincount(labels, minlength=10)
    quotas = counts * (6000 / len(labels))
    sizes = np.floor(quotas).astype(int)
    remainder = 6000 - sizes.sum()
    sizes[np.argsort(-(quotas - sizes), kind='stable')[:remainder]] += 1
    train, valid = [], []
    for digit, size in enumerate(sizes):
        indices = rng.permutation(np.flatnonzero(labels == digit))
        valid.extend(indices[:size])
        train.extend(indices[size:])
    return np.asarray(train), np.asarray(valid)


def translate(images, rng):
    """Zero-filled integer translations up to two pixels, training only."""
    n = len(images)
    offsets = rng.integers(0, 5, size=(n, 2))
    grid = np.arange(28)
    rows = grid[None, :, None] + offsets[:, 0, None, None]
    cols = grid[None, None, :] + offsets[:, 1, None, None]
    padded = np.pad(images, ((0, 0), (2, 2), (2, 2)))
    return padded[np.arange(n)[:, None, None], rows, cols]


class Adam:
    def __init__(self, model):
        self.xp = model.xp
        self.first = {k: self.xp.zeros_like(p) for k, p in model.params.items()}
        self.second = {k: self.xp.zeros_like(p) for k, p in model.params.items()}
        self.step = 0

    def update(self, params, grads, lr):
        self.step += 1
        for key, gradient in grads.items():
            m, v = self.first[key], self.second[key]
            m *= 0.9
            m += 0.1 * gradient
            v *= 0.999
            v += 0.001 * gradient * gradient
            m_hat = m / (1 - 0.9 ** self.step)
            v_hat = v / (1 - 0.999 ** self.step)
            params[key] -= lr * m_hat / (self.xp.sqrt(v_hat) + 1e-8)


def evaluate(model, images, labels, batch_size):
    predictions = []
    total = 0.0
    for start in range(0, len(labels), batch_size):
        target = labels[start:start + batch_size]
        scores, _ = model.forward(images[start:start + batch_size])
        loss, _ = cross_entropy(scores, model.xp.asarray(target), model.xp)
        total += float(loss) * len(target)
        batch_pred = scores.argmax(axis=1)
        predictions.append(batch_pred if model.xp is np else model.xp.asnumpy(batch_pred))
    pred = np.concatenate(predictions)
    return total / len(labels), int((pred == labels).sum()), pred


def train_depth(depth, images, labels, training, validation, args, xp):
    model = DigitCNN(depth, seed=SEED, xp=xp)
    adam = Adam(model)
    rng = np.random.default_rng(SEED + 1)
    folder = args.runs / f'depth_{depth}'
    folder.mkdir(exist_ok=True, parents=True)
    valid_x, valid_y = images[validation], labels[validation]
    best = None
    start = time.perf_counter()
    with (folder / 'history.csv').open('w', newline='', encoding='utf-8') as log:
        fields = ['epoch', 'lr', 'train_loss', 'val_loss', 'val_correct', 'val_accuracy', 'seconds']
        writer = csv.DictWriter(log, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            lr = 0.00015 + 0.00085 * (1 + math.cos(math.pi * (epoch - 1) / max(1, args.epochs - 1))) / 2
            order = rng.permutation(training)
            total_loss = xp.zeros((), dtype=xp.float64)
            for pos in range(0, len(order), args.batch_size):
                ix = order[pos:pos + args.batch_size]
                batch = translate(images[ix], rng)
                loss, grads = model.gradients(batch, xp.asarray(labels[ix]))
                adam.update(model.params, grads, lr)
                total_loss += loss * len(ix)
            val_loss, correct, _ = evaluate(model, valid_x, valid_y, args.batch_size)
            row = dict(epoch=epoch, lr=lr, train_loss=float(total_loss) / len(order),
                       val_loss=val_loss, val_correct=correct, val_accuracy=correct / len(valid_y),
                       seconds=time.perf_counter() - start)
            if best is None or (correct, -val_loss) > (best['val_correct'], -best['val_loss']):
                model.save(folder)
                best = row
            writer.writerow(row)
            log.flush()
            print(f"Depth {depth} epoch {epoch}/{args.epochs}  train CE {row['train_loss']:.4f}"
                  f"  val CE {val_loss:.4f}  val {correct}/{len(valid_y)}"
                  f"  elapsed {row['seconds']:.1f}s", flush=True)
    return dict(depth=depth, best=best, seconds=time.perf_counter() - start,
                parameters=sum(p.size for p in model.params.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='Official MNIST mnist.npz archive')
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    parser.add_argument('--model-dir', type=Path, default=Path('model'))
    parser.add_argument('--depths', type=int, choices=[2, 3], nargs='+', default=[2, 3])
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--device', choices=['cpu', 'gpu'], default='cpu')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error('epochs and batch size must be positive')
    with args.data.open('rb') as source:
        if hashlib.file_digest(source, 'sha256').hexdigest() != MNIST_SHA256:
            raise ValueError('Expected the official MNIST archive used by the course')
    if args.device == 'gpu':
        import cupy as xp
    else:
        xp = np
    with np.load(args.data, allow_pickle=False) as dataset:
        images, labels = dataset['x_train'], dataset['y_train']
        training, validation = stratified_split(labels)
        runs = [train_depth(d, images, labels, training, validation, args, xp)
                for d in args.depths]
        winner = max(runs, key=lambda r: (r['best']['val_correct'], -r['best']['val_loss'], -r['depth']))
        args.model_dir.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(args.runs / f"depth_{winner['depth']}" / 'digits.npz', args.model_dir / 'digits.npz')
        # Test labels enter the workflow only after checkpoint and depth selection.
        test_y = dataset['y_test']
        test_loss, correct, pred = evaluate(DigitCNN.load(args.model_dir, xp), dataset['x_test'],
                                            test_y, args.batch_size)
    with (args.runs / 'public_predictions.csv').open('w', newline='', encoding='utf-8') as out:
        writer = csv.writer(out)
        writer.writerow(['filename', 'true_label', 'predicted_label'])
        writer.writerows((f'image_{i:05d}.png', int(y), int(p)) for i, (y, p) in enumerate(zip(test_y, pred)))
    summary = dict(seed=SEED, epochs=args.epochs, batch_size=args.batch_size, device=args.device,
                   runs=runs, selected_depth=winner['depth'], test_correct=correct,
                   test_n=len(test_y), test_accuracy=correct / len(test_y), test_loss=test_loss)
    (args.runs / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
