from pathlib import Path
import numpy as np


def convolution(x, kernel, bias, xp):
    batch, height, width, channels = x.shape
    padded = xp.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    patches = xp.stack([padded[:, row:row + height, col:col + width, :] for row in range(3) for col in range(3)], axis=3
    ).reshape(batch * height * width, 9 * channels)
    scores = patches @ kernel + bias
    return scores.reshape(batch, height, width, -1), patches


def convolution_backward(dout, patches, kernel, need_input, xp):
    batch, height, width, filters = dout.shape
    delta = dout.reshape(-1, filters)
    dkernel = patches.T @ delta
    dbias = delta.sum(axis=0)
    if not need_input:
        return None, dkernel, dbias
    channels = kernel.shape[0] // 9
    dpatches = (delta @ kernel.T).reshape(batch, height, width, 9, channels)
    padded = xp.zeros((batch, height + 2, width + 2, channels), dtype=delta.dtype)
    for row in range(3):
        for col in range(3):
            padded[:, row:row + height, col:col + width, :] += dpatches[:, :, :, 3 * row + col]
    return padded[:, 1:-1, 1:-1, :], dkernel, dbias


def max_pool(x, training, xp):
    batch, height, width, channels = x.shape
    blocks = x.reshape(batch, height // 2, 2, width // 2, 2, channels)
    blocks = blocks.transpose(0, 1, 3, 5, 2, 4).reshape(batch, height // 2, width // 2, channels, 4)
    winners = blocks.argmax(axis=-1).astype(xp.uint8) if training else None
    return blocks.max(axis=-1), winners


def pool_backward(delta, winners, xp):
    n, h, w, c = delta.shape
    expanded = xp.empty((n, 2 * h, 2 * w, c), dtype=delta.dtype)
    for i in range(2):
        for j in range(2):
            expanded[:, i::2, j::2, :] = delta * (winners == 2 * i + j)
    return expanded


def cross_entropy(scores, labels, xp):
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp_scores = xp.exp(shifted)
    totals = exp_scores.sum(axis=1, keepdims=True)
    rows = xp.arange(len(labels))
    loss = (xp.log(totals[:, 0]) - shifted[rows, labels]).mean()
    gradient = exp_scores / totals
    gradient[rows, labels] -= 1
    gradient /= len(labels)
    return loss, gradient


class DigitCNN:
    def __init__(self, depth=2, seed=7509, xp=np):
        if depth not in (2, 3):
            raise ValueError("depth must be 2 or 3")
        self.depth = depth
        self.xp = xp
        self.scale = 255.0
        self.params = {}
        rng = np.random.default_rng(seed)
        # Generate shared layers first so both experiments start them identically.
        layers = [('conv1', 9, 16), ('conv2', 9 * 16, 32), ('head', 7 * 7 * 32, 10)]
        if depth == 3:
            layers.append(('conv3', 9 * 32, 32))
        for name, fan_in, fan_out in layers:
            weights = rng.standard_normal((fan_in, fan_out)) * np.sqrt(2 / fan_in)
            self.params[name + '_w'] = xp.asarray(weights, dtype=xp.float32)
            self.params[name + '_b'] = xp.zeros(fan_out, dtype=xp.float32)

    def forward(self, images, training=False):
        xp = self.xp
        if images.ndim != 3 or images.shape[1:] != (28, 28):
            raise ValueError("Expected a batch of 28x28 grayscale images")
        x = xp.asarray(images, dtype=xp.float32)[:, :, :, None] / self.scale
        cache = []
        for layer in range(1, self.depth + 1):
            name = f'conv{layer}'
            z, patches = convolution(x, self.params[name + '_w'], self.params[name + '_b'], xp)
            x = xp.maximum(z, 0)
            winners = None
            if layer <= 2:
                x, winners = max_pool(x, training, xp)
            if training:
                cache.append((patches, z > 0, winners))
        flat = x.reshape(len(images), -1)
        scores = flat @ self.params['head_w'] + self.params['head_b']
        return scores, (cache, flat, x.shape)

    def gradients(self, images, labels):
        scores, (cache, flat, feature_shape) = self.forward(images, training=True)
        loss, delta = cross_entropy(scores, labels, self.xp)
        grads = {'head_w': flat.T @ delta, 'head_b': delta.sum(axis=0)}
        delta = (delta @ self.params['head_w'].T).reshape(feature_shape)
        for layer in range(self.depth, 0, -1):
            patches, active, winners = cache[layer - 1]
            if winners is not None:
                delta = pool_backward(delta, winners, self.xp)
            delta = delta * active
            name = f'conv{layer}'
            delta, grads[name + '_w'], grads[name + '_b'] = convolution_backward(
                delta, patches, self.params[name + '_w'], layer > 1, self.xp
            )
        return loss, grads

    def predict(self, images):
        return self.forward(images)[0].argmax(axis=1)

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(exist_ok=True, parents=True)
        arrays = {k: v if self.xp is np else self.xp.asnumpy(v) for k, v in self.params.items()}
        np.savez_compressed(folder / 'digits.npz', depth=self.depth, scale=self.scale, **arrays)

    @classmethod
    def load(cls, folder, xp=np):
        with np.load(Path(folder) / 'digits.npz', allow_pickle=False) as saved:
            model = cls(int(saved['depth']), xp=xp)
            model.scale = float(saved['scale'])
            for key, parameter in model.params.items():
                if saved[key].shape != parameter.shape:
                    raise ValueError(f"Unexpected shape for {key}")
                model.params[key] = xp.asarray(saved[key])
        return model
