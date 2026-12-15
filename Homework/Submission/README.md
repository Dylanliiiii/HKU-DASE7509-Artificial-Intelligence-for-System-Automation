# DASE 7509 · MNIST handwritten digit recognition

The selected model is a three-convolution CNN with 16, 32 and 32 filters, two pooling stages and a ten-class linear head. The saved checkpoint is epoch 12. It classified 5,944 of 6,000 validation images and 9,920 of 10,000 public test images correctly.

## Load the saved model and predict

Run the commands below from the extracted `Submission` directory. On Windows, open **Anaconda Prompt** from the Start menu. The tested base environment uses Python 3.13.9, NumPy 2.3.5 and Pillow 12.0.0. These are the only packages needed for inference. If using a fresh Python environment, install them with `python -m pip install numpy==2.3.5 Pillow==12.0.0`.

Point the command at a directory containing 28 × 28 grayscale PNG images with light foreground strokes. Replace `path/to/images` with that directory. The parent of the output CSV must exist.

```shell
python -c "from submission import load_model, predict; predict(load_model('model'), 'path/to/images', 'predictions.csv')"
```

The program scans PNG files directly inside the supplied directory, sorts their names and writes one row per file under `filename,predicted_label`. The model archive stores the weights, biases, convolution count and input divisor. CPU inference runs entirely offline.

## Reproduce the comparison

Use the 11.5 MB Keras MNIST archive identified in the course data-preparation script. Download it once into the current folder, or supply the path to an existing copy. The training program checks the SHA-256 digest before loading it.

```shell
python -c "from urllib.request import urlretrieve; urlretrieve('https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz', 'mnist.npz')"
python train.py --data mnist.npz --runs runs --model-dir reproduced_model --device cpu
```

To reproduce the recorded GPU runs, use the same command with `--device gpu`. Training used Windows 11, Python 3.13.9, NumPy 2.3.5, CuPy 14.2.0 (`cupy-cuda13x`), CUDA component wheels from `cuda-toolkit==13.5.0`, NVIDIA driver 621.14, an RTX 5090 and a Ryzen 9 9950X3D CPU. To install the optional array backend in a separate environment with a compatible NVIDIA driver:

```shell
python -m pip install "cupy-cuda13x[ctk]==14.2.0" "cuda-toolkit==13.5.0"
```

NumPy and CuPy perform array arithmetic. The project implements its own convolution, pooling, activations, gradients, prediction and Adam updates. Floating-point results and timings can vary across devices.

The default run trains depths 2 and 3 for 12 epochs each with mini-batches of 128. It uses a stratified 54,000/6,000 train/validation split and initialization seed 7509. Seed 7510 controls the identical mini-batch order and translations in both experiments. Selection uses the highest validation accuracy, breaking ties by lower validation cross-entropy, then smaller depth. The trainer evaluates the winner on the public test set after selection. To train just the baseline, add `--depths 2` and use a separate output directory.

Each run writes its epoch history and best checkpoint in `runs/depth_2/` or `runs/depth_3/`. The two-depth command also writes `runs/summary.json`, `runs/public_predictions.csv` (labels and predictions for analysis), and `reproduced_model/digits.npz`. The course interface in `submission.py` produces the required two-column CSV.

## Files

- `model_definition.py` implements both CNN variants and model serialization.
- `train.py` creates the split, applies training-only augmentation, trains, selects and evaluates.
- `submission.py` exposes the two evaluation functions.
- `model/digits.npz` contains the selected three-layer checkpoint.
- `Report.pdf` documents the experiment and lists references and assistance used.
