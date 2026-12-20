"""Reproducible noise classification experiment on synthetic signals."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix, log_loss


def simulate(seed=42):
    rng = np.random.default_rng(seed)
    t = np.arange(100) / 25
    y = rng.integers(2, size=1200)
    freq = rng.uniform(.9, 2, (1200, 1))
    phase = rng.uniform(0, 6, (1200, 1))
    noise = rng.normal(size=(1200, 100))
    sigma = rng.uniform(.05, .45, (1200, 1)) + .32 * y[:, None]
    return np.sin(2 * np.pi * freq * t + phase) + noise * sigma, y


def train(out):
    out.mkdir(exist_ok=True, parents=True)
    signals, y = simulate()
    x = np.diff(signals, axis=1)
    model = MLPClassifier(hidden_layer_sizes=(32, 8), batch_size=32, random_state=42)
    history = []
    for epoch in range(1, 41):
        model.partial_fit(x[:840], y[:840], classes=[0, 1])
        losses = [log_loss(y[s], model.predict_proba(x[s]))
                  for s in (slice(840), slice(840, 1020))]
        history.append([epoch, *losses])
    with (out / 'history.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['epoch', 'train_loss', 'validation_loss'])
        writer.writerows(history)
    matrix = confusion_matrix(y[1020:], model.predict(x[1020:]))
    np.savetxt(out / 'confusion.csv', matrix, delimiter=',', fmt='%d')
    print(matrix, f'Accuracy {matrix.trace()/matrix.sum():.2%}')
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), layout='constrained')
    for k, color in enumerate(['#007970', '#bc5020']):
        axes[0].plot(np.arange(100)/25, signals[np.flatnonzero(y == k)[0]],
                     color=color, label=['Nhiễu thấp', 'Nhiễu cao'][k], alpha=.85)
        axes[1].plot(range(1, 41), np.array(history)[:, k+1],
                     color=color, label=['Huấn luyện', 'Xác thực'][k])
    axes[0].set(xlabel='Giây', ylabel='Biên độ', title='Tín hiệu mô phỏng')
    axes[1].set(xlabel='Epoch', ylabel='Log loss', title='Mạng MLP • 32 và 8 nút ẩn')
    for ax in axes:
        ax.legend()
        ax.grid(alpha=.15)
    fig.savefig(out / 'overview.png', dpi=150)


if __name__ == '__main__':
    train(Path('outputs'))
