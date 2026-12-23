"""Draw assets/multiplications_vs_accuracy.png.

Multiplications per 640 x 640 image are counted from the models: every convolution with FP16 weights, and only layers
0 and 24 with FloatSD4 weights. Accuracy is from the 2022 report. Run it from the root: python docs/plot_multiplications.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.yolo import Model  # noqa: E402

SIZES = 'nsmlx'
KEPT = ('0', '24')  # layers in full precision


def multiplications(size):
    """Weight-activation products of one image: all of them, and those in the kept layers."""
    model, count = Model(ROOT / f'models/yolov5{size}.yaml').eval(), {}
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Conv2d):
            m.register_forward_hook(lambda m, x, y, name=name: count.update(
                {name: count.get(name, 0) + y.shape[2] * y.shape[3] * m.weight.numel()}))
    with torch.no_grad():
        model(torch.zeros(1, 3, 64, 64))  # every output is 100 times larger for a 640 x 640 image
    return 100 * sum(count.values()), 100 * sum(n for name, n in count.items() if name.split('.')[1] in KEPT)


counts = {size: multiplications(size) for size in SIZES}
for size, (every, kept) in counts.items():
    print(f'yolov5{size}: {every / 1e9:.2f} billion, {kept / 1e9:.2f} billion with FloatSD4 ({1 - kept / every:.1%} fewer)')

SERIES = {  # name: colour, marker, billions of multiplications, mAP@.5
    'FP16 weights': ('#257de0', 'o', [counts[s][0] / 1e9 for s in SIZES], (0.451, 0.561, 0.635, 0.668, 0.683)),
    'FloatSD4 weights (4 bits)': ('#f47230', 's', [counts[s][1] / 1e9 for s in SIZES], (0.276, 0.449, 0.568, 0.626, 0.649))}

plt.rcParams.update({'font.family': ['Helvetica', 'Arial', 'DejaVu Sans'], 'font.size': 11,
                     'text.color': '#191919', 'axes.labelcolor': '#666666',
                     'xtick.color': '#666666', 'ytick.color': '#666666'})
fig, ax = plt.subplots(figsize=(8, 4.4), dpi=200)
for name, (colour, marker, billions, accuracy) in SERIES.items():
    ax.plot(billions, accuracy, color=colour, marker=marker, lw=2, ms=9, mec='white', mew=1.5, label=name)
    below = marker == 'o'
    for size, x, y in zip(SIZES, billions, accuracy):
        ax.annotate(size, (x, y), (8, -14) if below else (-8, 8), textcoords='offset points',
                    ha='left' if below else 'right')
(x4, y4), (x16, y16) = [(b[i], a[i]) for i, (_, _, b, a) in zip((2, 1), reversed(list(SERIES.values())))]
ax.annotate('', (x4 * 1.13, y4), (x16 * 0.89, y16), arrowprops={'arrowstyle': '->', 'color': '#666666', 'lw': 1.2})
ax.text((x4 * x16) ** 0.5, 0.578, f'same accuracy,\n{x16 / x4:.1f}× fewer multiplications', ha='center', va='bottom')
ax.set_xscale('log')
ax.set_xticks([0.3, 1, 3, 10, 30, 100], ['0.3', '1', '3', '10', '30', '100'])
ax.minorticks_off()
ax.set(xlim=(0.25, 150), ylim=(0.2, 0.72), xlabel='Convolution multiplications per image (billions, log scale)', ylabel='mAP@.5 on COCO')
ax.grid(axis='y', color='#e6e6e6', lw=0.8)
ax.set_axisbelow(True)
ax.spines[['top', 'right', 'left']].set_visible(False)
ax.tick_params(length=0)
ax.legend(loc='lower right', frameon=False)
fig.tight_layout()
fig.savefig(ROOT / 'assets/multiplications_vs_accuracy.png')
