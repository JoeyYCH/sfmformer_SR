"""Gains and 95% bootstrap confidence intervals of Table 4.

  python revision/bootstrap_ci.py

The input is the per-image PSNR in revision/per_image (written by
revision/evaluate_per_image.py). The test images of each dataset are resampled
10,000 times, with the same resampled images for all four models. No GPU is needed.
"""
import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS = ['Set5', 'Set14', 'B100', 'Urban100', 'Manga109']
MODELS = ['baseline', 'DFE_only', 'WMA_only', 'SFMformer']
RESAMPLES = 10000


def load(model, scale):
    with open(os.path.join(HERE, 'per_image', f'{model}_x{scale}.csv'), encoding='utf-8') as f:
        return {(r['dataset'], r['image']): float(r['psnr']) for r in csv.DictReader(f)}


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    rows = []
    for scale in (2, 3, 4):
        psnr = [load(m, scale) for m in MODELS]
        for ds in DATASETS:
            keys = sorted(k for k in psnr[0] if k[0] == ds)
            base, dfe, wma, full = np.array([[p[k] for k in keys] for p in psnr])
            terms = {'d_dfe': dfe - base, 'd_wma': wma - base, 'd_both': full - base,
                     'eps': full - dfe - wma + base}
            idx = rng.integers(0, len(keys), (RESAMPLES, len(keys)))
            for term, v in terms.items():
                lo, hi = np.percentile(v[idx].mean(1), [2.5, 97.5])
                rows.append(dict(scale=scale, dataset=ds, n=len(keys), term=term, mean=v.mean(), ci_lo=lo, ci_hi=hi))
                print(f'x{scale} {ds:9s} {term:7s} {v.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]')
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    with open(os.path.join(HERE, 'results', 'table4_bootstrap.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
