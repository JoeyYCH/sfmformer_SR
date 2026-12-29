"""Selection-set diagnostic and index-exchange control (Table 7 of the paper).

The script compares the retrained PFT-light and the variant with DFE only at the
same scale. No retraining is needed. For every test image it reports
  1. the overlap between the key sets retained by the two models in each layer,
  2. the fraction of the retained keys and of the candidate keys that lie in
     high-gradient regions (the 20% of the LR pixels with the largest Sobel
     gradient magnitude of the luminance),
  3. the PSNR and SSIM when each model uses the indices selected by the other
     model, or k random keys from its candidates.

Run it from the root of this repository after the installation steps of the
README (the custom CUDA operator `smm_cuda` is required):

  python revision/selection_diagnostic.py --scale 4 \\
      --base_ckpt experiments/pretrained_models/ablation_baseline_PFT-light_retrained_x4.pth \\
      --dfe_ckpt experiments/pretrained_models/ablation_DFE_only_x4.pth

The rows of Table 7 are printed at the end. The per-image and per-layer values
are saved as CSV files in --out_dir.
"""
import argparse
import csv
import glob
import importlib.util
import os
import re
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import basicsr.utils.registry as registry  # noqa: E402

# Both architecture files define a class named PFT, so registration is disabled here.
registry.ARCH_REGISTRY.register = lambda *args, **kwargs: (lambda cls: cls)

from basicsr.metrics.psnr_ssim import calculate_psnr, calculate_ssim  # noqa: E402
from basicsr.utils.img_util import img2tensor, tensor2img  # noqa: E402

# Same network settings as the training configurations of the two models.
NETWORK = dict(
    in_chans=3, img_size=64, embed_dim=52, depths=[2, 4, 6, 6, 6], num_heads=4,
    num_topk=[1024] * 2 + [256] * 4 + [128] * 6 + [64] * 6 + [32] * 6,
    window_size=32, convffn_kernel_size=7, img_range=1., mlp_ratio=1,
    upsampler='pixelshuffledirect', resi_connection='1conv', use_checkpoint=False)


class State:
    """What the patched top-k operator and attention layers do in the current pass."""
    mode = 'own'         # 'own': normal top-k, 'force': use donor indices, 'random': random keys
    record = None        # list that receives the indices returned by every top-k call
    donor = None         # indices used in the 'force' mode
    call = 0             # counter of the top-k calls
    layer = 0            # counter of the sparse layers
    stats = None         # per-layer statistics
    masks = None         # high-gradient masks of the regular and the shifted windows
    compare = None       # key sets of the other model
    window_sets = None   # list that receives the retained keys as positions in the window


class TorchProxy:
    """Forwards everything to torch except topk, which follows State.mode."""

    def __getattr__(self, name):
        return getattr(torch, name)

    def topk(self, x, k, dim=-1, largest=True, sorted=True):
        if State.mode == 'force':
            idx = State.donor[State.call].to(x.device).long()
            State.call += 1
            return torch.gather(x, -1, idx), idx
        if State.mode == 'random':
            idx = torch.rand_like(x).topk(k, dim=-1).indices
            return torch.gather(x, -1, idx), idx
        values, idx = torch.topk(x, k, dim=dim, largest=largest, sorted=sorted)
        if State.record is not None:
            State.record.append(idx.to(torch.int16).cpu())
        return values, idx


def load_arch(filename, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, 'ablation', 'archs', filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.torch = TorchProxy()
    patch_attention(module.WindowAttention)
    return module


def patch_attention(cls):
    original = cls.forward

    def forward(self, qkvp, pfa_values, pfa_indices, rpi, mask=None, shift=0):
        out = original(self, qkvp, pfa_values, pfa_indices, rpi, mask=mask, shift=shift)
        if State.stats is None:
            return out
        kept = out[2][shift]
        if kept is None:  # the first block keeps all the keys
            return out
        layer = State.layer
        State.layer += 1
        high = State.masks[shift]
        b, heads, n, k = kept.shape
        size = high.shape[-1]
        selected = high[:, None, None, :].expand(b, heads, n, size).gather(-1, kept.long())
        st = State.stats.setdefault(layer, dict(k=k, high_kept=0., high_all=0., overlap=0.))
        st['high_kept'] = selected.float().mean().item()
        st['high_all'] = high.float().mean().item()
        if State.compare is not None:
            other = torch.zeros(b, heads, n, size, dtype=torch.bool, device=kept.device)
            other.scatter_(-1, State.compare[layer].to(kept.device).long(), True)
            st['overlap'] = other.gather(-1, kept.long()).float().mean().item()
        if State.window_sets is not None:
            State.window_sets.append(kept.to(torch.int16).cpu())
        return out

    cls.forward = forward


def build(module, checkpoint, scale, device):
    net = module.PFT(upscale=scale, **NETWORK)
    net.load_state_dict(torch.load(checkpoint, map_location='cpu')['params_ema'], strict=True)
    return net.to(device).eval()


def high_gradient_masks(lq, window_size, window_partition, fraction=0.2):
    """High-gradient masks, padded and partitioned in the same way as the attention windows."""
    h0, w0 = lq.shape[-2:]
    h = ((h0 + window_size - 1) // window_size) * window_size
    w = ((w0 + window_size - 1) // window_size) * window_size
    x = torch.cat([lq, torch.flip(lq, [2])], 2)[:, :, :h, :]
    x = torch.cat([x, torch.flip(x, [3])], 3)[:, :, :, :w]
    y = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    kernel = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=y.dtype, device=y.device).view(1, 1, 3, 3)
    gx = F.conv2d(y, kernel, padding=1)
    gy = F.conv2d(y, kernel.transpose(2, 3), padding=1)
    magnitude = (gx**2 + gy**2).sqrt()[0, 0]
    threshold = torch.quantile(magnitude[:h0, :w0].flatten().float(), 1 - fraction)
    mask = (magnitude >= threshold).float().view(1, h, w, 1)
    masks = []
    for shift in (0, window_size // 2):
        m = torch.roll(mask, shifts=(-shift, -shift), dims=(1, 2)) if shift else mask
        masks.append(window_partition(m, window_size).view(-1, window_size * window_size) > 0.5)
    return masks


def image_pairs(root, dataset, scale):
    def key(path):
        return re.sub(r'_?x\d$', '', os.path.splitext(os.path.basename(path))[0])

    hr = sorted(glob.glob(os.path.join(root, 'HR', dataset, f'x{scale}', '*.png')))
    lr = {key(p): p for p in glob.glob(os.path.join(root, 'LR', 'LRBI', dataset, f'x{scale}', '*.png'))}
    return [(key(p), p, lr[key(p)]) for p in hr if key(p) in lr]


def forward(net, x, mode, donor=None, seed=None):
    State.mode, State.donor, State.call, State.layer = mode, donor, 0, 0
    if seed is not None:
        torch.manual_seed(seed)
    with torch.no_grad():
        out = net(x)
    State.mode = 'own'
    return out


def diagnose(base, dfe, x, window_partition):
    State.masks = high_gradient_masks(x, base.window_size, window_partition)
    outputs = {}
    # each model with its own selection
    State.record, State.stats, State.compare, State.window_sets = [], {}, None, []
    outputs['base_own'] = forward(base, x, 'own')
    base_idx, base_sets, base_stats = State.record, State.window_sets, State.stats
    State.record, State.stats, State.compare, State.window_sets = [], {}, base_sets, None
    outputs['dfe_own'] = forward(dfe, x, 'own')
    dfe_idx, dfe_stats = State.record, State.stats
    State.record = State.stats = State.compare = None
    # exchanged indices
    outputs['dfe_with_base_idx'] = forward(dfe, x, 'force', donor=base_idx)
    outputs['base_with_dfe_idx'] = forward(base, x, 'force', donor=dfe_idx)
    # random indices
    outputs['dfe_random_idx'] = forward(dfe, x, 'random', seed=0)
    outputs['base_random_idx'] = forward(base, x, 'random', seed=0)
    return outputs, base_stats, dfe_stats


def write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(image_rows, layer_rows, scale):
    print(f'\nTable 7, x{scale} (overlap and high-gradient keys in %, PSNR changes in dB)')
    print('dataset | images | overlap (min-max over layers) | candidates | baseline | with DFE | '
          'exchanged: with DFE, baseline | random: with DFE, baseline')
    for ds in dict.fromkeys(r['dataset'] for r in image_rows):
        images = [r for r in image_rows if r['dataset'] == ds]
        layers = [r for r in layer_rows if r['dataset'] == ds]
        per_layer = [100 * np.mean([r['overlap'] for r in layers if r['layer'] == i])
                     for i in sorted({r['layer'] for r in layers})]

        def share(k):
            return 100 * np.mean([r[k] for r in layers])

        def change(a, b):
            return np.mean([r[a + '_psnr'] - r[b + '_psnr'] for r in images])

        print(f'{ds} | {len(images)} | {np.mean(per_layer):.1f} ({min(per_layer):.1f}-{max(per_layer):.1f}) | '
              f'{share("high_candidates"):.1f} | {share("high_base"):.1f} | {share("high_dfe"):.1f} | '
              f'{change("dfe_with_base_idx", "dfe_own"):+.3f}, {change("base_with_dfe_idx", "base_own"):+.3f} | '
              f'{change("dfe_random_idx", "dfe_own"):+.3f}, {change("base_random_idx", "base_own"):+.3f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scale', type=int, required=True, choices=[2, 3, 4])
    parser.add_argument('--base_ckpt', required=True, help='retrained PFT-light checkpoint')
    parser.add_argument('--dfe_ckpt', required=True, help='DFE-only checkpoint')
    parser.add_argument('--data_root', default='datasets/TestDataSR')
    parser.add_argument('--datasets', nargs='+', default=['Set5', 'Set14', 'B100', 'Urban100', 'Manga109'])
    parser.add_argument('--out_dir', default='results/selection_diagnostic')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    base_arch = load_arch('pft_arch_baseline.py', 'pft_arch_baseline')
    dfe_arch = load_arch('pft_arch_dfe.py', 'pft_arch_dfe')
    base = build(base_arch, args.base_ckpt, args.scale, args.device)
    dfe = build(dfe_arch, args.dfe_ckpt, args.scale, args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    s = args.scale
    image_rows, layer_rows = [], []
    for ds in args.datasets:
        pairs = image_pairs(args.data_root, ds, s)
        if not pairs:
            raise FileNotFoundError(f'no x{s} image pairs of {ds} under {args.data_root}')
        for name, hr_path, lr_path in pairs:
            lq = cv2.imread(lr_path).astype(np.float32) / 255.
            gt = cv2.imread(hr_path).astype(np.float32) / 255.
            gt = gt[:lq.shape[0] * s, :lq.shape[1] * s]
            x = img2tensor(lq, bgr2rgb=True, float32=True).unsqueeze(0).to(args.device)
            target = tensor2img([img2tensor(gt, bgr2rgb=True, float32=True)])
            outputs, base_stats, dfe_stats = diagnose(base, dfe, x, base_arch.window_partition)
            row = dict(dataset=ds, image=name)
            for key, out in outputs.items():
                sr = tensor2img([out.cpu()])
                row[key + '_psnr'] = calculate_psnr(sr, target, s, test_y_channel=True)
                row[key + '_ssim'] = calculate_ssim(sr, target, s, test_y_channel=True)
            image_rows.append(row)
            for i in sorted(dfe_stats):
                a, b = base_stats[i], dfe_stats[i]
                layer_rows.append(dict(
                    dataset=ds, image=name, layer=i, k=a['k'], high_candidates=a['high_all'],
                    high_base=a['high_kept'], high_dfe=b['high_kept'], overlap=b['overlap']))
        print(ds, 'done', flush=True)
        write_csv(os.path.join(args.out_dir, f'images_x{s}.csv'), image_rows)
        write_csv(os.path.join(args.out_dir, f'layers_x{s}.csv'), layer_rows)
    summarize(image_rows, layer_rows, s)


if __name__ == '__main__':
    main()
