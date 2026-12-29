"""Save the PSNR and SSIM of every test image (input of revision/bootstrap_ci.py).

  python revision/evaluate_per_image.py -opt ablation/options/test/ablation_DFE_only_x4.yml \\
      --out revision/per_image/DFE_only_x4.csv

Any configuration in options/test, ablation/options/test, or revision/options/test
can be used. The tiled test, the border crop, and the Y channel are those of basicsr/test.py.
"""
import argparse
import csv
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'ablation'))
from load_arch import load_arch  # noqa: E402

FOLDER = {'BSD100': 'B100'}  # folder name used in the CSV files

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-opt', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    with open(args.opt, encoding='utf-8') as f:
        opt = yaml.safe_load(f)
    load_arch(opt)
    from basicsr.archs import build_network
    from basicsr.data import build_dataset
    from basicsr.metrics.psnr_ssim import calculate_psnr, calculate_ssim
    from basicsr.models.sfmformer_model import SFMformerModel
    from basicsr.utils import tensor2img

    net = build_network(opt['network_g'])
    state = torch.load(opt['path']['pretrain_network_g'], map_location='cpu')[opt['path']['param_key_g']]
    net.load_state_dict(state, strict=True)
    net = net.cuda().eval()

    rows, scale = [], opt['scale']
    for _, d in sorted(opt['datasets'].items()):
        for item in build_dataset(dict(d, phase='test', scale=scale)):
            runner = SimpleNamespace(lq=item['lq'].unsqueeze(0).cuda(), opt={'scale': scale}, net_g_ema=net)
            with torch.no_grad():
                SFMformerModel.test(runner)
            sr, gt = tensor2img([runner.output.cpu()]), tensor2img([item['gt']])
            rows.append(dict(
                dataset=FOLDER.get(d['name'], d['name']),
                image=os.path.splitext(os.path.basename(item['gt_path']))[0],
                psnr=calculate_psnr(sr, gt, scale, test_y_channel=True),
                ssim=calculate_ssim(sr, gt, scale, test_y_channel=True)))
        last = [r for r in rows if r['dataset'] == FOLDER.get(d['name'], d['name'])]
        print(d['name'], len(last), '%.4f' % np.mean([r['psnr'] for r in last]), '%.4f' % np.mean([r['ssim'] for r in last]))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['dataset', 'image', 'psnr', 'ssim'])
        writer.writeheader()
        writer.writerows(rows)
