"""FLOPs, latency, and peak memory of Table 8 (one model and one scale per run).

SFMformer, from the root of this repository:
  python revision/benchmark_gpu.py --measure flops   --opt options/test/103_SFMformer_SRx4_finetune.yml
  python revision/benchmark_gpu.py --measure latency --opt options/test/103_SFMformer_SRx4_finetune.yml

PFT-light and the capacity-matched PFT-light: use the configurations in
ablation/options/test and revision/options/test.

Other methods: clone the official repository and give its folder and class name, e.g.
  python revision/benchmark_gpu.py --measure latency --root ../HiT-SR --model HiT_SRF \\
      --opt ../HiT-SR/options/Test/test_HiT_SRF_x4.yml
  python revision/benchmark_gpu.py --measure latency --root ../SwinIR --model SwinIR --scale 4

FLOPs are multiply-accumulate operations of one forward pass, counted by
torch.utils.flop_counter. The custom kernels that this counter cannot see (the sparse
products of PFA and the dynamic convolution of WMA/DMNet) are added analytically.
Latency is the median of 20 forward passes after 5 warm-up passes, in FP32, with GPU
synchronization before and after each pass. Peak memory is the maximum memory
allocated by PyTorch. The weights do not affect these measurements and are not loaded.
"""
import argparse
import contextlib
import importlib
import json
import os
import sys
import time
import types

import torch
import torchvision.transforms.functional as tvf
import yaml

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Modules that some of the other repositories import but do not need for a forward pass.
sys.modules.setdefault('torchvision.transforms.functional_tensor', tvf)
sys.modules.setdefault('pyiqa', types.ModuleType('pyiqa'))
try:
    import cupy
    if not hasattr(cupy.cuda, 'compile_with_cache'):
        cupy.cuda.compile_with_cache = lambda code, **k: cupy.RawModule(code=code)
except ImportError:
    pass

SWINIR_LIGHT = dict(in_chans=3, img_size=64, window_size=8, img_range=1., depths=[6] * 4, embed_dim=60,
                    num_heads=[6] * 4, mlp_ratio=2, upsampler='pixelshuffledirect', resi_connection='1conv')


def find_class(root, opt, name):
    if name == 'SwinIR':
        return importlib.import_module('models.network_swinir')
    if opt.get('arch_file'):
        sys.path.insert(0, os.path.join(HERE, 'ablation'))
        from load_arch import load_arch
        load_arch(opt)
        return sys.modules['basicsr.archs.pft_arch']
    importlib.import_module('basicsr.archs')
    for f in sorted(os.listdir(os.path.join(root, 'basicsr', 'archs'))):
        if f.endswith('_arch.py'):
            module = importlib.import_module('basicsr.archs.' + f[:-3])
            if hasattr(module, name):
                return module
    raise ValueError(f'{name} not found in {root}')


def count_custom_kernels(module, counter):
    """Add the operations of the custom CUDA kernels to counter[0]."""
    if hasattr(module, 'SMM_QmK'):
        qmk, amv = module.SMM_QmK.apply, module.SMM_AmV.apply

        def new_qmk(a, b, index):
            counter[0] += index.numel() * a.shape[2]
            return qmk(a, b, index)

        def new_amv(a, b, index):
            counter[0] += index.numel() * b.shape[2]
            return amv(a, b, index)

        module.SMM_QmK.apply, module.SMM_AmV.apply = staticmethod(new_qmk), staticmethod(new_amv)
    for name, m in list(sys.modules.items()):
        if name.endswith('idynamicdwconv_util') and hasattr(m, '_idynamic_cuda'):
            def wrap(f0):
                def f(x, weight, *args, **kwargs):
                    counter[0] += x.numel() * weight.size(2) * weight.size(3)
                    return f0(x, weight, *args, **kwargs)
                return f
            m._idynamic_cuda = wrap(m._idynamic_cuda)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--measure', choices=['flops', 'latency'], required=True)
    parser.add_argument('--opt', default=None, help='configuration file with a network_g section')
    parser.add_argument('--root', default=HERE, help='repository that contains the model')
    parser.add_argument('--model', default=None, help='class name (default: the type in network_g)')
    parser.add_argument('--scale', type=int, default=None)
    parser.add_argument('--height', type=int, default=720, help='output height')
    parser.add_argument('--width', type=int, default=1280, help='output width')
    args = parser.parse_args()

    root = os.path.abspath(args.root)
    sys.path.insert(0, root)
    opt = {}
    if args.opt:
        with open(args.opt, encoding='utf-8') as f:
            opt = yaml.safe_load(f)
    net_opt = dict(opt.get('network_g', {}))
    model = args.model or net_opt['type']
    net_opt.pop('type', None)
    if model == 'SwinIR':
        net_opt = dict(SWINIR_LIGHT)
    scale = args.scale or opt['scale']
    net_opt['upscale'] = scale

    module = find_class(root, opt, model)
    net = getattr(module, model)(**net_opt).cuda().eval()
    x = torch.rand(1, 3, args.height // scale, args.width // scale, device='cuda')
    result = dict(model=model, scale=scale, output=f'{args.width}x{args.height}',
                  params=sum(p.numel() for p in net.parameters()))
    # ATD does not run under no_grad in its public code.
    context = contextlib.nullcontext if model == 'ATD' else torch.no_grad

    if args.measure == 'flops':
        from torch.utils.flop_counter import FlopCounterMode
        custom = [0]
        count_custom_kernels(module, custom)
        with context(), FlopCounterMode(display=False) as counter:
            net(x)
        result['flops_G'] = round((counter.get_total_flops() / 2 + custom[0]) / 1e9, 2)
    else:
        torch.backends.cudnn.benchmark = False
        times = []
        with context():
            for _ in range(5):
                net(x)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            for _ in range(20):
                torch.cuda.synchronize()
                start = time.perf_counter()
                y = net(x)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - start)
                del y
        result.update(latency_ms_median=round(1000 * sorted(times)[len(times) // 2], 1),
                      peak_mem_MB=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                      gpu=torch.cuda.get_device_name(0))
    print(json.dumps(result))
