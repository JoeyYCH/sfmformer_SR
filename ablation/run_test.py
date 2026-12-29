"""Test an ablation variant, the capacity-matched PFT-light, or a seed repetition.

  python ablation/run_test.py -opt ablation/options/test/ablation_DFE_only_x4.yml

This is basicsr/test.py with one extra step: the architecture file named by the
arch_file entry of the configuration is loaded first.
"""
import argparse

import yaml

from load_arch import ROOT, load_arch

if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('-opt', required=True)
    args, _ = parser.parse_known_args()
    with open(args.opt, encoding='utf-8') as f:
        load_arch(yaml.safe_load(f))
    from basicsr.test import test_pipeline
    test_pipeline(ROOT)
