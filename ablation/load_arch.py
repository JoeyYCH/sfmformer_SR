"""Load the architecture file named by the arch_file entry of a test configuration."""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def load_arch(opt):
    """Register the PFT class of opt['arch_file']. Without this entry, nothing is done."""
    if not opt.get('arch_file'):
        return
    import basicsr.archs  # noqa: F401  (registers SFMformer and sets up the package)
    name = 'basicsr.archs.pft_arch'
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, opt['arch_file']))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
