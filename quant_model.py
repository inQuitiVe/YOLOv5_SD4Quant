"""Steps that the FloatSD4 scripts share: insert the activation quantizers, load weights, count bits."""

import numpy as np

from autoSD.nn import Quantizer, auto_insert
from floatsd4 import best_offset, is_sd4


def insert_quantizers(model, black_list=(), fp16=True):
    """Put FP8 quantizers around each convolution: 4 exponent and 3 mantissa bits for activations,
    5 and 2 for gradients. Layers in black_list are left as they are. fp16 needs a GPU."""
    return auto_insert(model,
                       act_quant_level=1,
                       fp16_training=fp16,
                       keep_bn_fp32=True,
                       act_forward_offset=12,
                       act_forward_structure=[4, 3],
                       act_forward_rounding='fp',
                       act_backward_offset=24,
                       act_backward_structure=[5, 2],
                       act_backward_rounding='fp',
                       placement='inout',
                       exclude='no',
                       verbose=False,
                       black_list=list(black_list))


def _plain(name):
    # Multi-GPU training puts 'module.' before every name, and the DetectMultiBackend of trainQPT.py 'model.'
    name = name.removeprefix('module.')
    return name[6:] if name.startswith('model.model.') else name


def in_black_list(name, black_list):
    """True if the layer number in a name such as 'model.24.m.0' is in black_list."""
    return _plain(name).split('.')[1:2] in [[str(x)] for x in black_list]


def activation_offsets(model):
    """Exponent offset of each input quantizer. Calibration changes them, and state_dict() omits them."""
    return {_plain(name): m.forward_fp_offset for name, m in model.named_modules()
            if isinstance(m, Quantizer) and m.level == 'input'}


def load_quantized(model, ckpt):
    """Load a checkpoint of trainQPT.py or trainQAT.py; a name that does not match is an error."""
    state = {_plain(k): v.float() for k, v in ckpt['model'].items()}
    names = {_plain(k): k for k in model.state_dict()}
    assert state.keys() == names.keys(), f'names differ: {sorted(state.keys() ^ names.keys())[:4]}'
    model.load_state_dict({names[k]: v for k, v in state.items()})
    offsets = ckpt.get('activation_offsets', {})
    for name, m in model.named_modules():
        if _plain(name) in offsets:
            m.reconfigure(forward_fp_offset=offsets[_plain(name)])
    return model


def start_from_ptq(optimizer, model, black_list):
    """Make the optimizer keep the weights of trainQPT.py: the offset of each layer, and full
    precision for the layers in black_list. Its own fixed offset would clip them."""
    kept = {id(p) for name, p in model.named_parameters() if in_black_list(name, black_list)}
    for group in optimizer.param_groups:
        for i, p in enumerate(group['params']):
            if group['quant'][i]:
                master = group['sd_master_copy'][i]
                if id(p) in kept:
                    group['quant'][i] = False
                    p.data.copy_(master)
                else:
                    group['offset'][i] = np.full(len(p), best_offset(master))
    optimizer._rebuild()


def model_bits(model, float_bits=16):
    """Bits of all weights: 4 for each FloatSD4 weight, float_bits for each other weight."""
    return sum(p.numel() * (4 if p.ndim > 1 and is_sd4(p) else float_bits)
               for name, p in model.named_parameters() if name.endswith('weight'))
