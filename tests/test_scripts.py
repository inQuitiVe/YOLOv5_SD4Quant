"""Run the scripts on the two sample images. The model is random, so only the flow is checked, not the accuracy."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from floatsd4 import is_sd4  # noqa: E402
from models.yolo import Model  # noqa: E402
from quant_model import activation_offsets, in_black_list, insert_quantizers, load_quantized  # noqa: E402
from utils import plots  # noqa: E402


@pytest.fixture(scope='module')
def work(tmp_path_factory):
    """A folder with the FP32 model of a yolov5n and a dataset of two images."""
    work = tmp_path_factory.mktemp('work')
    (work / 'labels').mkdir()
    shutil.copytree(ROOT / 'data/images', work / 'images')
    for name in ('bus', 'zidane'):
        (work / f'labels/{name}.txt').write_text('0 0.5 0.5 0.4 0.6\n')
    names = [str(i) for i in range(80)]
    (work / 'data.yaml').write_text(f'path: {work}\ntrain: images\nval: images\nnc: 80\nnames: {names}\n')
    torch.manual_seed(0)
    model = Model(ROOT / 'models/yolov5n.yaml')
    model.names = names
    for m in model.modules():  # without BN statistics, the activations of an untrained model vanish
        if isinstance(m, torch.nn.BatchNorm2d):
            m.momentum = None
    with torch.no_grad():
        for _ in range(4):
            model.train()(torch.rand(2, 3, 64, 64))
    torch.save({'epoch': -1, 'best_fitness': None, 'model': model, 'ema': None, 'updates': None, 'optimizer': None},
               work / 'fp32.pt')
    return work


def run(work, script, name, *args):
    command = [sys.executable, ROOT / f'{script}.py', '--device', 'cpu', '--imgsz', '64', '--project', work / 'runs',
               '--name', name, '--exist-ok', *args]
    if script != 'detectQ':
        command += ['--data', work / 'data.yaml', '--batch-size', '2', '--workers', '0']
    result = subprocess.run([str(x) for x in command], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stderr + result.stdout


@pytest.fixture(scope='module')
def ptq(work):
    log = run(work, 'trainQPT', 'ptq', '--weights', work / 'fp32.pt', '--calibration', '--bn_retune',
              '--black_list', 0, 24)
    assert 'Weights: 8,915,200 bits' in log  # the size of yolov5n in the 2022 report
    return work / 'fp32Q.pt'


def conv_weights(path):
    model = torch.load(path, map_location='cpu', weights_only=False)['model']
    return {k: v for k, v in model.items() if k.endswith('weight') and v.ndim == 4}


def test_works_without_the_font(monkeypatch):
    def no_network(font):
        raise OSError('no network')
    monkeypatch.setattr(plots, 'check_font', no_network)
    assert plots.check_pil_font('missing.ttf', 12).getbbox('abc')[2] > 0


def test_post_training_quantization(work, ptq):
    for name, weight in conv_weights(ptq).items():
        kept = name.startswith(('model.model.0.', 'model.model.24.'))
        assert is_sd4(weight) != kept, name
    offsets = torch.load(ptq, weights_only=False)['activation_offsets'].values()
    assert set(offsets) != {12}  # calibration changed them
    run(work, 'valQ', 'val', '--weights', ptq, '--cfg', work / 'fp32.pt')


def test_reload_gives_the_same_output(ptq):
    ckpt = torch.load(ptq, map_location='cpu', weights_only=False)

    def build():
        return insert_quantizers(Model(ROOT / 'models/yolov5n.yaml'), ckpt['black_list'], fp16=False).eval()
    a, b = load_quantized(build(), ckpt), load_quantized(build(), ckpt)
    x = torch.rand(1, 3, 64, 64)
    assert torch.equal(a(x)[0], b(x)[0])
    assert all(m.forward_fp_offset == ckpt['activation_offsets'][n] for n, m in a.named_modules()
               if n in ckpt['activation_offsets'])
    with pytest.raises(AssertionError, match='names differ'):
        load_quantized(build(), {'model': {'x' + k: v for k, v in ckpt['model'].items()}})


def test_parallel_training_keeps_the_offsets(ptq):
    # DataParallel puts 'module.' before every name, as the multi-GPU training of trainQRT.py does
    ckpt = torch.load(ptq, map_location='cpu', weights_only=False)
    model = load_quantized(insert_quantizers(Model(ROOT / 'models/yolov5n.yaml'), ckpt['black_list'], fp16=False), ckpt)
    parallel = torch.nn.DataParallel(model)
    assert activation_offsets(parallel) == activation_offsets(model)
    assert in_black_list('module.model.24.m.0', [24])


@pytest.mark.parametrize('start', ['scratch', 'ptq'])
def test_training_updates_quantized_weights(work, ptq, start):
    weights = ptq if start == 'ptq' else ''
    run(work, 'trainQAT', start, '--weights', weights, '--cfg', ROOT / 'models/yolov5n.yaml', '--epochs', 3,
        '--noautoanchor')
    trained = conv_weights(work / f'runs/{start}/weights/last.pt')
    kept = ('model.0.', 'model.24.') if start == 'ptq' else ()
    for name, weight in trained.items():
        assert is_sd4(weight) or name.startswith(kept), name
    if start == 'ptq':
        before = {k[6:]: v for k, v in conv_weights(ptq).items()}
        assert any(not torch.equal(before[k].float(), v.float()) for k, v in trained.items())


def test_retraining(work):
    run(work, 'trainQRT', 'qrt', '--weights', work / 'fp32.pt', '--epochs', 1, '--noautoanchor')
    assert all(is_sd4(w) for w in conv_weights(work / 'runs/qrt/weights/last.pt').values())


def test_int8_activations(work):
    run(work, 'Int8QPT', 'int8', '--weights', work / 'fp32.pt')


def test_int8_training(work):
    # Two epochs in each script, because saving a checkpoint must not change the model of the next epoch
    run(work, 'int8Q', 'int8q', '--weights', work / 'fp32.pt', '--epochs', 2, '--noautoanchor')
    log = run(work, 'int8Qsd', 'int8qsd', '--weights', work / 'runs/int8q/weights/last.pt',
              '--cfg', ROOT / 'models/yolov5n.yaml', '--epochs', 4, '--noautoanchor')  # continues after epoch 2
    assert '3/3' in log
