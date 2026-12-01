"""Run either untouched GUES or EchoLab with passive records for comparison.

Run each implementation in a fresh process with the same GPU, then --compare.
All records go to EchoLab; the original project is only read.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT.parent / "GUES"


def state_sha(model):
    digest = hashlib.sha256()
    for key, tensor in model.state_dict().items():
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def compare(directory):
    import numpy as np
    directory = Path(directory)
    original = json.loads((directory / 'original' / 'verification.json').read_text())
    minimal = json.loads((directory / 'echolab' / 'verification.json').read_text())
    a = np.load(str(directory / 'original' / 'recorded_predictions.npz'))
    b = np.load(str(directory / 'echolab' / 'recorded_predictions.npz'))
    report = {
        'direction': 'DDR -> APTOS (GDRBench B)', 'samples': len(a['labels']),
        'original_metrics': original['metrics'], 'echolab_metrics': minimal['metrics'],
        'same_stream_order': bool(np.array_equal(a['indices'], b['indices'])),
        'same_labels': bool(np.array_equal(a['labels'], b['labels'])),
        'same_first_batch_inputs': original['first_batch_input_sha256'] == minimal['first_batch_input_sha256'],
        'same_initial_vae': original['initial_vae_sha256'] == minimal['initial_vae_sha256'],
        'same_final_vae': original['final_vae_sha256'] == minimal['final_vae_sha256'],
        'same_source': original['source_sha256'] == minimal['source_sha256'],
        'source_unchanged_both': original['source_unchanged'] and minimal['source_unchanged'],
        'source_has_no_gradients_both': original['source_has_no_gradients'] and minimal['source_has_no_gradients'],
        'same_logits_bitwise': bool(np.array_equal(a['logits'], b['logits'])),
        'logits_finite_both': bool(np.isfinite(a['logits']).all() and np.isfinite(b['logits']).all()),
        'logits_close_float32': bool(np.allclose(a['logits'], b['logits'], rtol=1e-5, atol=1e-5)),
        'logit_tolerance': {'rtol': 1e-5, 'atol': 1e-5},
        'max_abs_logit_difference': float(np.abs(a['logits'] - b['logits']).max()),
        'samples_with_any_logit_difference': int((a['logits'] != b['logits']).any(axis=1).sum()),
        'matching_predictions': int((a['logits'].argmax(1) == b['logits'].argmax(1)).sum()),
        'same_metrics': original['metrics'] == minimal['metrics'],
    }
    # Exact hashes remain visible as diagnostics; numerical equivalence and
    # identical classifications/metrics are separate from a bitwise claim.
    report['strict_bitwise_match'] = report['same_logits_bitwise'] and report['same_final_vae']
    report['passed'] = all(report[key] for key in (
        'same_stream_order', 'same_labels', 'same_first_batch_inputs', 'same_initial_vae',
        'same_source', 'source_unchanged_both', 'source_has_no_gradients_both',
        'logits_finite_both', 'logits_close_float32', 'same_metrics')) and report['matching_predictions'] == report['samples']
    repeat_path = directory / 'repeat' / 'original'
    if (repeat_path / 'verification.json').is_file():
        repeat = json.loads((repeat_path / 'verification.json').read_text())
        c = np.load(str(repeat_path / 'recorded_predictions.npz'))
        report['original_repeat'] = {
            'same_stream_order': bool(np.array_equal(a['indices'], c['indices'])),
            'same_metrics': original['metrics'] == repeat['metrics'],
            'same_logits_bitwise': bool(np.array_equal(a['logits'], c['logits'])),
            'same_final_vae': original['final_vae_sha256'] == repeat['final_vae_sha256'],
            'max_abs_logit_difference': float(np.abs(a['logits'] - c['logits']).max()),
            'matching_predictions': int((a['logits'].argmax(1) == c['logits'].argmax(1)).sum()),
        }
    (directory / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    if not report['passed']:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--implementation', choices=['original', 'echolab'])
    parser.add_argument('--gpu', default='1')
    parser.add_argument('--output-dir', default=str(ROOT / 'outputs' / 'verification'))
    parser.add_argument('--compare', action='store_true')
    parser.add_argument('--phase-weight', type=float, default=0.0,
                        help='EchoLab phase experiment weight; original only supports zero')
    args = parser.parse_args()
    if args.compare:
        return compare(args.output_dir)
    if not args.implementation:
        parser.error('--implementation is required unless --compare is used')
    if not math.isfinite(args.phase_weight) or args.phase_weight < 0:
        parser.error('--phase-weight must be finite and nonnegative')
    if args.implementation == 'original' and args.phase_weight != 0:
        parser.error('The original GUES implementation has no phase loss')
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    sys.dont_write_bytecode = True
    import numpy as np
    import torch
    from sklearn.metrics import accuracy_score, cohen_kappa_score
    torch.set_num_threads(4)
    project = ORIGINAL if args.implementation == 'original' else ROOT
    sys.path.insert(0, str(project))
    os.chdir(str(project))
    out = Path(args.output_dir).resolve() / args.implementation
    out.mkdir(parents=True, exist_ok=True)
    import model
    import vae_model
    import datasets
    import processor.GUES as processor
    captured = {'logits': [], 'labels': [], 'indices': []}
    make_model = model.make_model
    vae_init = vae_model.VAE.__init__

    def record_model(*a, **kw):
        classifier = make_model(*a, **kw)
        captured['model'] = classifier
        captured['source_sha256'] = state_sha(classifier)
        def hook(module, inputs, output):
            logits = output[1][0] if isinstance(output, tuple) else output
            captured['logits'].append(logits.detach().cpu().numpy())
        classifier.register_forward_hook(hook)
        return classifier

    def record_vae(vae, *a, **kw):
        vae_init(vae, *a, **kw)
        captured['vae'] = vae
        captured['initial_vae_sha256'] = state_sha(vae)

    class RecordingLoader:
        def __init__(self, loader):
            self.loader, self.dataset = loader, loader.dataset
        def __len__(self):
            return len(self.loader)
        def __iter__(self):
            for batch in self.loader:
                if not captured['labels']:
                    captured['first_batch_input_sha256'] = [
                        hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in batch[0]]
                captured['labels'].append(batch[1][0].numpy())
                captured['indices'].append(batch[5][1].numpy())
                yield batch

    model.make_model = record_model
    vae_model.VAE.__init__ = record_vae
    if args.implementation == 'original':
        generate = processor.generate_new_dataset
        def record_loader(*a, **kw):
            return RecordingLoader(generate(*a, **kw))
        processor.generate_new_dataset = record_loader
    else:
        generate = datasets.make_dataloader
        def record_loader(*a, **kw):
            return RecordingLoader(generate(*a, **kw))
        datasets.make_dataloader = record_loader
    sys.argv = [str(project / 'train_gues.py'), '--config_file',
                str(project / 'configs/uda_gdrbench_B.yml'),
                'MODEL.DEVICE_ID', repr(args.gpu), 'MODEL.PRETRAIN_PATH',
                str(ORIGINAL / 'logs/pretrain/deit_base/dr/ddr/transformer_best_model.pth'),
                'SOLVER.SEED', '1234', 'OUTPUT_DIR', str(out)]
    if args.implementation == 'echolab':
        sys.argv += ['FREQUENCY.PHASE_WEIGHT', repr(args.phase_weight)]
    runpy.run_path(str(project / 'train_gues.py'), run_name='__main__')
    logits, labels, indices = [np.concatenate(captured[key]) for key in ('logits', 'labels', 'indices')]
    np.savez_compressed(str(out / 'recorded_predictions.npz'), logits=logits, labels=labels, indices=indices)
    acc = accuracy_score(labels, logits.argmax(1))
    qwk = cohen_kappa_score(labels, logits.argmax(1), weights='quadratic')
    report = {key: captured[key] for key in ('first_batch_input_sha256', 'initial_vae_sha256', 'source_sha256')}
    report.update(
        implementation=args.implementation, samples=len(labels),
        final_vae_sha256=state_sha(captured['vae']),
        source_unchanged=state_sha(captured['model']) == captured['source_sha256'],
        source_has_no_gradients=all(p.grad is None for p in captured['model'].parameters()),
        metrics={'ACC': float(acc), 'QWK': float(qwk), 'AVG': float((acc + qwk) / 2)},
        torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
        peak_gpu_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
    )
    if args.implementation == 'echolab':
        report['phase_weight'] = args.phase_weight
        report['run_metadata'] = 'run.json'
        if args.phase_weight > 0:
            report['phase_loss'] = json.loads((out / 'metrics.json').read_text())['phase_loss']
    (out / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
