"""Native ReChorus entry for the paper's fixed sparse-matrix datasets.

It uses ReChorus model classes, Dataset objects and Runner lifecycle, while
the MatrixReader/MatrixRunner preserve the original multi-positive protocol.
"""

import argparse
import hashlib
import importlib
import json
import logging
import os
from pathlib import Path
import sys

import torch
from utils import utils


def parse_arguments():
    initial = argparse.ArgumentParser(add_help=False)
    initial.add_argument('--model_name', default='MatrixSimRec')
    selected, _ = initial.parse_known_args()
    module = importlib.import_module('models.general.' + selected.model_name)
    model_class = getattr(module, selected.model_name)
    reader_class = getattr(importlib.import_module('helpers.' + model_class.reader), model_class.reader)
    runner_class = getattr(importlib.import_module('helpers.' + model_class.runner), model_class.runner)
    parser = argparse.ArgumentParser(parents=[initial])
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--random_seed', type=int, default=42)
    parser.add_argument('--load', type=int, default=0)
    parser.add_argument('--train', type=int, default=1)
    parser.add_argument('--verbose', type=int, default=logging.INFO)
    parser.add_argument('--log_file', default='')
    parser.add_argument('--regenerate', type=int, default=0)
    parser = reader_class.parse_data_args(parser)
    parser = runner_class.parse_runner_args(parser)
    parser = model_class.parse_model_args(parser)
    return parser.parse_args(), module, model_class, reader_class, runner_class


def material_paths(args, module, model_class, corpus):
    source = Path(__file__).resolve().parent
    files = [Path(__file__), Path(module.__file__), source / 'models/BaseModel.py',
             source / 'helpers/BaseReader.py', source / 'helpers/BaseRunner.py',
             source / 'helpers/MatrixRunner.py', source / 'utils/utils.py',
             source / ('helpers/' + model_class.reader + '.py'),
             source / ('helpers/' + model_class.runner + '.py')]
    if 'SimRec' in args.model_name:
        files += [source / 'models/general/SimRec.py', source / 'utils/simrec_losses.py']
    if args.model_name == 'MatrixMLPBPR':
        files += [source / 'models/general/SimRec.py', source / 'utils/simrec_losses.py']
    if args.model_name == 'MatrixBUIR':
        files += [source / 'models/general/BUIR.py', source / 'helpers/BUIRRunner.py']
    if args.model_name == 'MatrixDirectAU':
        files += [source / 'models/general/DirectAU.py']
    if args.model_name == 'PaperBaseline':
        files += [source / 'utils/paper_baseline_loader.py', source / 'utils/simrec_losses.py']
        experiment_root = source.parents[2] / '复现实验'
        files += list(experiment_root.glob('*baseline*.py'))
        files += [experiment_root / 'routing_numerics.py', experiment_root / 'faiss_cluster.py']
        vendor = source.parents[2] / '阅读材料' / '对照方法代码'
        files += [vendor / name for name in getattr(args, 'paper_provenance', {}).get('baseline_original_source_sha256', {})]
    files += [Path(value) for value in corpus.source_files.values()]
    if getattr(args, 'teacher_path', ''):
        files.append(Path(args.teacher_path))
    return list(dict.fromkeys(path.resolve() for path in files))


def main():
    args, module, model_class, reader_class, runner_class = parse_arguments()
    source = Path(__file__).resolve().parent
    if not args.model_path:
        args.model_path = str(source.parent / 'runs' / f'{args.model_name}_{args.dataset}_s{args.random_seed}' / 'best.pt')
    folder = Path(args.model_path).resolve().parent
    folder.mkdir(parents=True, exist_ok=True)
    args.model_path = str(Path(args.model_path).resolve())
    args.log_file = args.log_file or str(folder / 'training.log')
    logging.basicConfig(filename=args.log_file, level=args.verbose, encoding='utf-8')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    worker_lock = None
    if args.control_file:
        import msvcrt
        worker_lock = (Path(args.control_file).parent / 'worker.lock').open('a+b')
        worker_lock.seek(0)
        msvcrt.locking(worker_lock.fileno(), msvcrt.LK_NBLCK, 1)
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    args.device = torch.device('cuda' if args.gpu and torch.cuda.is_available() else 'cpu')
    utils.init_seed(args.random_seed)
    corpus = reader_class(args)
    model = model_class(args, corpus).to(args.device)
    if hasattr(model, 'configuration'):
        args.paper_provenance = model.configuration
    datasets = {phase: model_class.Dataset(model, corpus, phase) for phase in ['train', 'dev', 'test']}
    for dataset in datasets.values():
        dataset.prepare()
    args.material_hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                            for path in material_paths(args, module, model_class, corpus)}
    args.entry_point = 'matrix_main.py'
    args.framework = 'ReChorus1.0'
    args.reader = model_class.reader
    args.runner = model_class.runner
    runner = runner_class(args)
    logging.info('Entry ReChorus1.0 %s %s %s', args.model_name, args.reader, args.runner)
    logging.info('Dataset statistics %s', json.dumps(corpus.statistics, ensure_ascii=False))
    logging.info('Arguments %s', json.dumps(runner.configuration, ensure_ascii=False))
    if args.load:
        model.load_model()
    if args.train:
        runner.train(datasets)
    validation = runner.evaluate(datasets['dev'], runner.topk, runner.metrics)
    test = runner.evaluate(datasets['test'], runner.topk, runner.metrics)
    result = {'model': getattr(model, 'canonical_name', args.model_name.removeprefix('Matrix')),
              'rechorus_model': args.model_name, 'framework': 'ReChorus1.0',
              'entry_point': 'matrix_main.py', 'reader': args.reader, 'runner': args.runner,
              'dataset': args.dataset, 'seed': args.random_seed, 'best_epoch': runner.best_epoch,
              'main_metric': runner.main_metric, 'validation': validation, 'test': test,
              'configuration': runner.configuration, 'data_statistics': corpus.statistics,
              'checkpoint_sha256': hashlib.sha256(Path(args.model_path).read_bytes()).hexdigest(),
              'debug': bool(args.max_batches)}
    output = Path(args.model_path).with_suffix('.results.json')
    temporary = output.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(output)
    logging.info('Test After Training %s', utils.format_metric(test))
    model.actions_after_train()
    if worker_lock is not None:
        worker_lock.close()


if __name__ == '__main__':
    main()
