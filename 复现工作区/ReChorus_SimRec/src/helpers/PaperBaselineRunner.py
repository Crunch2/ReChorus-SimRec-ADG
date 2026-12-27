"""ReChorus training lifecycle with paper-specific losses and epoch hooks."""

import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from helpers.MatrixRunner import MatrixRunner
from utils import utils


class PaperBaselineRunner(MatrixRunner):
    def fit(self, dataset, epoch=-1):
        self._current_epoch = epoch
        model = dataset.model
        if model.optimizer is None:
            model.optimizer = self._build_optimizer(model)
        model.train()
        model.algorithm.start_epoch(epoch)
        dataset.actions_before_epoch()
        batches = DataLoader(dataset, batch_size=self.batch_size, shuffle=True,
                             num_workers=self.num_workers, collate_fn=dataset.collate_batch,
                             pin_memory=self.pin_memory)
        losses = []
        for batch in tqdm(batches, leave=False, desc=f'Epoch {epoch}', ncols=100, mininterval=1):
            if self.pause_requested():
                raise SystemExit(75)
            model.optimizer.zero_grad()
            loss = model.training_loss(utils.batch_to_gpu(batch, model.device))
            loss.backward()
            model.algorithm.clip_gradients()
            model.optimizer.step()
            losses.append(float(loss.detach()))
            if self.max_batches and len(losses) >= self.max_batches:
                break
        return float(np.mean(losses))
