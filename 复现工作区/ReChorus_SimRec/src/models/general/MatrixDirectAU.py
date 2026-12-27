"""Native ReChorus DirectAU on published matrices and full candidate lists."""

from helpers.MatrixReader import MatrixEvaluationDataset
from models.general.DirectAU import DirectAU


class MatrixDirectAU(DirectAU):
    reader, runner = 'MatrixReader', 'MatrixRunner'
    canonical_name = 'DirectAU'

    def begin_evaluation(self):
        self._evaluation_embeddings = self.u_embeddings.weight, self.i_embeddings.weight

    def end_evaluation(self):
        self._evaluation_embeddings = None

    def forward(self, feed_dict):
        cached = getattr(self, '_evaluation_embeddings', None)
        if cached is None:
            return super().forward(feed_dict)
        users, items = cached
        user_ids, item_ids = feed_dict['user_id'], feed_dict['item_id']
        if feed_dict.get('shared_candidates', False):
            prediction = users[user_ids] @ items[item_ids[0]].T
        else:
            prediction = (users[user_ids][:, None] * items[item_ids]).sum(-1)
        return {'prediction': prediction}

    class Dataset(MatrixEvaluationDataset, DirectAU.Dataset):
        pass
