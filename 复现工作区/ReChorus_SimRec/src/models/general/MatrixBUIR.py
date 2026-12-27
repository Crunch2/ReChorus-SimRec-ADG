"""Native ReChorus BUIR with published-matrix data and full-item evaluation."""

from helpers.MatrixReader import MatrixEvaluationDataset
from models.general.BUIR import BUIR


class MatrixBUIR(BUIR):
    reader, runner = 'MatrixReader', 'MatrixBUIRRunner'
    canonical_name = 'BUIR'

    def begin_evaluation(self):
        users, items = self.user_online.weight, self.item_online.weight
        self._evaluation_embeddings = users, items, self.predictor(users), self.predictor(items)

    def end_evaluation(self):
        self._evaluation_embeddings = None

    def forward(self, feed_dict):
        cached = getattr(self, '_evaluation_embeddings', None)
        if cached is None:
            return super().forward(feed_dict)
        users, items, predicted_users, predicted_items = cached
        user_ids, item_ids = feed_dict['user_id'], feed_dict['item_id']
        if feed_dict.get('shared_candidates', False):
            selected = item_ids[0]
            prediction = (users[user_ids] @ predicted_items[selected].T
                          + predicted_users[user_ids] @ items[selected].T)
        else:
            prediction = ((users[user_ids][:, None] * predicted_items[item_ids]).sum(-1)
                          + (predicted_users[user_ids][:, None] * items[item_ids]).sum(-1))
        return {'prediction': prediction}

    class Dataset(MatrixEvaluationDataset, BUIR.Dataset):
        pass
