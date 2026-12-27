"""ReChorus teacher training on the published SimRec matrix splits."""

from helpers.MatrixReader import MatrixEvaluationDataset
from models.general.SimRec import SimRecTeacher


class MatrixSimRecTeacher(SimRecTeacher):
    reader, runner = 'MatrixReader', 'MatrixRunner'

    def begin_evaluation(self):
        self._evaluation_embeddings = self.encoder()

    def end_evaluation(self):
        self._evaluation_embeddings = None

    def forward(self, feed_dict):
        cached = getattr(self, '_evaluation_embeddings', None)
        if cached is None:
            return super().forward(feed_dict)
        users, items = cached
        if feed_dict.get('shared_candidates', False):
            prediction = users[feed_dict['user_id']] @ items[feed_dict['item_id'][0]].T
        else:
            prediction = (users[feed_dict['user_id']][:, None] * items[feed_dict['item_id']]).sum(-1)
        return {'prediction': prediction}

    class Dataset(MatrixEvaluationDataset, SimRecTeacher.Dataset):
        pass
