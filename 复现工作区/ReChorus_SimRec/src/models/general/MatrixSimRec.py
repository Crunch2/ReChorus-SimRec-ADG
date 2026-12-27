"""Original SimRec matrix splits through native ReChorus model interfaces."""

from helpers.MatrixReader import MatrixEvaluationDataset
from models.general.SimRec import SimRec


class MatrixSimRec(SimRec):
    reader, runner = 'MatrixReader', 'MatrixRunner'

    def begin_evaluation(self):
        self._evaluation_embeddings = (self.student_mlp(self.student_user.weight),
                                       self.student_mlp(self.student_item.weight))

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

    class Dataset(MatrixEvaluationDataset, SimRec.Dataset):
        pass
