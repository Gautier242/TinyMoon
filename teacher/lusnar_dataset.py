import numpy as np
import torch

from utils.dataset import LocDataset


class SpawnSafeLocDataset(LocDataset):
    def __getstate__(self):
        state = vars(self).copy()
        # Transmit the small pose arrays as values. PyTorch's spawn serializer would
        # otherwise keep one shared-memory file descriptor per tensor in the index.
        state['pairs'] = [
            {key: value.numpy() if isinstance(value, torch.Tensor) else value
             for key, value in pair.items()}
            for pair in self.pairs
        ]
        return state

    def __setstate__(self, state):
        vars(self).update(state)
        self.pairs = [
            {key: torch.from_numpy(value) if isinstance(value, np.ndarray) else value
             for key, value in pair.items()}
            for pair in self.pairs
        ]
