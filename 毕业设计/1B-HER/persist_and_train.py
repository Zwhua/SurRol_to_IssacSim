"""Use the frozen training script with an HER-appropriate raw replay writer."""

import runpy
from common import np
from train import OnlineReplay


def save_raw_only(self, out):
    np.savez_compressed(out / 'online_replay.npz', **{key: value[:self.size] for key, value in self.data.items()})


if __name__ == '__main__':
    OnlineReplay.save = save_raw_only
    runpy.run_path('train_her.py', run_name='__main__')
