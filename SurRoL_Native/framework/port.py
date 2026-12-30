from pathlib import Path
import re
D=Path(__file__).resolve().parent
s=(D/'trainers/rl_trainer.py').read_text()
s=s.replace('import gym','from runtime import environments as gym')
s=s.replace('from components.logger import Logger, WandBLogger, logger','from runtime import Logger, logger')
s=re.sub(r'from utils.mpi import \(.*?update_mpi_config\)','from runtime import mpi_sum, update_mpi_config',s,flags=re.S)
s=s.replace('render=True','render=False').replace('os.remove(self.model_dir / file)','raise FileExistsError(self.model_dir / file)')
s=s.replace('self.eval_sampler = Sampler(self.train_env,','self.eval_sampler = Sampler(gym.evaluation(self.train_env),')
s=s.replace('init_buffer(self.cfg,','if self.cfg.num_demo: init_buffer(self.cfg,')
s=s.replace('self.cfg.use_wb:', 'self.cfg.use_wb:')
s=s.replace('from components.checkpointer import CheckpointHandler','from components.native_checkpoint import CheckpointHandler')
(D/'trainers/native_trainer.py').write_text(s)
s=(D/'components/checkpointer.py').read_text().replace('from components.logger import logger','from runtime import logger').replace('import pipes','import shlex as pipes')
(D/'components/native_checkpoint.py').write_text(s)
