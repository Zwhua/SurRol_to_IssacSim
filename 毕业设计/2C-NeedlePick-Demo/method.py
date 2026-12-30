"""Read-only instrumentation around unmodified repository DDPGBC updates."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import contextlib
import io

from common import np, parameter_vector, torch
from agents.ddpgbc import DDPGBC
from utils.general_utils import AttrDict
from utils.rl_utils import init_buffer


class InspectedDDPGBC(DDPGBC):
    def __init__(self,dims,sampler,cfg):
        super().__init__(dims,sampler,SimpleNamespace(**cfg))
        self.audit=Counter()
        self.row={}
        self.stream=None

    def update_critic(self, *args):
        result=super().update_critic(*args)
        self.audit['critic']+=1
        self.row.update({f'{self.stream}_{k}':v for k,v in result.items()})
        return result

    def update_actor(self,obs,action,is_demo=False):
        recorded={}
        targets=[]
        self.audit['rl_actor']+=1
        track_grad=not is_demo and (self.audit['rl_actor']%2000==1)
        before=parameter_vector(self.actor) if track_grad else None

        def actor_hook(module,inp,out):
            recorded['actions']=out

        def critic_hook(module,inp,out):
            recorded['q']=out.detach()
            if track_grad:
                g=torch.autograd.grad(-out.mean(),tuple(self.actor.parameters()),retain_graph=True)
                recorded['rl_param_grad_norm']=float(torch.sqrt(sum(t.square().sum() for t in g)))

        def target_hook(module,inp,out):
            targets.append(out.detach())

        hooks=[self.actor.register_forward_hook(actor_hook),self.critic.register_forward_hook(critic_hook),
               self.critic_target.register_forward_hook(target_hook)]
        try:
            result=super().update_actor(obs,action,is_demo)
        finally:
            for h in hooks:h.remove()
        with torch.no_grad():
            actual=recorded['actions'].detach()
            q_loss=-recorded['q'].mean().item()
            regularizer=actual.square().mean().item()
            mse=(actual-action).square().mean(dim=1,keepdim=True)
            bc=0.
            if is_demo:
                assert len(targets)==2
                self.audit['bc_actor']+=1
                filt=targets[0]>=targets[1]
                active=int(filt.sum())
                has_grad=bool((filt & (mse>0)).any())
                self.audit['bc_effective']+=has_grad
                bc=float((mse*filt).mean())
                self.row.update(q_filter_count=active,bc_loss=bc,bc_active=has_grad)
            full=q_loss+(self.aux_weight*bc if is_demo else 0)+regularizer
            assert np.isclose(full,result['actor_loss'],atol=1e-5,rtol=1e-5)
            self.row.update({f'{self.stream}_actor_loss':result['actor_loss'],f'{self.stream}_rl_loss':q_loss})
            if track_grad:
                self.row.update(rl_parameter_gradient_l2=recorded['rl_param_grad_norm'],
                                online_actor_delta_l2=float(torch.linalg.vector_norm(parameter_vector(self.actor)-before)))
        return result

    def get_samples(self,buffer):
        self.stream=buffer.source
        return super().get_samples(buffer)


def prefill(buffer,agent,cfg,normalize):
    repo_format=Path('demonstrations/oracle_repository_format.npz')
    # This file is created by the local collector, then verified against its manifest.
    with contextlib.redirect_stdout(io.StringIO()):
        init_buffer(AttrDict(demo_path=str(repo_format),num_demo=len(cfg['demo_seeds'])),buffer,agent,normalize=normalize)
