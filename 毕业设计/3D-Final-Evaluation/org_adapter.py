"""Stage-local registration and physical success instrumentation."""
import instrument
from common import gym

ENV = 'NeedlePickOrg3B-v0'
ENTRY = 'surrol.tasks.needle_pick_org:NeedlePick'
gym.register(id=ENV, entry_point=ENTRY, max_episode_steps=50)
instrument.ENV = ENV
Episodes = instrument.Episodes
base_summary = instrument.episode_summary


def complete_summary(rows):
    result = base_summary(rows)
    stages = result['stages']
    result['last_five_hold'] = stages['stable']
    stages['stable'] = stages['stable'] and stages['grasped'] and stages['lifted']
    return result


instrument.episode_summary = complete_summary
