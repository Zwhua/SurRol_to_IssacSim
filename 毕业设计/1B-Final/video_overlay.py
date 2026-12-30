"""Label evaluation videos with the policy and native error."""
import numpy as np
from PIL import Image, ImageDraw


def overlay(rgb, policy, seed, step, error_mm, success):
    label={'trained':'TRAINED DDPG+HER','untrained':'INITIAL ACTOR','random':'RANDOM','oracle':'SCRIPTED ORACLE'}[policy]
    image=Image.fromarray(rgb).convert('RGB')
    draw=ImageDraw.Draw(image)
    draw.rectangle((0,0,image.width,39),fill=(20,28,42))
    draw.text((8,6),f'1B-Final | {label} | NeedleReachRL-v0',fill='white')
    draw.text((8,21),f'Layout {seed}  Step {step:02d}  Error {error_mm:6.2f} mm  Success {int(success)}',fill=(214,236,249))
    return np.asarray(image)
