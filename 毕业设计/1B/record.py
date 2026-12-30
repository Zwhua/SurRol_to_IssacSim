"""Render 1B examples using the frozen evaluator and 1B-specific labels."""
import infer
from PIL import Image, ImageDraw
import numpy as np

from evaluate import main


def overlay(rgb, label, seed, step, error_mm, success):
    names = {'trained': 'DDPG', 'oracle': 'SCRIPTED ORACLE', 'replay': 'TRAINING ACTION REPLAY',
             'untrained': 'INITIAL ACTOR', 'random': 'RANDOM'}
    image = Image.fromarray(rgb).convert('RGB')
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 39), fill=(20, 28, 42))
    draw.text((8, 6), f'1B | {names[label]} | NeedleReachRL-v0', fill='white')
    draw.text((8, 21), f'Seed {seed}   Step {step:02d}   Error {error_mm:6.2f} mm   Native success {int(success)}',
              fill=(214, 236, 249))
    return np.asarray(image)


if __name__ == '__main__':
    infer.overlay = overlay
    main()
