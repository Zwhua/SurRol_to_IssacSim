"""Plots from the audited historical, validation, and formal trajectories."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common import np
from plots_final import COLORS, learning, save


def history(results):
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.1), layout='constrained')
    for (point, data), color in zip(results.items(), (COLORS[1], COLORS[2])):
        label = f'{point:,} steps'
        episode = data['rows'][0]
        trace = episode['trace']
        step = [row['step'] for row in trace]
        target = np.asarray(episode['layout']['desired_goal'])
        tip = (np.asarray([row['tip_world'] for row in trace])-target)*200
        mark = (np.asarray([row['waypoint_world'] for row in trace])-target)*200
        x, y = axes[0, 0], axes[0, 1]
        x.plot(tip[:, 0], tip[:, 1], color=color, label=f'{label} tip')
        x.plot(mark[:, 0], mark[:, 1], ':', color=color, label=f'{label} needle')
        y.plot(step, [row['grasp_mm'] for row in trace], color=color, label=label)
        axes[0, 2].plot(step, [row['yaw_error_deg'] for row in trace], color=color, label=label)
        axes[1, 0].step(step, [row['action'][4] for row in trace], where='post', color=color, label=label)
        axes[1, 1].plot(step, [row['lift_mm'] for row in trace], color=color, label=label)
        axes[1, 2].plot(step, [row['goal_mm'] for row in trace], color=color, label=label)
        grabbed = episode['first']['grasped']
        if grabbed is not None:
            for panel in axes[1, 1:]:
                panel.axvline(grabbed, color=color, linestyle=':', alpha=.6)
    axes[0, 0].scatter([0], [0], c='k', marker='+', label='Goal')
    axes[0, 0].set(xlabel='X relative to goal (mm)', ylabel='Y relative to goal (mm)', title='Physical trajectories')
    axes[0, 0].set_aspect('equal', adjustable='datalim')
    for panel, threshold in [(axes[0, 1], 4), (axes[0, 2], 15), (axes[1, 0], 0),
                             (axes[1, 1], 5), (axes[1, 2], 5)]:
        panel.axhline(threshold, color='grey', linestyle='--', alpha=.65)
    terms = [('Grasp-reference distance', 'Distance (mm)'), ('Needle yaw alignment', 'Error (deg)'),
             ('Actor jaw command', 'Action (negative closes)'), ('Needle elevation', 'Height (mm)'),
             ('Original goal distance', 'Error (mm)')]
    for panel, (title, ylabel) in zip(list(axes.flat)[1:], terms):
        panel.set(xlabel='Control step', ylabel=ylabel, title=title)
    for panel in axes.flat:
        panel.grid(alpha=.2)
        panel.legend(fontsize=7)
    fig.suptitle('Historical seed 72413 | Independent frozen replay')
    save(fig, 'historical_72413_trajectories')


def formal(train, pairs, tests):
    learning(train)
    fig, ax = plt.subplots(figsize=(8.2, 4.3), layout='constrained')
    for (seed, run), color in zip(train.items(), COLORS):
        validation = run['validation']
        x = list(map(int, validation))
        y = [run['stage_counts']['stable'] / 30 * 100 for run in validation.values()]
        ax.plot(x, y, marker='o', alpha=.82, color=color, label=seed)
        best = pairs[seed]['selected_step']
        ax.scatter([best], [y[x.index(best)]], marker='s', facecolors='none', edgecolors=color, s=120)
    ax.set(xlabel='Online environment steps', ylabel='Complete holds out of 30 (%)',
           title='Frozen validation and selected checkpoints', xticks=x, ylim=(-6,106))
    ax.grid(alpha=.22)
    ax.legend(title='Training seed (square = selected)')
    save(fig, 'validation_checkpoint_success')

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.1), layout='constrained')
    x = np.arange(len(pairs))
    for ax, metric, title in [(axes[0], lambda d:d['stage_counts']['stable'], 'Complete grasp and hold'),
                              (axes[1], lambda d:d['final_native'], 'Native endpoint success')]:
        for index, (group, label, color) in enumerate([('A','Final 20k',COLORS[0]),('B','Validation-selected',COLORS[1])]):
            values = [metric(tests[pair[group]]) for pair in pairs.values()]
            bars = ax.bar(x + (.34*index-.17), values, width=.32, color=color, label=label)
            ax.bar_label(bars, padding=2, fontsize=9)
        if ax is axes[0]:
            ax.axhline(90, color=COLORS[2], linestyle=':', label='Complete hold cutoff')
        ax.grid(axis='y', alpha=.22)
        ax.set(title=title, xticks=x, xticklabels=list(pairs), xlabel='Training seed',
               ylabel='Successful repetitions out of 100', ylim=(0,114))
        ax.legend(fontsize=8)
    save(fig, 'best_vs_last_formal')
