# Walking Robot AI, PPO and Friction

Learning reinforcement learning with Python, Gymnasium's MuJoCo `Ant-v5`, and Stable Baselines3 PPO, which is built on PyTorch.

I trained a simulated quadruped to walk, then played around with how changing ground friction affects its behaviour. 
I experimented with Domain Randomisation and Friction Conditioned PPO to investigate how different training approaches affect the robot's ability to walk across varying ground friction conditions, and to determine which approach performed better.

![Walking success across different friction values](figures/walking_success_by_friction.png)

## What I tried

* **Original PPO:** trained the Ant on the default ground. (Friction coefficient is `1.0`)
* **Random friction:** changed ground friction between `0.3` and `2.0` each episode.
* **Friction as an input:** trained with random friction again, but told the policy the current coefficient.
* **Wrong friction test:** kept the real ground at `2.0` and deliberately gave the policy the wrong value.

I used 600,000 training steps for the compared trained policies and tested them with 20 evaluation seeds per friction setting. To count as a successful walk, the Ant had to finish 1,000 steps and average at least `0.5 m/s` forward speed.

## A couple of interesting results

| PPO policy | Friction 0.3 | Friction 1.0 | Friction 2.0 |
|---|---:|---:|---:|
| Original | 100% | 75% | 45% |
| Random friction, seed 42 | 50% | 25% | 5% |
| Friction as input, seed 42 | 85% | 70% | 40% |

Numbers are walking success rates across 20 episodes. Other training runs are included in the figure and `results/terrain_summary.csv`.

At high friction, the friction conditioned Ant travelled **15.7 m further on average** than the unconditioned random friction Ant in a paired comparison. It covered more distance on **15 of 20** matching seeds.

![Test with incorrect friction information](figures/incorrect_friction_test.png)

With actual ground friction fixed at `2.0`, walking success dropped from **40%** when the policy was told `2.0`, to **10%** when told `0.3`, and **5%** when told `1.0`. That suggests the network learnt to use the extra friction input.

One thing that surprised me was that the original PPO policy still had slightly better walking success than the friction conditioned version. Randomising friction did not automatically make the robot more robust.

## Code

The main files are:

* `train_ant.py`, basic PPO training on Ant.
* `friction_wrapper.py`, randomises floor friction.
* `friction_observation_wrapper.py`, randomises friction and adds its value to observations.
* `train_ant_from_scratch.py` and `train_friction_conditioned.py`, the two seed 42 training runs.
* `evaluate_all_friction.py`, evaluates the conditioned policy at three fixed friction values.
* `test_incorrect_friction.py`, tests deliberately incorrect friction observations.
* `paired_analysis.py`, compares high friction runs using per episode CSV files.
* `analysis/plot_results.py`, regenerates the summary figures from `results/`.

Install dependencies with `python -m pip install -r requirements.txt`. Run training scripts from the repository folder. The evaluation scripts need the saved PPO model files (`.zip`), which aren't included because they are generated locally. The paired analysis also needs the original per episode CSV files, which aren't included in this upload. The summary figures and aggregate results **are** included.

## What I learnt

This was mainly about understanding PPO, Gymnasium environments, changing MuJoCo physics correctly, comparing trained policies fairly, and checking whether an extra observation actually influences a network.

It's a learning milestone, not a finished research paper. The comparisons use a small number of training runs and cannot show that one training approach is generally better.
