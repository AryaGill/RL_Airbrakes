# PPO Airbrake Experiments

This project compares PPO policies for controlling a simulated rocket's apogee using airbrakes.

## Files

- `project.ipynb` — runnable experiments, evaluation plots, and results.
- `project.html` — exported notebook with saved outputs.
- `FinalReport.pdf` — final project report.
- `models/baseline.zip` — policy trained with fixed conditions.
- `models/varying_drag.zip` — policy trained with varying drag.
- `models/varying_burnout.zip` — policy trained with varying burnout conditions.
- `models/ppo_apogee_direct.zip` — earlier direct-training checkpoint.
- `src/train.py` — training, evaluation, and plotting helpers.
- `src/apogee_control/environment.py` — Gymnasium environment and reward.
- `src/apogee_control/simulator.py` — rocket coast dynamics simulator.
- `.gitignore` — excludes local environments, caches, and editor files.

## Running the notebook

From this directory, use Python 3.12 and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install jupyter ipykernel numpy matplotlib gymnasium stable-baselines3 torch
jupyter notebook project.ipynb
```

Run the cells from top to bottom with this directory as the working directory. The included models are loaded without training; if a checkpoint is missing, the notebook trains a replacement, which takes longer than one minute. The notebook has been checked using Python 3.12.13, Gymnasium 1.4.0, and Stable-Baselines3 2.9.2.
