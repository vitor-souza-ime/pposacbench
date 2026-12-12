"""Explicit benchmark configuration shared by the training scripts."""

ENV_ID = "Humanoid-v4"
DEFAULT_TIMESTEPS = 1_000_000
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
DEFAULT_EVAL_FREQ = 50_000
DEFAULT_CHECKPOINT_EVAL_EPISODES = 5
DEFAULT_FINAL_EVAL_EPISODES = 20
EVAL_SEED_BASE = 100_000

# The same hidden-layer widths and activation are used for PPO and SAC.
HIDDEN_LAYERS = (256, 256)

PPO_PARAMETERS = {
    "learning_rate": 3e-4,
    "n_steps": 2048,
    "batch_size": 256,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.0,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
}

SAC_PARAMETERS = {
    "learning_rate": 3e-4,
    "buffer_size": 1_000_000,
    "learning_starts": 10_000,
    "batch_size": 256,
    "tau": 0.005,
    "gamma": 0.99,
    "train_freq": 1,
    "gradient_steps": 1,
    "ent_coef": "auto",
    "target_entropy": "auto",
}
