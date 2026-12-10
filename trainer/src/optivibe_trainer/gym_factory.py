"""Picklable factory for the real optivibe_gym Env, for env_pool workers (spawned processes).

Tasks are loaded once per worker process and shared by every Env that worker creates.
"""
_TASKS = {}


def make_gym_env(data_dir, smoke=True, max_edit_rounds=5, max_edit_cost=3, cache_dir=None, task_ids=None):
    try:
        from optivibe_gym.env import Env, EnvConfig
    except ImportError as exc:
        raise ImportError("optivibe_gym is not installed. From the repo root: pip install . ./gym "
                          "\"./trainer[vllm]\" (optiland fork first, then gym, then trainer)") from exc
    from optivibe_gym.patent_loader import load_dataset
    from optivibe_gym.scoring import ScoreConfig

    key = (str(data_dir), tuple(task_ids) if task_ids else None)
    if key not in _TASKS:
        rows = load_dataset(data_dir)
        if task_ids:
            keep = set(task_ids)
            rows = [r for r in rows if r.id in keep]
        _TASKS[key] = rows
    return Env(tasks=_TASKS[key], score_config=ScoreConfig.smoke() if smoke else ScoreConfig(),
               config=EnvConfig(max_edit_rounds=max_edit_rounds, max_edit_cost=max_edit_cost), cache_dir=cache_dir)
