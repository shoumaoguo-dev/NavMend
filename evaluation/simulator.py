"""One Habitat environment per run. Import the NaVILA task registry lazily."""
from pathlib import Path
import random

import numpy as np


def make_environment(upstream, data, settings, manifest):
    import habitat
    import torch
    from habitat_extensions.config.default import get_extended_config

    task_path = Path(upstream) / "evaluation/habitat_extensions/config" / settings["task"]
    cfg = get_extended_config(str(task_path))
    cfg.defrost()
    cfg.DATASET.SPLIT = settings["split"]
    cfg.DATASET.NUM_CHUNKS = 1
    cfg.DATASET.CHUNK_IDX = 0
    cfg.DATASET.SCENES_DIR = str(data / "scene_datasets")
    folder = data / "datasets" / settings["folder"] / settings["split"]
    cfg.DATASET.DATA_PATH = str(folder / settings["annotations"])
    cfg.DATASET.EPISODES_ALLOWED = [row["episode_id"] for row in manifest]
    if settings["dataset"] == "rxr":
        cfg.DATASET.ROLES = ["guide"]
        cfg.DATASET.LANGUAGES = ["en-US"]
        cfg.SIMULATOR.AGENT_0.HEIGHT = settings["agent_height_m"]
        cfg.SIMULATOR.AGENT_0.RADIUS = settings["agent_radius_m"]

    cfg.ENVIRONMENT.ITERATOR_OPTIONS.SHUFFLE = False
    cfg.ENVIRONMENT.ITERATOR_OPTIONS.GROUP_BY_SCENE = False
    cfg.ENVIRONMENT.ITERATOR_OPTIONS.MAX_SCENE_REPEAT_STEPS = -1
    cfg.ENVIRONMENT.MAX_EPISODE_STEPS = settings["max_steps"]
    # Read instruction text from the episode. No oracle task sensors are needed.
    cfg.TASK.SENSORS = []
    cfg.TASK.NDTW.SPLIT = cfg.DATASET.SPLIT
    cfg.TASK.NDTW.GT_PATH = str(folder / settings["ground_truth"])
    for measure in (cfg.TASK, cfg.TASK.SUCCESS, cfg.TASK.ORACLE_SUCCESS, cfg.TASK.NDTW):
        measure.SUCCESS_DISTANCE = float(settings["success_distance_m"])
    cfg.freeze()
    random.seed(cfg.SEED)
    np.random.seed(cfg.SEED)
    torch.manual_seed(cfg.SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    dataset = habitat.make_dataset(cfg.DATASET.TYPE, config=cfg.DATASET)
    by_id = {str(episode.episode_id): episode for episode in dataset.episodes}
    if len(by_id) != len(manifest) or len(dataset.episodes) != len(manifest):
        raise ValueError("Habitat did not load the requested episode set")
    dataset.episodes = [by_id[row["episode_id"]] for row in manifest]
    return HabitatEpisodeStream(habitat.Env(config=cfg, dataset=dataset))


class HabitatEpisodeStream:
    def __init__(self, env):
        self.env = env

    @property
    def episode(self):
        return self.env.current_episode

    @property
    def done(self):
        return self.env.episode_over

    def reset(self):
        return self.env.reset()

    def step(self, action):
        return self.env.step(action=action)

    def metrics(self):
        return self.env.get_metrics()

    def close(self):
        self.env.close()

    def pose(self):
        """Read simulator ground truth after each action, for diagnostics only."""
        from habitat.tasks.utils import cartesian_to_polar
        from habitat.utils.geometry_utils import quaternion_rotate_vector

        state = self.env.sim.get_agent_state()
        heading = quaternion_rotate_vector(state.rotation.inverse(), np.array([0, 0, -1]))
        yaw = np.rad2deg(cartesian_to_polar(-heading[2], heading[0])[1])
        return {"position": state.position.tolist(), "yaw_deg": float((yaw + 180) % 360 - 180)}
