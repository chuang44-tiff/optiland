"""Module-level fake envs for spawned pool workers (a spawned worker unpickles the factory by module name).

Triggers: reset: task "hang" -> MeasureHang, "badref" -> ReferenceMeasureFailed, "boom" -> ValueError.
step: text containing HANG -> MeasureHang, BOOM -> ValueError. final: round text XFIN -> MeasureHang, XERR -> KeyError.
"""
from optivibe_gym.env import MeasureHang
from optivibe_gym.task_start import ReferenceMeasureFailed

from optivibe_trainer.fake_env import FakeEnv


class TriggerEnv(FakeEnv):
    def reset(self, task_id, mode="design", seed=0):
        if task_id == "hang":
            raise MeasureHang("reference hung")
        if task_id == "badref":
            raise ReferenceMeasureFailed(task_id, "no_trace")
        if task_id == "boom":
            raise ValueError("reset bug")
        self.flag = ""
        return super().reset(task_id, mode, seed)

    def step(self, model_text):
        if "HANG" in model_text:
            raise MeasureHang("step hung")
        if "BOOM" in model_text:
            raise ValueError("bad lens")
        self.flag = model_text
        return super().step(model_text)

    def final_reward(self):
        if "XFIN" in self.flag:
            raise MeasureHang("final hung")
        if "XERR" in self.flag:
            raise KeyError("baseline")
        return super().final_reward()
