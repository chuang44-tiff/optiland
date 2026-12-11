"""A stand-in for optivibe_gym's environment, with the same contract, for testing the trainer without optiland.

Toy task: the model must answer with a number; the score is closeness to a hidden target that depends on
(task_id, seed). The report tells the model whether to go higher or lower, so a policy that reads the report
and edits its answer earns more than one that guesses. That gives a learnable multi-turn signal.
"""
import random
import re

NUM = re.compile(r"-?\d+(?:\.\d+)?")


class FakeEnv:
    def __init__(self, round_cost=0.02, lo=0, hi=100):
        self.round_cost, self.lo, self.hi = round_cost, lo, hi

    def reset(self, task_id, mode="design", seed=0):
        self.target = random.Random(f"{task_id}:{seed}").randint(self.lo, self.hi)
        self.rounds, self.last_score, self.done = 0, -1.0, False
        self.mode = mode
        # bare key=value text, like the gym's fallback reports: no prose for the model to learn from
        return f"task={task_id} answer=integer range={self.lo}..{self.hi} stop=DONE"

    def step(self, model_text):
        self.rounds += 1
        if "DONE" in model_text:
            self.done = True
            return {"report_text": "", "done": True, "score_breakdown": {"score": self.last_score}}
        m = NUM.search(model_text)
        if not m:
            self.last_score = -1.0
            return {"report_text": "score=-1 issue=no_integer", "done": False, "score_breakdown": {"score": -1.0}}
        guess = float(m.group())
        self.last_score = 1.0 - min(abs(guess - self.target) / (self.hi - self.lo), 1.0)
        hint = "correct" if guess == self.target else ("higher" if guess < self.target else "lower")
        return {"report_text": f"score={self.last_score:.3f} direction={hint}", "done": guess == self.target,
                "score_breakdown": {"score": self.last_score}}

    def final_reward(self):
        return max(-1.0, min(1.2, self.last_score - self.round_cost * max(0, self.rounds - 1)))


class HangingFakeEnv(FakeEnv):
    """FakeEnv that hangs on demand, for pool-deadline tests: reset on task_id 'hang', step on text containing HANG."""

    def reset(self, task_id, mode="design", seed=0):
        if task_id == "hang":
            import time
            time.sleep(600)
        return super().reset(task_id, mode, seed)

    def step(self, model_text):
        if "HANG" in model_text:
            import time
            time.sleep(600)
        return super().step(model_text)
