"""Pulse-and-wait: raise the force one step, wait longer than the sensor delay, then check again."""
import run_probe as rp


class PulseAndWait:
    def __init__(self, gain=1.2, wait=0.04, threshold=0.012, initial=0.5, max_force=20.0):
        self.gain, self.wait, self.threshold = gain, wait, threshold
        self.initial, self.max_force = initial, max_force
        self.reset()

    def reset(self):
        self.force, self.cooldown = self.initial, 0.0

    def __call__(self, slip_speed, dt):
        self.cooldown -= dt
        if self.cooldown <= 0 and slip_speed > self.threshold:
            self.force = min(self.force * self.gain, self.max_force)
            self.cooldown = self.wait
        return self.force


print("running...", flush=True)
grid = [PulseAndWait(gain=g, wait=w) for g in (1.1, 1.2, 1.35, 1.5) for w in (0.024, 0.04, 0.06)]
best = max(grid, key=lambda c: rp.evaluate(rp.model, c, *rp.tune_set)[0])
print(f"best settings: gain={best.gain}, wait={best.wait}")

print("controller       success  dropped  broken")
for name, controller in (("slip_reactive", rp.SlipReactive()), ("pulse_and_wait", best)):
    s, d, b = rp.evaluate(rp.model, controller, *rp.test_set)
    print(f"{name:15s} {s:8.1%} {d:8.1%} {b:7.1%}")
