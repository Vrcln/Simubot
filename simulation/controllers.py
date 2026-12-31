"""Baseline grip controllers. They see only the sensed slip speed, never mass, friction or pose."""


class FixedForce:
    def __init__(self, force):
        self.force = force

    def reset(self):
        pass

    def __call__(self, slip_speed, dt):
        return self.force


class SlipReactive:
    """Start gently; raise the force for as long as slip is sensed. Never relaxes."""

    def __init__(self, initial=0.5, rate=40.0, threshold=0.012, max_force=20.0):
        self.initial, self.rate = initial, rate          # N, N/s
        self.threshold, self.max_force = threshold, max_force  # m/s, N
        self.reset()

    def reset(self):
        self.force = self.initial

    def __call__(self, slip_speed, dt):
        if slip_speed > self.threshold:
            self.force = min(self.force + self.rate * dt, self.max_force)
        return self.force
