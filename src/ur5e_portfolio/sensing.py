"""Synthetic world-position sensing; not image-based object detection."""
from collections import deque
from dataclasses import dataclass, asdict
import numpy as np


@dataclass(frozen=True)
class SensorConfig:
    rate_hz: float = 100.0
    noise_std_m: float = 0.0
    latency_s: float = 0.0
    dropout_probability: float = 0.0
    max_age_s: float = 0.25
    seed: int = 0

    def __post_init__(self):
        vals = (self.rate_hz, self.noise_std_m, self.latency_s,
                self.dropout_probability, self.max_age_s)
        if not all(np.isfinite(v) for v in vals) or self.rate_hz <= 0 or self.max_age_s <= 0:
            raise ValueError('Sensor values must be finite; rate and maximum age positive')
        if self.noise_std_m < 0 or self.latency_s < 0 or not 0 <= self.dropout_probability <= 1:
            raise ValueError('Invalid noise, latency or dropout')

    def metadata(self):
        return asdict(self)


@dataclass(frozen=True)
class ObjectObservation:
    captured_s: float
    delivered_s: float
    position_m: tuple
    velocity_m_s: tuple

    def fresh(self, now, max_age_s):
        return 0 <= now - self.captured_s <= max_age_s + 1e-9


class PositionSensor:
    """Sample at fixed rate, corrupt positions, queue delivery, hold latest sample.

    The provider is the only truth access point. Velocity is a least-squares
    slope over up to 0.4 seconds of delivered position samples, not true velocity.
    Dropouts are independent per capture; delays are fixed, with no extrapolation.
    """
    def __init__(self, provider, config=None):
        self.provider = provider
        self.config = config or SensorConfig()
        self.rng = np.random.default_rng(self.config.seed)
        self.pending = deque()
        self.history = deque()
        self.latest = None
        self.next_capture_s = 0.0
        self.captures = self.dropped = 0

    def observe(self, now):
        # No invented historical samples if the caller skips time steps.
        if now + 1e-9 >= self.next_capture_s:
            self.next_capture_s = (np.floor((now + 1e-9) * self.config.rate_hz) + 1) / self.config.rate_hz
            self.captures += 1
            if self.rng.random() < self.config.dropout_probability:
                self.dropped += 1
            else:
                p = np.asarray(self.provider(), dtype=float).copy()
                if p.shape != (3,) or not np.all(np.isfinite(p)):
                    raise ValueError('Position provider must return a finite world xyz vector')
                p += self.rng.normal(0, self.config.noise_std_m, 3)
                self.pending.append((now, now + self.config.latency_s, p))
        while self.pending and self.pending[0][1] <= now + 1e-9:
            captured, delivered, p = self.pending.popleft()
            self.history.append((captured, p))
            while len(self.history) > 1 and captured - self.history[0][0] > 0.4 + 1e-9:
                self.history.popleft()
            velocity = np.zeros(3)
            if len(self.history) >= 2:
                t = np.array([h[0] for h in self.history]); t -= t.mean()
                positions = np.array([h[1] for h in self.history])
                velocity = t @ positions / (t @ t)
            self.latest = ObjectObservation(float(captured), float(delivered), tuple(p), tuple(velocity))
        return self.latest


def noisy_config(seed=0):
    return SensorConfig(rate_hz=20, noise_std_m=0.001, latency_s=0.08,
                        dropout_probability=0.1, max_age_s=0.25, seed=seed)
