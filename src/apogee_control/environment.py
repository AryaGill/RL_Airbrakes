from math import expm1, isfinite

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from apogee_control import simulator

# Start every episode from a fixed state
INITIAL_STATE = simulator.FlightState(altitude=700.8, velocity=300.41)

# Scale observations for agent. Simulator still uses SI units
ALTITUDE_SCALE = 1000.0 # m
SPEED_SCALE = 300 # m/s
DEPLOYMENT_PENALTY = 0
MAX_DEPLOYMENT_CHANGE = 0.05  # Hard cap on deployment change per simulator step.
DEPLOYMENT_RESPONSE_SECONDS = 0.28
DEPLOYMENT_BLEND = -expm1(-simulator.TIME_STEP / DEPLOYMENT_RESPONSE_SECONDS)
PROJECTED_ERROR_WEIGHT = 0.02

class ApogeeEnv(gym.Env):
    def __init__(
        self,
        max_steps: int = simulator.MAX_STEPS,
        *,
        altitude_offsets_m: tuple[float, float] = (0.0, 0.0),
        speed_offsets_mps: tuple[float, float] = (0.0, 0.0),
        drag_scale_range: tuple[float, float] = (1.0, 1.0),
    ):
        super().__init__()

        # The action is the airbrake deployment fraction.
        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(1,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32
        )
        self.max_steps = max_steps
        self.altitude_offsets_m = altitude_offsets_m
        self.speed_offsets_mps = speed_offsets_mps
        minimum_scale, maximum_scale = drag_scale_range
        if not 0.0 < minimum_scale <= maximum_scale or not isfinite(maximum_scale):
            raise ValueError("Drag scales must be finite, positive, and ordered")
        self.drag_scale_range = drag_scale_range

    def _observation(self):
        """Build the five inputs the agent receives at each step."""

        acceleration = simulator.vertical_acceleration(
            self.state, self.deployment, drag_scale=self.drag_scale,
        )
        return np.array([
            self.state.altitude / ALTITUDE_SCALE,
            self.state.velocity / SPEED_SCALE,
            acceleration / simulator.GRAVITY,
            self.deployment,
            simulator.TARGET_ALTITUDE / ALTITUDE_SCALE
        ],
        dtype=np.float32
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.state = INITIAL_STATE
        if self.altitude_offsets_m != (0.0, 0.0) or self.speed_offsets_mps != (0.0, 0.0):
            self.state = simulator.FlightState(
                altitude=INITIAL_STATE.altitude + self.np_random.uniform(*self.altitude_offsets_m),
                velocity=INITIAL_STATE.velocity + self.np_random.uniform(*self.speed_offsets_mps),
            )
        self.deployment = 0.0
        self.steps = 0
        minimum_scale, maximum_scale = self.drag_scale_range
        self.drag_scale = minimum_scale
        if minimum_scale != maximum_scale:
            self.drag_scale = self.np_random.uniform(minimum_scale, maximum_scale)
        return self._observation(), {}

    def step(self, action):
        requested = float(action[0])
        filtered = self.deployment + DEPLOYMENT_BLEND * (requested - self.deployment)
        deployment = float(np.clip(
            filtered,
            max(0.0, self.deployment - MAX_DEPLOYMENT_CHANGE),
            min(1.0, self.deployment + MAX_DEPLOYMENT_CHANGE),
        ))

        # Charge the brake movement
        reward = -DEPLOYMENT_PENALTY * abs(deployment - self.deployment)

        self.state, terminated = simulator.step(self.state, deployment, drag_scale=self.drag_scale)
        self.deployment = deployment
        self.steps += 1

        # Apogee ends flight. Step cap cuts short a flight still in progress
        truncated = self.steps >= self.max_steps and not terminated

        info = {}

        if terminated:
            # Score the final miss as a fraction of the target.
            apogee = self.state.altitude
            error = abs(apogee - simulator.TARGET_ALTITUDE)
            reward -= error / simulator.TARGET_ALTITUDE
            info = {"apogee": apogee, "error": error}
        else:
            # Shape the reward using the nominal drag model, without the sampled drag scale.
            projection = simulator.projected_apogee(self.state, self.deployment)
            projected_error = abs(projection - simulator.TARGET_ALTITUDE)
            reward -= PROJECTED_ERROR_WEIGHT * (projected_error / simulator.TARGET_ALTITUDE)

        return self._observation(), reward, terminated, truncated, info

if __name__ == "__main__":
    env = ApogeeEnv()

    # Check each constant command against its expected ramp from zero.
    for label, command in (("No Brakes", 0.0), ("Full Brake Command", 1.0)):
        env.reset()
        action = np.array([command], dtype=np.float32)
        expected_state = INITIAL_STATE
        expected_deployment = 0.0

        while True:
            _, _, terminated, truncated, info = env.step(action)
            expected_deployment += min(
                MAX_DEPLOYMENT_CHANGE,
                DEPLOYMENT_BLEND * (command - expected_deployment),
            )
            np.testing.assert_allclose(env.deployment, expected_deployment)
            expected_state, expected_terminated = simulator.step(expected_state, expected_deployment)
            assert terminated == expected_terminated
            if truncated: 
                raise RuntimeError(f"Simulation did not reach apogee within {env.max_steps} steps")
            if terminated:
                np.testing.assert_allclose(info["apogee"], expected_state.altitude)
                print(f"{label} apogee: {info['apogee']:.2f} m, error: {info['error']:.2f} m")
                break
