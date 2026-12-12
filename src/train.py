from contextlib import contextmanager
from dataclasses import dataclass, replace
from math import expm1
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO

from apogee_control import environment, simulator


@dataclass(frozen=True)
class FlightSettings:
    burnout_altitude_m: float = environment.INITIAL_STATE.altitude
    burnout_speed_mps: float = environment.INITIAL_STATE.velocity
    target_altitude_m: float = simulator.TARGET_ALTITUDE
    base_cda: float = simulator.BASE_CDA
    max_cda: float = simulator.MAX_CDA
    mass_kg: float = simulator.MASS
    air_density: float = simulator.AIR_DENSITY
    gravity: float = simulator.GRAVITY
    max_deployment_change: float = environment.MAX_DEPLOYMENT_CHANGE
    deployment_penalty: float = environment.DEPLOYMENT_PENALTY
    projected_error_weight: float = environment.PROJECTED_ERROR_WEIGHT


@contextmanager
def _flight_environment(
    flight: FlightSettings,
    response_s: float,
    *,
    altitude_offsets_m: tuple[float, float] = (0.0, 0.0),
    speed_offsets_mps: tuple[float, float] = (0.0, 0.0),
    drag_scale_range: tuple[float, float] = (1.0, 1.0),
):
    with (
        patch.multiple(
            simulator,
            TARGET_ALTITUDE=flight.target_altitude_m,
            BASE_CDA=flight.base_cda,
            MAX_CDA=flight.max_cda,
            MASS=flight.mass_kg,
            AIR_DENSITY=flight.air_density,
            GRAVITY=flight.gravity,
        ),
        patch.multiple(
            environment,
            INITIAL_STATE=simulator.FlightState(flight.burnout_altitude_m, flight.burnout_speed_mps),
            DEPLOYMENT_BLEND=-expm1(-simulator.TIME_STEP / response_s),
            MAX_DEPLOYMENT_CHANGE=flight.max_deployment_change,
            DEPLOYMENT_PENALTY=flight.deployment_penalty,
            PROJECTED_ERROR_WEIGHT=flight.projected_error_weight,
        ),
        environment.ApogeeEnv(
            altitude_offsets_m=altitude_offsets_m,
            speed_offsets_mps=speed_offsets_mps,
            drag_scale_range=drag_scale_range,
        ) as env,
    ):
        yield env


def train_policy(
    flight: FlightSettings = FlightSettings(),
    *,
    response_s: float = environment.DEPLOYMENT_RESPONSE_SECONDS,
    total_timesteps: int = 32_768,
    n_steps: int = 1024,
    batch_size: int = 64,
    seed: int = 42,
    device: str = "cpu",
    gamma: float = 0.9999,
    verbose: int = 0,
    altitude_offsets_m: tuple[float, float] = (0.0, 0.0),
    speed_offsets_mps: tuple[float, float] = (0.0, 0.0),
    drag_scale_range: tuple[float, float] = (1.0, 1.0),
) -> PPO:
    with _flight_environment(
        flight, response_s,
        altitude_offsets_m=altitude_offsets_m,
        speed_offsets_mps=speed_offsets_mps,
        drag_scale_range=drag_scale_range,
    ) as env:
        policy = PPO(
            "MlpPolicy",
            env,
            n_steps=n_steps,
            batch_size=batch_size,
            seed=seed,
            device=device,
            gamma=gamma,
            verbose=verbose,
        )
        policy.learn(total_timesteps=total_timesteps)
    return policy


@dataclass
class _Rollout:
    apogee: float
    commands: list[float]
    deployments: list[float]
    initial_deployment: float


def _rollout(policy: PPO, flight: FlightSettings, response_s: float) -> _Rollout:
    with _flight_environment(flight, response_s) as env:
        observation, _ = env.reset()
        initial_deployment = env.deployment
        commands = []
        deployments = []

        while True:
            action, _ = policy.predict(observation, deterministic=True)
            observation, _, terminated, truncated, info = env.step(action)
            commands.append(float(action[0]))
            deployments.append(env.deployment)

            if truncated:
                raise RuntimeError(f"Simulation did not reach apogee within {env.max_steps} steps")
            if terminated:
                return _Rollout(info["apogee"], commands, deployments, initial_deployment)


def evaluate(
    policy: PPO,
    flight: FlightSettings = FlightSettings(),
    *,
    response_s: float = environment.DEPLOYMENT_RESPONSE_SECONDS,
):
    result = _rollout(policy, flight, response_s)
    error = abs(result.apogee - flight.target_altitude_m)
    print(f"Target:         {flight.target_altitude_m:,.2f} m")
    print(f"PPO apogee:     {result.apogee:,.2f} m")
    print(f"Absolute error: {error:,.2f} m")
    movement = 100 * np.abs(np.diff(result.deployments, prepend=result.initial_deployment))
    print(f"Largest applied move: {movement.max():.3f} percentage points")
    print(f"Total applied travel: {movement.sum():.3f} percentage points")

    time_edges = np.arange(len(result.deployments) + 1) * simulator.TIME_STEP
    command_percent = 100 * np.asarray(result.commands)
    deployment_percent = 100 * np.asarray(result.deployments)
    peak_percent = max(command_percent.max(), deployment_percent.max())

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.stairs(command_percent, time_edges, baseline=None, color="0.55",
              linestyle="--", label="PPO command")
    ax.stairs(deployment_percent, time_edges, baseline=None, color="tab:blue",
              label="Applied deployment")
    ax.set(
        title="PPO brake deployment during evaluation",
        xlabel="Time since burnout (s)",
        ylabel="Deployment (%)",
        ylim=(0, min(100, max(5, 1.1 * peak_percent))),
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.show()


def plot_altitude_sensitivity(
    policy: PPO,
    flight: FlightSettings,
    offsets_m: list[float],
    *,
    response_s: float = environment.DEPLOYMENT_RESPONSE_SECONDS,
):
    _plot_burnout_sensitivity(
        policy, flight, offsets_m, response_s,
        vary="altitude", label="altitude", unit="m",
    )


def plot_speed_sensitivity(
    policy: PPO,
    flight: FlightSettings,
    offsets_mps: list[float],
    *,
    response_s: float = environment.DEPLOYMENT_RESPONSE_SECONDS,
):
    _plot_burnout_sensitivity(
        policy, flight, offsets_mps, response_s,
        vary="speed", label="speed", unit="m/s",
    )


def _plot_burnout_sensitivity(
    policy: PPO,
    flight: FlightSettings,
    offsets: list[float],
    response_s: float,
    *,
    vary: str,
    label: str,
    unit: str,
):
    signed_errors_m = []
    for offset in offsets:
        if vary == "altitude":
            start = flight.burnout_altitude_m + offset
            case_flight = replace(flight, burnout_altitude_m=start)
        elif vary == "speed":
            start = flight.burnout_speed_mps + offset
            case_flight = replace(flight, burnout_speed_mps=start)
        else:
            raise ValueError(f"Unknown burnout variable: {vary}")
        result = _rollout(policy, case_flight, response_s)
        signed_error_m = result.apogee - flight.target_altitude_m
        signed_errors_m.append(signed_error_m)
        print(
            f"Start {start:.2f} {unit} ({offset:+g} {unit})  "
            f"Apogee {result.apogee:.2f} m  |  Error {signed_error_m:+.2f} m"
        )

    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    ax.axhline(0, color="0.55", linestyle="--", linewidth=1, label="Target apogee")
    ax.plot(offsets, signed_errors_m, marker="o", color="tab:blue")
    ax.set(
        title=f"Apogee error vs. burnout {label}",
        xlabel=f"Burnout {label} offset from nominal ({unit})",
        ylabel="Signed apogee error (m)",
        xticks=offsets,
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.show()


def plot_drag_sensitivity(
    policy: PPO,
    flight: FlightSettings,
    drag_scales: list[float],
    *,
    response_s: float = environment.DEPLOYMENT_RESPONSE_SECONDS,
):
    signed_errors_m = []
    for scale in drag_scales:
        case_flight = replace(
            flight, base_cda=scale * flight.base_cda, max_cda=scale * flight.max_cda,
        )
        result = _rollout(policy, case_flight, response_s)
        signed_error_m = result.apogee - flight.target_altitude_m
        signed_errors_m.append(signed_error_m)
        print(f"CdA {scale:.2f}×  |  Apogee {result.apogee:,.2f} m  |  Error {signed_error_m:+.2f} m")

    print(f"Mean absolute error across the sweep: {np.mean(np.abs(signed_errors_m)):.2f} m")

    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    ax.axhline(0, color="0.55", linestyle="--", linewidth=1, label="Target apogee")
    ax.plot(drag_scales, signed_errors_m, marker="o", color="tab:blue")
    ax.set(
        title="Apogee error vs. simulated drag",
        xlabel="CdA multiplier (1.00× = nominal)",
        ylabel="Signed apogee error (m)",
        xticks=drag_scales,
        xticklabels=[f"{scale:.2f}×" for scale in drag_scales],
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.show()


def main():
    checkpoint = Path("models/ppo_apogee_direct.zip")
    checkpoint.parent.mkdir(exist_ok=True)
    train_policy(verbose=1).save(checkpoint)
    print(f"Saved trained model to {checkpoint}")
    evaluate(PPO.load(checkpoint, device="cpu"))


if __name__ == "__main__":
    main()
