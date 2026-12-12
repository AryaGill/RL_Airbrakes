from dataclasses import dataclass
from math import log1p


TIME_STEP = 0.02  # s
GRAVITY = 9.81  # m/s²
TARGET_ALTITUDE = 3048.0 # m 
MAX_STEPS = 2000 # 40 s

BASE_CDA = 0.008793 # fully retrated
MAX_CDA = 0.014228572 # fully extended
MASS = 25.62 # kg
AIR_DENSITY = 1.225 # kg/m³


@dataclass(frozen=True)
class FlightState: 
    altitude: float
    velocity: float

def vertical_acceleration(
    state: FlightState, deployment: float, *, drag_scale: float = 1.0,
) -> float:
    """Return vertical acceleration in m/s² given the current flight state and airbrake deployment during upward coast."""
    cda = drag_scale * (BASE_CDA + (MAX_CDA - BASE_CDA) * deployment)
    drag_force = 0.5 * AIR_DENSITY * cda * state.velocity ** 2
    return -GRAVITY - drag_force / MASS

def step(
    state: FlightState, deployment: float, dt: float = TIME_STEP, *, drag_scale: float = 1.0,
) -> tuple[FlightState, bool]:
    """Return the next flight state and whether it reached apogee."""
    if not 0.0 <= deployment <= 1.0:
        raise ValueError(f"Deployment must be between 0 and 1, got {deployment}")
    if dt <= 0.0:
        raise ValueError(f"Time step must be positive, got {dt}")
    if state.velocity <= 0.0: 
        return state, True

    acceleration = vertical_acceleration(state, deployment, drag_scale=drag_scale)

    # Shorten the final step to end at zero upward velocity
    time_to_apogee = -state.velocity / acceleration
    reached_apogee = time_to_apogee <= dt
    elapsed = min(dt, time_to_apogee)

    altitude = state.altitude + state.velocity * elapsed + 0.5 * acceleration * elapsed ** 2
    velocity = 0.0 if reached_apogee else state.velocity + acceleration * elapsed

    return FlightState(altitude, velocity), reached_apogee

def projected_apogee(state: FlightState, deployment: float) -> float:
    """Estimate apogee if the current deployment holds through the rest of the coast."""
    cda = BASE_CDA + (MAX_CDA - BASE_CDA) * deployment
    drag = 0.5 * AIR_DENSITY * cda / MASS
    return state.altitude + log1p(drag * state.velocity**2 / GRAVITY) / (2 * drag)


def simulate_fixed_deployment(initial_state: FlightState, deployment: float) -> float:
    """Return the apogee altitude in meters for a fixed airbrake deployment during upward coast."""
    state = initial_state

    for _ in range(MAX_STEPS):
        state, reached_apogee = step(state, deployment)
        if reached_apogee:
            return state.altitude

    raise RuntimeError(f"Simulation did not reach apogee within {MAX_STEPS} steps")

if __name__ == "__main__":
    initial_state = FlightState(altitude=700.8, velocity=300.41)

    no_brakes = simulate_fixed_deployment(initial_state, deployment=0.0)
    full_brakes = simulate_fixed_deployment(initial_state, deployment=1.0)

    print(f"Apogee with no brakes: {no_brakes:.2f} m")
    print(f"Apogee with full brakes: {full_brakes:.2f} m")
    print(f"Target altitude: {TARGET_ALTITUDE:.2f} m")
