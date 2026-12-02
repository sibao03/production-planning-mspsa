"""Source-faithful Python port of the TpMax discrete-event simulation.

This module ports the simulation logic in the authors' ``TpMax.cpp`` and
``TpMax.java`` files.  It intentionally does not include their ranking-and-
selection procedures.

The default experiment has three exponential-service stages, positive integer
rates summing to 20, and two positive integer capacities summing to 20.  A
replication generates all job-by-stage service times in job-major order from
one MRG32k3a stream, applies the original exit-time recurrence, discards the
first 2,000 departures, and measures throughput over the next 50.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import fmean, variance
from typing import Iterable, Sequence

import numpy as np


DEFAULT_SEED = (12345, 12345, 12345, 12345, 12345, 12345)


class MRG32k3a:
    """Minimal MRG32k3a stream used by the authors' RngStream classes."""

    M1 = 4_294_967_087
    M2 = 4_294_944_443
    A12 = 1_403_580
    A13N = 810_728
    A21 = 527_612
    A23N = 1_370_589
    NORM = 1.0 / (M1 + 1.0)

    def __init__(self, seed: Sequence[int] = DEFAULT_SEED) -> None:
        self.set_seed(seed)

    @classmethod
    def _validate_seed(cls, seed: Sequence[int]) -> tuple[int, ...]:
        if len(seed) != 6:
            raise ValueError("MRG32k3a seed must contain six integers")
        state = tuple(int(value) for value in seed)
        if any(int(value) != value for value in seed):
            raise ValueError("MRG32k3a seed values must be integers")
        if any(value < 0 or value >= cls.M1 for value in state[:3]):
            raise ValueError("first three seed values must lie in [0, M1)")
        if any(value < 0 or value >= cls.M2 for value in state[3:]):
            raise ValueError("last three seed values must lie in [0, M2)")
        if state[:3] == (0, 0, 0) or state[3:] == (0, 0, 0):
            raise ValueError("neither three-number MRG component may be all zero")
        return state

    def set_seed(self, seed: Sequence[int]) -> None:
        self._state = list(self._validate_seed(seed))

    @property
    def state(self) -> tuple[int, ...]:
        return tuple(self._state)

    def random(self) -> float:
        """Return the next U(0,1) value using the original U01 recurrence."""

        p1 = (self.A12 * self._state[1] - self.A13N * self._state[0]) % self.M1
        self._state[0], self._state[1], self._state[2] = (
            self._state[1],
            self._state[2],
            p1,
        )

        p2 = (self.A21 * self._state[5] - self.A23N * self._state[3]) % self.M2
        self._state[3], self._state[4], self._state[5] = (
            self._state[4],
            self._state[5],
            p2,
        )

        difference = p1 - p2
        if difference <= 0:
            difference += self.M1
        return difference * self.NORM

    def exponential(self, rate: float) -> float:
        """Generate an exponential variate with the authors' rate convention."""

        rate = float(rate)
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("exponential rate must be finite and positive")
        return -math.log(self.random()) / rate


@dataclass(frozen=True)
class TpMaxReplication:
    design: tuple[float, float, float, int, int]
    throughput: float
    burnin_departures: int
    measured_departures: int
    burnin_end_time: float
    measurement_end_time: float
    initial_rng_state: tuple[int, ...]
    final_rng_state: tuple[int, ...]

    @property
    def measurement_time(self) -> float:
        return self.measurement_end_time - self.burnin_end_time


@dataclass(frozen=True)
class TpMaxEstimate:
    design: tuple[float, float, float, int, int]
    mean: float
    sample_variance: float
    replications: int
    values: tuple[float, ...]
    initial_rng_state: tuple[int, ...]
    final_rng_state: tuple[int, ...]


def seed_from_scalar(seed: int) -> tuple[int, ...]:
    """Repeat one valid positive integer as the six-component source seed."""

    value = int(seed)
    if value != seed or value <= 0:
        raise ValueError("scalar seed must be a positive integer")
    return MRG32k3a._validate_seed((value,) * 6)


def number_of_systems(resource_budget: int = 20) -> int:
    """Return the authors' number of positive exact-allocation alternatives."""

    rb = int(resource_budget)
    if rb != resource_budget or rb < 3:
        raise ValueError("resource_budget must be an integer of at least three")
    return math.comb(rb - 1, 2) * (rb - 1)


def index_to_design(system_id: int, resource_budget: int = 20) -> tuple[int, ...]:
    """Port the authors' Idx2System_Disc mapping exactly."""

    rb = int(resource_budget)
    system_id = int(system_id)
    if not 0 <= system_id < number_of_systems(rb):
        raise ValueError("system_id is outside the design space")

    rr = rb * 2 - 3
    n = system_id // (rb - 1) + 1
    b2 = system_id % (rb - 1) + 1
    b3 = rb - b2
    r1 = math.ceil((rr - math.sqrt(rr * rr - 8.0 * n)) / 2.0)
    r2 = rb - 1 + (n - (rr - r1) * r1 // 2) - r1
    r3 = rb - r1 - r2
    return r1, r2, r3, b2, b3


def design_to_index(design: Sequence[int], resource_budget: int = 20) -> int:
    """Return the source system ID for a feasible integer design."""

    target = tuple(int(value) for value in design)
    if len(target) != 5 or any(int(value) != value for value in design):
        raise ValueError("design must contain five integers")
    for system_id in range(number_of_systems(resource_budget)):
        if index_to_design(system_id, resource_budget) == target:
            return system_id
    raise ValueError("design is not in the exact-allocation design space")


def validate_design(
    design: Sequence[int | float],
    *,
    require_integer_rates: bool = True,
    resource_budget: int = 20,
) -> tuple[float, float, float, int, int]:
    """Validate a TpMax design without changing its buffer interpretation."""

    if len(design) != 5:
        raise ValueError("design must contain three rates and two capacities")
    rates = tuple(float(value) for value in design[:3])
    buffers = tuple(int(value) for value in design[3:])
    if any(not math.isfinite(rate) or rate <= 0 for rate in rates):
        raise ValueError("service rates must be finite and positive")
    if require_integer_rates and any(int(rate) != rate for rate in rates):
        raise ValueError("source-faithful baseline rates must be integers")
    if any(int(value) != value or int(value) <= 0 for value in design[3:]):
        raise ValueError("capacities must be positive integers")
    if not math.isclose(sum(rates), resource_budget, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("service rates must sum to the resource budget")
    if sum(buffers) != resource_budget:
        raise ValueError("capacities must sum to the resource budget")
    return rates[0], rates[1], rates[2], buffers[0], buffers[1]


def generate_service_times(
    rates: Sequence[float],
    jobs: int,
    stream: MRG32k3a,
) -> np.ndarray:
    """Generate the original job-major service-time matrix."""

    rates = tuple(float(rate) for rate in rates)
    if len(rates) != 3:
        raise ValueError("rates must contain three values")
    if jobs < 1:
        raise ValueError("jobs must be positive")
    service_times = np.empty((jobs, 3), dtype=float)
    for job in range(jobs):
        for stage in range(3):
            service_times[job, stage] = stream.exponential(rates[stage])
    return service_times


def calculate_exit_times(
    service_times: np.ndarray,
    buffers: Sequence[int],
) -> np.ndarray:
    """Apply the TpMax.cpp/TpMax.java exit-time recurrence literally."""

    service_times = np.asarray(service_times, dtype=float)
    if service_times.ndim != 2 or service_times.shape[1] != 3:
        raise ValueError("service_times must have shape (jobs, 3)")
    if np.any(~np.isfinite(service_times)) or np.any(service_times <= 0):
        raise ValueError("all service times must be finite and positive")
    if len(buffers) != 2 or any(int(value) != value or value <= 0 for value in buffers):
        raise ValueError("buffers must contain two positive integers")

    b2, b3 = (int(value) for value in buffers)
    jobs = service_times.shape[0]
    exit_times = np.zeros((3, jobs + 1), dtype=float)

    for i in range(1, jobs + 1):
        service = service_times[i - 1, 0]
        ready = exit_times[0, i - 1] + service
        downstream_space_time = exit_times[1, max(0, i - b2)]
        if downstream_space_time <= ready:
            exit_times[0, i] = ready
        else:
            exit_times[0, i] = downstream_space_time

        # The original code is written for a general number of stages.  With
        # three stages this loop calculates departures from Machine 2 only.
        j = 2
        service = service_times[i - 1, j - 1]
        if exit_times[j - 1, i - 1] > exit_times[j - 2, i]:
            ready = exit_times[j - 1, i - 1] + service
        else:
            ready = exit_times[j - 2, i] + service
        downstream_space_time = exit_times[j, max(0, i - b3)]
        if downstream_space_time <= ready:
            exit_times[j - 1, i] = ready
        else:
            exit_times[j - 1, i] = downstream_space_time

        service = service_times[i - 1, 2]
        if exit_times[2, i - 1] <= exit_times[1, i]:
            exit_times[2, i] = exit_times[1, i] + service
        else:
            exit_times[2, i] = exit_times[2, i - 1] + service

    return exit_times


def run_replication(
    design: Sequence[int | float],
    *,
    seed: int | Sequence[int] = DEFAULT_SEED,
    stream: MRG32k3a | None = None,
    burnin_departures: int = 2000,
    measured_departures: int = 50,
    require_integer_rates: bool = True,
) -> TpMaxReplication:
    """Run one source-faithful TpMax replication."""

    design = validate_design(design, require_integer_rates=require_integer_rates)
    if burnin_departures < 0 or measured_departures < 1:
        raise ValueError("invalid burn-in or measurement count")
    if stream is not None and seed != DEFAULT_SEED:
        raise ValueError("provide either stream or seed, not both")
    if stream is None:
        resolved_seed = seed_from_scalar(seed) if isinstance(seed, int) else tuple(seed)
        stream = MRG32k3a(resolved_seed)

    initial_state = stream.state
    jobs = burnin_departures + measured_departures
    service_times = generate_service_times(design[:3], jobs, stream)
    exit_times = calculate_exit_times(service_times, design[3:])
    burnin_time = float(exit_times[2, burnin_departures])
    end_time = float(exit_times[2, jobs])
    throughput = measured_departures / (end_time - burnin_time)
    return TpMaxReplication(
        design=design,
        throughput=float(throughput),
        burnin_departures=burnin_departures,
        measured_departures=measured_departures,
        burnin_end_time=burnin_time,
        measurement_end_time=end_time,
        initial_rng_state=initial_state,
        final_rng_state=stream.state,
    )


def run_replications(
    design: Sequence[int | float],
    replications: int,
    *,
    seed: int | Sequence[int] = DEFAULT_SEED,
    burnin_departures: int = 2000,
    measured_departures: int = 50,
    require_integer_rates: bool = True,
) -> TpMaxEstimate:
    """Run successive replications on one continuously advancing source stream."""

    if replications < 1:
        raise ValueError("replications must be positive")
    resolved_seed = seed_from_scalar(seed) if isinstance(seed, int) else tuple(seed)
    stream = MRG32k3a(resolved_seed)
    initial_state = stream.state
    values = tuple(
        run_replication(
            design,
            stream=stream,
            burnin_departures=burnin_departures,
            measured_departures=measured_departures,
            require_integer_rates=require_integer_rates,
        ).throughput
        for _ in range(replications)
    )
    return TpMaxEstimate(
        design=validate_design(design, require_integer_rates=require_integer_rates),
        mean=float(fmean(values)),
        sample_variance=float(variance(values)) if replications > 1 else math.nan,
        replications=replications,
        values=values,
        initial_rng_state=initial_state,
        final_rng_state=stream.state,
    )


def evaluate_system_id(
    system_id: int,
    *,
    replications: int = 1,
    seed: int | Sequence[int] = DEFAULT_SEED,
    resource_budget: int = 20,
) -> TpMaxEstimate:
    """Evaluate a source system ID without implementing ranking and selection."""

    design = index_to_design(system_id, resource_budget)
    return run_replications(design, replications, seed=seed)


__all__ = [
    "DEFAULT_SEED",
    "MRG32k3a",
    "TpMaxEstimate",
    "TpMaxReplication",
    "calculate_exit_times",
    "design_to_index",
    "evaluate_system_id",
    "generate_service_times",
    "index_to_design",
    "number_of_systems",
    "run_replication",
    "run_replications",
    "seed_from_scalar",
    "validate_design",
]
