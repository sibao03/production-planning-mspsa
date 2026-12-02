"""Module 4: final inspection with deterministic or stochastic outcomes."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from common_data import ModelMode, ProductKey, SimulationConfig, component_rng
from outsourcing import OutsourcingJobResult


@dataclass(frozen=True)
class InspectionRequirement:
    product_id: str
    version: str
    inspection_method: str
    inspection_time_per_part: float
    setup_time: float
    pass_probability: float
    rework_probability: float
    scrap_probability: float
    inspection_cost_per_part: float = 0.0
    fixed_inspection_cost: float = 0.0

    @property
    def product_key(self) -> ProductKey:
        return ProductKey(self.product_id, self.version)


@dataclass(frozen=True)
class InspectionJobResult:
    order_id: str
    product_id: str
    version: str
    inspection_method: str
    inspected_quantity: int
    passed_quantity: int
    rework_quantity: int
    scrap_quantity: int
    inspection_arrival_time: float | None
    inspection_start_time: float | None
    inspection_completion_time: float | None
    inspection_duration: float
    inspection_cost: float
    completed_within_horizon: bool

    @property
    def accepted_quantity(self) -> int:
        return self.passed_quantity


@dataclass(frozen=True)
class Module4Result:
    jobs: tuple[InspectionJobResult, ...]

    @property
    def total_inspected_quantity(self) -> int:
        return sum(item.inspected_quantity for item in self.jobs)

    @property
    def total_passed_quantity(self) -> int:
        return sum(item.passed_quantity for item in self.jobs)

    @property
    def total_rework_quantity(self) -> int:
        return sum(item.rework_quantity for item in self.jobs)

    @property
    def total_scrap_quantity(self) -> int:
        return sum(item.scrap_quantity for item in self.jobs)

    @property
    def total_inspection_cost(self) -> float:
        return sum(item.inspection_cost for item in self.jobs)


def _validate(requirements) -> dict[ProductKey, InspectionRequirement]:
    result = {}
    for item in requirements:
        if item.product_key in result:
            raise ValueError(
                f"Duplicate inspection requirement for {item.product_id}-{item.version}."
            )
        if min(
            item.inspection_time_per_part,
            item.setup_time,
            item.inspection_cost_per_part,
            item.fixed_inspection_cost,
        ) < 0:
            raise ValueError("Inspection times and costs cannot be negative.")
        probabilities = (
            item.pass_probability,
            item.rework_probability,
            item.scrap_probability,
        )
        if any(value < 0 or value > 1 for value in probabilities):
            raise ValueError("Inspection probabilities must be between zero and one.")
        if not math.isclose(sum(probabilities), 1.0, abs_tol=1e-9):
            raise ValueError("Inspection probabilities must sum to one.")
        result[item.product_key] = item
    return result


def _deterministic_counts(quantity: int, probabilities: tuple[float, ...]) -> tuple[int, ...]:
    expected = np.asarray(probabilities) * quantity
    counts = np.floor(expected).astype(int)
    remainder = quantity - int(counts.sum())
    order = np.argsort(-(expected - counts), kind="stable")
    counts[order[:remainder]] += 1
    return tuple(int(value) for value in counts)


def run_inspection(
    outsourcing_jobs: list[OutsourcingJobResult] | tuple[OutsourcingJobResult, ...],
    requirements: list[InspectionRequirement],
    simulation: SimulationConfig,
    mode: ModelMode,
    base_seed: int,
) -> Module4Result:
    requirement_by_key = _validate(requirements)
    results = []
    for job in outsourcing_jobs:
        key = ProductKey(job.product_id, job.version)
        if key not in requirement_by_key:
            raise ValueError(f"No inspection requirement for {job.product_id}-{job.version}.")
        item = requirement_by_key[key]
        arrival = job.downstream_available_time
        if arrival is None:
            results.append(
                InspectionJobResult(
                    job.order_id,
                    job.product_id,
                    job.version,
                    item.inspection_method,
                    0,
                    0,
                    0,
                    0,
                    None,
                    None,
                    None,
                    0.0,
                    0.0,
                    False,
                )
            )
            continue

        quantity = job.quantity
        probabilities = (
            item.pass_probability,
            item.rework_probability,
            item.scrap_probability,
        )
        if mode.stochastic_inspection:
            rng = component_rng(base_seed, "inspection", job.order_id)
            passed, rework, scrap = (
                int(value) for value in rng.multinomial(quantity, probabilities)
            )
        else:
            passed, rework, scrap = _deterministic_counts(quantity, probabilities)
        duration = item.setup_time + quantity * item.inspection_time_per_part
        completion = arrival + duration
        cost = item.fixed_inspection_cost + quantity * item.inspection_cost_per_part
        results.append(
            InspectionJobResult(
                job.order_id,
                job.product_id,
                job.version,
                item.inspection_method,
                quantity,
                passed,
                rework,
                scrap,
                arrival,
                arrival,
                completion,
                duration,
                cost,
                completion <= simulation.horizon,
            )
        )
    return Module4Result(tuple(results))
