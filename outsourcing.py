"""Module 3: external processing and return transportation."""

from __future__ import annotations

from dataclasses import dataclass

from common_data import (
    ModelMode,
    OutsourcingRequirement,
    ProductKey,
    SimulationConfig,
    component_rng,
    sample_lognormal,
)
from machine_production import JobProductionResult


@dataclass(frozen=True)
class OutsourcingJobResult:
    order_id: str
    product_id: str
    version: str
    quantity: int
    requires_outsourcing: bool
    operation_id: str | None
    supplier_id: str | None
    internal_completion_time: float | None
    outsourcing_start_time: float | None
    outbound_transport_time: float
    nominal_supplier_lead_time: float
    sampled_supplier_lead_time: float
    return_transport_time: float
    outsourcing_completion_time: float | None
    outsourcing_cost: float
    completed_within_horizon: bool

    @property
    def product_key(self) -> ProductKey:
        return ProductKey(self.product_id, self.version)

    @property
    def downstream_available_time(self) -> float | None:
        return self.outsourcing_completion_time


@dataclass(frozen=True)
class Module3Result:
    jobs: tuple[OutsourcingJobResult, ...]

    @property
    def outsourced_jobs(self) -> tuple[OutsourcingJobResult, ...]:
        return tuple(item for item in self.jobs if item.requires_outsourcing)

    @property
    def total_outsourcing_cost(self) -> float:
        return sum(item.outsourcing_cost for item in self.jobs)


def run_outsourcing(
    production_jobs: list[JobProductionResult] | tuple[JobProductionResult, ...],
    requirements: list[OutsourcingRequirement],
    simulation: SimulationConfig,
    mode: ModelMode,
    base_seed: int,
) -> Module3Result:
    """Apply at most one post-production external operation per product/version."""

    requirement_by_key: dict[ProductKey, OutsourcingRequirement] = {}
    for item in requirements:
        if item.product_key in requirement_by_key:
            raise ValueError(
                "Only one outsourced operation is currently supported for "
                f"{item.product_id}-{item.version}."
            )
        if min(
            item.nominal_lead_time,
            item.lead_time_cv,
            item.cost_per_part,
            item.fixed_cost,
            item.outbound_transport_time,
            item.return_transport_time,
        ) < 0:
            raise ValueError(f"{item.operation_id}: outsourcing inputs cannot be negative.")
        requirement_by_key[item.product_key] = item

    results = []
    for job in production_jobs:
        requirement = requirement_by_key.get(ProductKey(job.product_id, job.version))
        internal_completion = job.completion_time
        if requirement is None:
            results.append(
                OutsourcingJobResult(
                    job.order_id,
                    job.product_id,
                    job.version,
                    job.production_quantity,
                    False,
                    None,
                    None,
                    internal_completion,
                    internal_completion,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    internal_completion,
                    0.0,
                    internal_completion is not None
                    and internal_completion <= simulation.horizon,
                )
            )
            continue

        if internal_completion is None:
            results.append(
                OutsourcingJobResult(
                    job.order_id,
                    job.product_id,
                    job.version,
                    job.production_quantity,
                    True,
                    requirement.operation_id,
                    requirement.supplier_id,
                    None,
                    None,
                    requirement.outbound_transport_time,
                    requirement.nominal_lead_time,
                    0.0,
                    requirement.return_transport_time,
                    None,
                    0.0,
                    False,
                )
            )
            continue

        rng = component_rng(
            base_seed, "outsourcing_lead_time", job.order_id, requirement.operation_id
        )
        lead_time = sample_lognormal(
            requirement.nominal_lead_time,
            requirement.lead_time_cv,
            rng,
            stochastic=mode.stochastic_outsourcing,
        )
        completion = (
            internal_completion
            + requirement.outbound_transport_time
            + lead_time
            + requirement.return_transport_time
        )
        cost = requirement.fixed_cost + job.production_quantity * requirement.cost_per_part
        results.append(
            OutsourcingJobResult(
                job.order_id,
                job.product_id,
                job.version,
                job.production_quantity,
                True,
                requirement.operation_id,
                requirement.supplier_id,
                internal_completion,
                internal_completion,
                requirement.outbound_transport_time,
                requirement.nominal_lead_time,
                lead_time,
                requirement.return_transport_time,
                completion,
                cost,
                completion <= simulation.horizon,
            )
        )
    return Module3Result(tuple(results))
