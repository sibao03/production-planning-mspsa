"""Shared data contracts and reproducible random-number utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
import hashlib
import math
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class SimulationConfig:
    """Global simulation settings.

    Time is expressed in calendar days from ``calendar_start_date``. Processing
    durations may be converted from minutes using ``working_minutes_per_day``.
    """

    horizon: float
    seed: int = 42
    replications: int = 1
    time_unit: str = "day"
    working_minutes_per_day: float = 21.0 * 60.0
    calendar_start_date: date | None = None


@dataclass(frozen=True)
class ModelMode:
    """Switch stochastic elements on or off without changing model structure."""

    stochastic_material_lead_times: bool = True
    stochastic_processing: bool = True
    stochastic_setup_and_clamping: bool = True
    stochastic_worker_attendance: bool = True
    weibull_breakdowns: bool = True
    preventive_maintenance: bool = True
    stochastic_pm_duration: bool = True
    stochastic_repair: bool = True
    stochastic_outsourcing: bool = True
    stochastic_inspection: bool = True
    stochastic_shipping: bool = True
    stochastic_shipping_loss: bool = True
    collect_event_log: bool = True

    @classmethod
    def deterministic(cls) -> "ModelMode":
        return cls(
            stochastic_material_lead_times=False,
            stochastic_processing=False,
            stochastic_setup_and_clamping=False,
            stochastic_worker_attendance=False,
            weibull_breakdowns=False,
            preventive_maintenance=False,
            stochastic_pm_duration=False,
            stochastic_repair=False,
            stochastic_outsourcing=False,
            stochastic_inspection=False,
            stochastic_shipping=False,
            stochastic_shipping_loss=False,
        )


@dataclass(frozen=True, order=True)
class ProductKey:
    product_id: str
    version: str


@dataclass(frozen=True)
class OrderInput:
    order_id: str
    product_id: str
    version: str
    quantity: int
    arrival_time: float
    due_time: float
    customer_priority: int = 0

    @property
    def product_key(self) -> ProductKey:
        return ProductKey(self.product_id, self.version)


@dataclass(frozen=True)
class MachineInput:
    machine_id: str
    machine_type: str
    capacity: int = 1
    cost_per_time_unit: float = 0.0
    location: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True)
class OperationInput:
    operation_id: str
    eligible_machine_types: tuple[str, ...]
    nominal_processing_time_per_cycle: float
    nominal_clamping_time_per_cycle: float = 0.0
    nominal_setup_time: float = 0.0
    parts_per_cycle: int = 1
    processing_time_cv: float = 0.0
    setup_time_cv: float = 0.0
    clamping_time_cv: float = 0.0
    requires_outsourcing: bool = False


@dataclass(frozen=True)
class MachineReliabilityInput:
    """Weibull reliability, worker PM, and corrective-repair assumptions."""

    machine_id: str
    safe_age: float
    weibull_shape: float = 3.0
    survival_at_safe_age: float = 0.95
    pm_duration_mean: float = 0.0
    pm_duration_cv: float = 0.0
    pm_fixed_cost: float = 0.0
    pm_cost_per_time_unit: float = 0.0
    technician_response_time_mean: float = 0.0
    technician_response_time_cv: float = 0.0
    repair_time_mean: float = 0.0
    repair_time_cv: float = 0.0
    breakdown_fixed_cost: float = 0.0
    technician_cost_per_time_unit: float = 0.0

    @property
    def weibull_scale(self) -> float:
        if self.safe_age <= 0:
            raise ValueError(f"{self.machine_id}: safe_age must be positive.")
        if self.weibull_shape <= 0:
            raise ValueError(f"{self.machine_id}: weibull_shape must be positive.")
        if not 0.0 < self.survival_at_safe_age < 1.0:
            raise ValueError(
                f"{self.machine_id}: survival_at_safe_age must be between zero and one."
            )
        return self.safe_age / (
            -math.log(self.survival_at_safe_age)
        ) ** (1.0 / self.weibull_shape)


@dataclass(frozen=True)
class MaintenanceTechnicianInput:
    """A small external-technician resource pool shared by failed machines."""

    technician_ids: tuple[str, ...] = ("external_technician_1",)

    @property
    def capacity(self) -> int:
        return len(self.technician_ids)


@dataclass(frozen=True)
class OutsourcingRequirement:
    product_id: str
    version: str
    operation_id: str
    supplier_id: str
    nominal_lead_time: float
    lead_time_cv: float = 0.0
    cost_per_part: float = 0.0
    fixed_cost: float = 0.0
    outbound_transport_time: float = 0.0
    return_transport_time: float = 0.0

    @property
    def product_key(self) -> ProductKey:
        return ProductKey(self.product_id, self.version)


@dataclass(frozen=True)
class PolicyInput:
    """Dispatch rule, optional static machine priorities, and PM thresholds.

    New policies use ``priority_ranks[machine_id][(order_id, operation_id)]``
    so every internal operation instance can have its own zero-based rank.
    Legacy ``priority_ranks[machine_id][order_id]`` mappings remain supported
    as a fallback. Missing ranks fall back to customer priority and queue
    readiness when the ``priority`` rule is active. The ``fifo`` rule ignores
    all static ranks and dispatches strictly by operation queue-entry time.
    """

    priority_ranks: dict[str, dict[object, int]] = field(default_factory=dict)
    pm_thresholds: dict[str, float] = field(default_factory=dict)
    dispatch_rule: str = "priority"

    def rank_for(
        self,
        machine_id: str,
        order_id: str,
        operation_id: str | None = None,
    ) -> int | None:
        machine_ranks = self.priority_ranks.get(machine_id, {})
        if operation_id is not None:
            operation_rank = machine_ranks.get((order_id, operation_id))
            if operation_rank is not None:
                return operation_rank
        return machine_ranks.get(order_id)


@dataclass(frozen=True)
class LossConfig:
    k11: float
    k12: float
    k22: float
    tardiness_reference: float = 1.0


def component_seed(base_seed: int, *parts: object) -> int:
    """Create a stable seed for CRNs independent of event execution order."""

    message = "|".join([str(int(base_seed)), *(str(part) for part in parts)])
    digest = hashlib.blake2b(message.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


def component_rng(base_seed: int, *parts: object) -> np.random.Generator:
    return np.random.default_rng(component_seed(base_seed, *parts))


def sample_lognormal(
    mean: float,
    coefficient_of_variation: float,
    rng: np.random.Generator,
    stochastic: bool = True,
) -> float:
    if mean < 0:
        raise ValueError("A lognormal mean cannot be negative.")
    if coefficient_of_variation < 0:
        raise ValueError("A coefficient of variation cannot be negative.")
    if mean == 0 or coefficient_of_variation == 0 or not stochastic:
        return mean
    sigma_squared = math.log1p(coefficient_of_variation**2)
    return float(
        rng.lognormal(
            math.log(mean) - 0.5 * sigma_squared,
            math.sqrt(sigma_squared),
        )
    )


def ensure_unique(values: Iterable[object], label: str) -> None:
    values = list(values)
    if len(values) != len(set(values)):
        raise ValueError(f"{label} must be unique.")
