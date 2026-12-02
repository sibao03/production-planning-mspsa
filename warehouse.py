"""Module 5: finished-goods inventory and shipment-release planning."""

from __future__ import annotations

from dataclasses import dataclass

from inspection import InspectionJobResult
from orders_materials import ProductionRelease


@dataclass(frozen=True)
class WarehouseConfig:
    holding_cost_per_part_per_day: float
    packing_time: float
    nominal_shipping_time: float
    target_early_days: float = 5.0


@dataclass(frozen=True)
class WarehouseJobResult:
    order_id: str
    product_id: str
    version: str
    ordered_quantity: int
    quantity_from_initial_stock: int
    quantity_accepted_from_production: int
    quantity_available: int
    quantity_released_for_shipment: int
    unfulfilled_quantity: int
    surplus_finished_quantity: int
    warehouse_entry_time: float | None
    planned_packing_start_time: float | None
    packing_completion_time: float | None
    holding_time: float
    holding_cost: float

    @property
    def ready_for_shipment_time(self) -> float | None:
        return self.packing_completion_time


@dataclass(frozen=True)
class Module5Result:
    jobs: tuple[WarehouseJobResult, ...]

    @property
    def total_holding_cost(self) -> float:
        return sum(item.holding_cost for item in self.jobs)

    @property
    def total_released_quantity(self) -> int:
        return sum(item.quantity_released_for_shipment for item in self.jobs)

    @property
    def total_unfulfilled_quantity(self) -> int:
        return sum(item.unfulfilled_quantity for item in self.jobs)


def run_finished_goods_warehouse(
    releases: tuple[ProductionRelease, ...] | list[ProductionRelease],
    inspection_jobs: tuple[InspectionJobResult, ...] | list[InspectionJobResult],
    config: WarehouseConfig,
) -> Module5Result:
    if min(
        config.holding_cost_per_part_per_day,
        config.packing_time,
        config.nominal_shipping_time,
        config.target_early_days,
    ) < 0:
        raise ValueError("Warehouse times and costs cannot be negative.")
    inspection_by_order = {item.order_id: item for item in inspection_jobs}
    if len(inspection_by_order) != len(inspection_jobs):
        raise ValueError("Inspection order IDs must be unique.")

    results = []
    for release in releases:
        inspection = inspection_by_order.get(release.order_id)
        accepted = inspection.accepted_quantity if inspection is not None else 0
        production_entry = (
            inspection.inspection_completion_time
            if inspection is not None and accepted > 0
            else None
        )
        available = release.quantity_from_finished_stock + accepted
        released = min(release.ordered_quantity, available)
        unfulfilled = release.ordered_quantity - released
        surplus = max(0, available - released)

        if released == 0:
            entry = packing_start = packing_completion = None
            holding_time = holding_cost = 0.0
        else:
            entry = production_entry if accepted > 0 else release.original_arrival_time
            if entry is None:
                packing_start = packing_completion = None
                holding_time = holding_cost = 0.0
            else:
                target_start = (
                    release.due_time
                    - config.target_early_days
                    - config.nominal_shipping_time
                    - config.packing_time
                )
                packing_start = max(entry, target_start)
                packing_completion = packing_start + config.packing_time
                holding_time = max(0.0, packing_start - entry)
                holding_cost = (
                    released * holding_time * config.holding_cost_per_part_per_day
                )

        results.append(
            WarehouseJobResult(
                release.order_id,
                release.product_id,
                release.version,
                release.ordered_quantity,
                release.quantity_from_finished_stock,
                accepted,
                available,
                released,
                unfulfilled,
                surplus,
                entry,
                packing_start,
                packing_completion,
                holding_time,
                holding_cost,
            )
        )
    return Module5Result(tuple(results))
