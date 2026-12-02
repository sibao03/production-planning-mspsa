"""Reusable end-to-end runner for the six-module manufacturing simulation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from common_data import (
    LossConfig,
    MachineInput,
    MachineReliabilityInput,
    MaintenanceTechnicianInput,
    ModelMode,
    OrderInput,
    OutsourcingRequirement,
    PolicyInput,
    SimulationConfig,
)
from finished_goods_inventory import (
    FinishedGoodsInventoryResult,
    build_finished_goods_inventory,
)
from inspection import InspectionRequirement, Module4Result, run_inspection
from machine_production import (
    Module2Config,
    Module2Result,
    ProductRouteInput,
    WorkerInput,
    run_machine_production,
)
from orders_materials import (
    Module1Result,
    ProductInput,
    RawMaterialInput,
    run_orders_and_materials,
)
from outsourcing import Module3Result, run_outsourcing
from shipment import Module6Result, ShipmentConfig, run_shipments
from warehouse import (
    Module5Result,
    WarehouseConfig,
    run_finished_goods_warehouse,
)


@dataclass(frozen=True)
class ScenarioInput:
    simulation: SimulationConfig
    orders: tuple[OrderInput, ...]
    products: tuple[ProductInput, ...]
    materials: tuple[RawMaterialInput, ...]
    routes: tuple[ProductRouteInput, ...]
    machines: tuple[MachineInput, ...]
    workers: tuple[WorkerInput, ...]
    reliability: tuple[MachineReliabilityInput, ...]
    technician: MaintenanceTechnicianInput
    outsourcing: tuple[OutsourcingRequirement, ...]
    inspection: tuple[InspectionRequirement, ...]
    module2_config: Module2Config
    warehouse: WarehouseConfig
    shipment: ShipmentConfig
    loss: LossConfig

    def with_orders(self, orders: Iterable[OrderInput]) -> "ScenarioInput":
        """Create a new experiment using the same factory and a new order set."""

        return replace(self, orders=tuple(orders))


@dataclass(frozen=True)
class MonthEndOrderStatus:
    """Observed state of one customer order at the monthly cutoff."""

    order_id: str
    product_id: str
    version: str
    status: str
    ordered_quantity: int
    delivered_quantity: int
    unfinished_quantity: int
    due_time: float
    delivery_time: float | None
    accrued_tardiness: float
    on_time_quantity: int
    production_release_time: float
    nominal_raw_material_lead_time: float
    sampled_raw_material_lead_time: float
    production_start_time: float | None
    internal_completion_time: float | None
    completed_internal_operations: int
    total_internal_operations: int
    remaining_internal_operations: int
    remaining_nominal_processing_time: float


@dataclass(frozen=True)
class LossBreakdown:
    pm_cost: float
    repair_cost: float
    finished_goods_holding_cost: float
    availability: float
    performance: float
    quality: float
    oee: float
    equipment_loss: float
    normalized_tardiness: float
    equipment_quadratic_loss: float
    interaction_loss: float
    tardiness_quadratic_loss: float
    total_loss: float


@dataclass(frozen=True)
class FullSimulationResult:
    module1: Module1Result
    module2: Module2Result
    module3: Module3Result
    module4: Module4Result
    module5: Module5Result
    module6: Module6Result
    finished_goods_inventory: FinishedGoodsInventoryResult
    month_end_orders: tuple[MonthEndOrderStatus, ...]
    loss: LossBreakdown
    scenario_seed: int
    mode: ModelMode

    @property
    def month_end_status_table(self) -> pd.DataFrame:
        return pd.DataFrame(item.__dict__ for item in self.month_end_orders)

    @property
    def finished_goods_transactions_table(self) -> pd.DataFrame:
        return pd.DataFrame(
            item.__dict__
            for item in self.finished_goods_inventory.transactions
        )

    @property
    def ending_finished_goods_table(self) -> pd.DataFrame:
        return pd.DataFrame(
            item.__dict__
            for item in self.finished_goods_inventory.ending_lots
        )

    def summary(self) -> dict[str, float | int]:
        total_ordered = sum(item.ordered_quantity for item in self.month_end_orders)
        delivered = sum(item.delivered_quantity for item in self.month_end_orders)
        on_time = sum(item.on_time_quantity for item in self.month_end_orders)
        fully_delivered_on_time = sum(
            item.delivered_quantity == item.ordered_quantity
            and item.delivery_time is not None
            and item.delivery_time <= item.due_time
            for item in self.month_end_orders
        )
        scheduled_worker_shifts = sum(
            item.scheduled_shift_count for item in self.module2.workers
        )
        attended_worker_shifts = sum(
            item.attended_shift_count for item in self.module2.workers
        )
        return {
            "scenario_seed": self.scenario_seed,
            "orders": len(self.month_end_orders),
            "completed_internal_jobs": sum(item.completed for item in self.module2.jobs),
            "delivered_quantity": delivered,
            "unfulfilled_quantity": total_ordered - delivered,
            "quantity_weighted_otd": on_time / total_ordered if total_ordered else 0.0,
            "conventional_order_otd": (
                fully_delivered_on_time / len(self.month_end_orders)
                if self.month_end_orders
                else 0.0
            ),
            "month_end_unfinished_orders": sum(
                item.unfinished_quantity > 0 for item in self.month_end_orders
            ),
            "month_end_orders_waiting_for_material": sum(
                item.status == "waiting_for_material"
                for item in self.month_end_orders
            ),
            "mean_sampled_raw_material_lead_time": (
                float(np.mean([
                    item.sampled_raw_material_lead_time
                    for item in self.month_end_orders
                    if item.sampled_raw_material_lead_time > 0
                ]))
                if any(
                    item.sampled_raw_material_lead_time > 0
                    for item in self.month_end_orders
                )
                else 0.0
            ),
            "month_end_remaining_internal_operations": sum(
                item.remaining_internal_operations for item in self.month_end_orders
            ),
            "month_end_remaining_nominal_processing_time": sum(
                item.remaining_nominal_processing_time for item in self.month_end_orders
            ),
            "scheduled_worker_shifts": scheduled_worker_shifts,
            "attended_worker_shifts": attended_worker_shifts,
            "worker_attendance_rate": (
                attended_worker_shifts / scheduled_worker_shifts
                if scheduled_worker_shifts
                else 0.0
            ),
            "finished_goods_surplus_generated": (
                self.finished_goods_inventory.total_produced_surplus
            ),
            "finished_goods_surplus_reused": (
                self.finished_goods_inventory.total_reused_surplus_quantity
            ),
            "ending_finished_goods_inventory": (
                self.finished_goods_inventory.total_ending_inventory
            ),
            "finished_goods_inventory_time": (
                self.finished_goods_inventory.total_inventory_time
            ),
            "finished_goods_holding_cost": (
                self.loss.finished_goods_holding_cost
            ),
            "finished_goods_reconciliation_iterations": (
                self.finished_goods_inventory.reconciliation_iterations
            ),
            "pm_events": sum(
                item.preventive_maintenance_count for item in self.module2.machines
            ),
            "breakdowns": sum(item.breakdown_count for item in self.module2.machines),
            "oee": self.loss.oee,
            "equipment_loss": self.loss.equipment_loss,
            "normalized_tardiness": self.loss.normalized_tardiness,
            "pm_cost": self.loss.pm_cost,
            "repair_cost": self.loss.repair_cost,
            "loss": self.loss.total_loss,
        }


@dataclass(frozen=True)
class ExperimentResult:
    replications: tuple[FullSimulationResult, ...]
    summary_table: pd.DataFrame

    @property
    def estimated_expected_loss(self) -> float:
        return float(self.summary_table["loss"].mean())


def load_orders(path: str | Path) -> tuple[OrderInput, ...]:
    """Load one order set from CSV or XLSX using a stable, small schema.

    Accepted aliases include ``part_number`` for ``product_id``,
    ``drawing_revision`` for ``version``, and ``release_time`` for
    ``arrival_time``.
    """

    path = Path(path)
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
    elif path.suffix.lower() in {".xlsx", ".xls"}:
        frame = pd.read_excel(path)
    else:
        raise ValueError("Order files must be CSV, XLSX, or XLS.")

    aliases = {
        "part_number": "product_id",
        "drawing_revision": "version",
        "drawing_version": "version",
        "release_time": "arrival_time",
        "priority": "customer_priority",
    }
    frame = frame.rename(columns={key: value for key, value in aliases.items() if key in frame})
    required = {
        "order_id",
        "product_id",
        "version",
        "quantity",
        "arrival_time",
        "due_time",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Order file is missing columns: {sorted(missing)}")
    if frame[list(required)].isna().any().any():
        bad_rows = frame.index[frame[list(required)].isna().any(axis=1)].tolist()
        raise ValueError(f"Required order values are missing in rows: {bad_rows}")
    if "customer_priority" not in frame:
        frame["customer_priority"] = 0

    orders = tuple(
        OrderInput(
            order_id=str(row.order_id).strip(),
            product_id=str(row.product_id).strip(),
            version=str(row.version).strip(),
            quantity=int(row.quantity),
            arrival_time=float(row.arrival_time),
            due_time=float(row.due_time),
            customer_priority=int(row.customer_priority),
        )
        for row in frame.itertuples(index=False)
    )
    if len({item.order_id for item in orders}) != len(orders):
        raise ValueError("Order IDs must be unique.")
    return orders


def create_fifo_policy(scenario: ScenarioInput) -> PolicyInput:
    """Create strict operation-queue FIFO with default PM thresholds.

    FIFO is evaluated dynamically inside Module 2. An operation that entered
    the setup queue earlier is selected first, regardless of the customer
    order's original release date or priority.
    """

    reliability_by_id = {item.machine_id: item for item in scenario.reliability}
    thresholds = {
        machine.machine_id: reliability_by_id[machine.machine_id].safe_age
        for machine in scenario.machines
        if machine.machine_id in reliability_by_id
    }
    return PolicyInput(
        priority_ranks={},
        pm_thresholds=thresholds,
        dispatch_rule="fifo",
    )


def _ideal_completed_processing(
    scenario: ScenarioInput,
    module1: Module1Result,
    module2: Module2Result,
) -> float:
    route_by_key = {item.product_key: item for item in scenario.routes}
    release_by_order = {item.order_id: item for item in module1.production_releases}
    total = 0.0
    for job in module2.jobs:
        if not job.completed:
            continue
        release = release_by_order[job.order_id]
        route = route_by_key[release.product_key]
        for operation in route.operations:
            cycles = int(np.ceil(release.production_quantity / operation.parts_per_cycle))
            total += cycles * operation.nominal_processing_time_per_cycle
    return total


def build_month_end_order_statuses(
    scenario: ScenarioInput,
    module1: Module1Result,
    module2: Module2Result,
    module3: Module3Result,
    module4: Module4Result,
    module5: Module5Result,
    module6: Module6Result,
) -> tuple[MonthEndOrderStatus, ...]:
    """Take an as-of-horizon snapshot without inventing completion times."""

    cutoff = scenario.simulation.horizon
    production_by_order = {item.order_id: item for item in module2.jobs}
    outsourcing_by_order = {item.order_id: item for item in module3.jobs}
    inspection_by_order = {item.order_id: item for item in module4.jobs}
    warehouse_by_order = {item.order_id: item for item in module5.jobs}
    shipment_by_order = {item.order_id: item for item in module6.jobs}
    results = []

    for release in module1.production_releases:
        production = production_by_order.get(release.order_id)
        outsourcing = outsourcing_by_order.get(release.order_id)
        inspection = inspection_by_order.get(release.order_id)
        warehouse = warehouse_by_order.get(release.order_id)
        shipment = shipment_by_order.get(release.order_id)

        delivered_by_cutoff = bool(
            shipment is not None
            and shipment.delivery_time is not None
            and shipment.delivery_time <= cutoff
        )
        delivery_time = shipment.delivery_time if delivered_by_cutoff else None
        delivered_quantity = (
            shipment.delivered_quantity if delivered_by_cutoff else 0
        )
        unfinished_quantity = max(
            0, release.ordered_quantity - delivered_quantity
        )
        fully_delivered = unfinished_quantity == 0
        accrued_tardiness = max(
            0.0,
            (
                delivery_time
                if fully_delivered and delivery_time is not None
                else cutoff
            )
            - release.due_time,
        )
        on_time_quantity = (
            shipment.on_time_quantity if delivered_by_cutoff else 0
        )

        if fully_delivered:
            status = "delivered"
        elif delivered_by_cutoff:
            status = "quantity_shortfall"
        elif (
            shipment is not None
            and shipment.ship_time is not None
            and shipment.ship_time <= cutoff
        ):
            status = "in_transit"
        elif (
            warehouse is not None
            and warehouse.warehouse_entry_time is not None
            and warehouse.warehouse_entry_time <= cutoff
        ):
            status = "finished_goods_inventory"
        elif (
            inspection is not None
            and inspection.inspection_completion_time is not None
            and inspection.inspection_completion_time <= cutoff
        ):
            status = "quantity_shortfall"
        elif (
            inspection is not None
            and inspection.inspection_arrival_time is not None
            and inspection.inspection_arrival_time <= cutoff
        ):
            status = "inspection"
        elif (
            outsourcing is not None
            and outsourcing.outsourcing_completion_time is not None
            and outsourcing.outsourcing_completion_time <= cutoff
        ):
            status = "inspection_queue"
        elif (
            outsourcing is not None
            and outsourcing.requires_outsourcing
            and outsourcing.outsourcing_start_time is not None
            and outsourcing.outsourcing_start_time <= cutoff
        ):
            status = "outsourcing"
        elif (
            production is not None
            and production.completion_time is not None
            and production.completion_time <= cutoff
        ):
            status = "downstream_queue"
        elif (
            production is not None
            and production.production_start is not None
            and production.production_start <= cutoff
        ):
            status = "internal_production"
        elif release.production_release_time > cutoff:
            status = "waiting_for_material"
        elif release.original_arrival_time <= cutoff:
            status = "production_queue"
        else:
            status = "not_arrived"

        results.append(
            MonthEndOrderStatus(
                order_id=release.order_id,
                product_id=release.product_id,
                version=release.version,
                status=status,
                ordered_quantity=release.ordered_quantity,
                delivered_quantity=delivered_quantity,
                unfinished_quantity=unfinished_quantity,
                due_time=release.due_time,
                delivery_time=delivery_time,
                accrued_tardiness=accrued_tardiness,
                on_time_quantity=on_time_quantity,
                production_release_time=release.production_release_time,
                nominal_raw_material_lead_time=(
                    release.nominal_raw_material_lead_time
                ),
                sampled_raw_material_lead_time=(
                    release.sampled_raw_material_lead_time
                ),
                production_start_time=(
                    production.production_start if production is not None else None
                ),
                internal_completion_time=(
                    production.completion_time if production is not None else None
                ),
                completed_internal_operations=(
                    production.completed_operation_count
                    if production is not None
                    else 0
                ),
                total_internal_operations=(
                    production.total_operation_count
                    if production is not None
                    else 0
                ),
                remaining_internal_operations=(
                    production.remaining_operation_count
                    if production is not None
                    else 0
                ),
                remaining_nominal_processing_time=(
                    production.remaining_nominal_processing_time
                    if production is not None
                    else 0.0
                ),
            )
        )

    return tuple(results)


def calculate_loss(
    scenario: ScenarioInput,
    module1: Module1Result,
    module2: Module2Result,
    module4: Module4Result,
    finished_goods_inventory: FinishedGoodsInventoryResult,
    month_end_orders: tuple[MonthEndOrderStatus, ...],
) -> LossBreakdown:
    """Calculate the agreed direct-cost and quadratic interaction loss."""

    if scenario.loss.tardiness_reference <= 0:
        raise ValueError("tardiness_reference must be positive.")

    pm_cost = module2.total_pm_cost
    repair_cost = module2.total_repair_cost
    finished_goods_holding_cost = (
        scenario.warehouse.holding_cost_per_part_per_day
        * finished_goods_inventory.total_inventory_time
    )
    availability = (
        float(np.mean([item.availability for item in module2.machines]))
        if module2.machines
        else 1.0
    )
    actual_productive_time = sum(item.productive_time for item in module2.machines)
    ideal_productive_time = _ideal_completed_processing(scenario, module1, module2)
    performance = (
        min(1.0, ideal_productive_time / actual_productive_time)
        if actual_productive_time > 0
        else (1.0 if ideal_productive_time == 0 else 0.0)
    )
    inspected = module4.total_inspected_quantity
    quality = module4.total_passed_quantity / inspected if inspected else 1.0
    oee = float(np.clip(availability * performance * quality, 0.0, 1.0))
    equipment_loss = 1.0 - oee

    order_by_id = {item.order_id: item for item in scenario.orders}
    weighted_tardiness = 0.0
    total_weight = 0.0
    for month_end_order in month_end_orders:
        order = order_by_id[month_end_order.order_id]
        weight = max(1.0, 1.0 + order.customer_priority)
        weighted_tardiness += weight * month_end_order.accrued_tardiness
        total_weight += weight
    mean_weighted_tardiness = weighted_tardiness / total_weight if total_weight else 0.0
    normalized_tardiness = mean_weighted_tardiness / scenario.loss.tardiness_reference

    equipment_term = scenario.loss.k11 * equipment_loss**2
    interaction_term = scenario.loss.k12 * equipment_loss * normalized_tardiness
    tardiness_term = scenario.loss.k22 * normalized_tardiness**2
    total = (
        pm_cost
        + repair_cost
        + finished_goods_holding_cost
        + equipment_term
        + interaction_term
        + tardiness_term
    )
    return LossBreakdown(
        pm_cost=pm_cost,
        repair_cost=repair_cost,
        finished_goods_holding_cost=finished_goods_holding_cost,
        availability=availability,
        performance=performance,
        quality=quality,
        oee=oee,
        equipment_loss=equipment_loss,
        normalized_tardiness=normalized_tardiness,
        equipment_quadratic_loss=equipment_term,
        interaction_loss=interaction_term,
        tardiness_quadratic_loss=tardiness_term,
        total_loss=total,
    )


def _run_modules_once(
    scenario: ScenarioInput,
    policy: PolicyInput,
    mode: ModelMode,
    scenario_seed: int,
    finished_stock_allocations: dict[str, int] | None,
    machine_runner,
):
    module1 = run_orders_and_materials(
        list(scenario.orders),
        list(scenario.products),
        list(scenario.materials),
        base_seed=scenario_seed,
        mode=mode,
        finished_stock_allocations=finished_stock_allocations,
    )
    module2 = machine_runner(
        releases=module1.production_releases,
        routes=list(scenario.routes),
        machines=list(scenario.machines),
        workers=list(scenario.workers),
        reliability=list(scenario.reliability),
        technician=scenario.technician,
        policy=policy,
        simulation=scenario.simulation,
        mode=mode,
        base_seed=scenario_seed,
        config=scenario.module2_config,
    )
    module3 = run_outsourcing(
        module2.jobs,
        list(scenario.outsourcing),
        scenario.simulation,
        mode,
        scenario_seed,
    )
    module4 = run_inspection(
        module3.jobs,
        list(scenario.inspection),
        scenario.simulation,
        mode,
        scenario_seed,
    )
    module5 = run_finished_goods_warehouse(
        module1.production_releases,
        module4.jobs,
        scenario.warehouse,
    )
    module6 = run_shipments(
        module5.jobs,
        module1.production_releases,
        scenario.shipment,
        scenario.simulation,
        mode,
        scenario_seed,
    )
    return module1, module2, module3, module4, module5, module6


def run_modules_with_finished_goods_reconciliation(
    scenario: ScenarioInput,
    policy: PolicyInput,
    mode: ModelMode,
    scenario_seed: int,
    machine_runner=run_machine_production,
):
    """Rerun the coupled modules until causal stock allocations stabilize."""

    allocations: dict[str, int] | None = None
    seen_allocation_states: set[tuple[tuple[str, int], ...]] = set()
    maximum_iterations = len(scenario.orders) + 2

    for iteration in range(1, maximum_iterations + 1):
        modules = _run_modules_once(
            scenario,
            policy,
            mode,
            scenario_seed,
            allocations,
            machine_runner,
        )
        module1, module2, module3, module4, module5, module6 = modules
        used_allocations = {
            release.order_id: release.quantity_from_finished_stock
            for release in module1.production_releases
        }
        finished_goods_inventory = build_finished_goods_inventory(
            orders=scenario.orders,
            products=scenario.products,
            releases=module1.production_releases,
            inspection_jobs=module4.jobs,
            shipment_jobs=module6.jobs,
            cutoff=scenario.simulation.horizon,
        )
        new_allocations = finished_goods_inventory.allocation_by_order
        if new_allocations == used_allocations:
            return (
                module1,
                module2,
                module3,
                module4,
                module5,
                module6,
                finished_goods_inventory.with_reconciliation_iterations(
                    iteration
                ),
            )

        allocation_state = tuple(sorted(new_allocations.items()))
        if allocation_state in seen_allocation_states:
            raise RuntimeError(
                "Finished-goods allocation entered a non-convergent cycle."
            )
        seen_allocation_states.add(allocation_state)
        allocations = new_allocations

    raise RuntimeError(
        "Finished-goods allocation did not converge within the safe limit."
    )


def run_full_simulation(
    scenario: ScenarioInput,
    policy: PolicyInput | None = None,
    mode: ModelMode | None = None,
    scenario_seed: int | None = None,
) -> FullSimulationResult:
    """Run all modules with time-aware shared finished-goods inventory."""

    mode = mode or ModelMode()
    scenario_seed = (
        scenario.simulation.seed
        if scenario_seed is None
        else int(scenario_seed)
    )
    policy = policy or create_fifo_policy(scenario)
    (
        module1,
        module2,
        module3,
        module4,
        module5,
        module6,
        finished_goods_inventory,
    ) = run_modules_with_finished_goods_reconciliation(
        scenario,
        policy,
        mode,
        scenario_seed,
        machine_runner=run_machine_production,
    )

    month_end_orders = build_month_end_order_statuses(
        scenario,
        module1,
        module2,
        module3,
        module4,
        module5,
        module6,
    )
    loss = calculate_loss(
        scenario,
        module1,
        module2,
        module4,
        finished_goods_inventory,
        month_end_orders,
    )
    return FullSimulationResult(
        module1=module1,
        module2=module2,
        module3=module3,
        module4=module4,
        module5=module5,
        module6=module6,
        finished_goods_inventory=finished_goods_inventory,
        month_end_orders=month_end_orders,
        loss=loss,
        scenario_seed=scenario_seed,
        mode=mode,
    )


def run_replications(
    scenario: ScenarioInput,
    policy: PolicyInput | None = None,
    mode: ModelMode | None = None,
    scenario_seeds: Iterable[int] | None = None,
) -> ExperimentResult:
    """Evaluate a policy with reusable seeds for common-random-number comparisons."""

    if scenario_seeds is None:
        scenario_seeds = range(
            scenario.simulation.seed,
            scenario.simulation.seed + scenario.simulation.replications,
        )
    results = tuple(
        run_full_simulation(scenario, policy, mode, int(seed))
        for seed in scenario_seeds
    )
    return ExperimentResult(results, pd.DataFrame(item.summary() for item in results))
