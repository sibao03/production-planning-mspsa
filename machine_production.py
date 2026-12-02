"""Prodsys-backed Module 2 with factory labor, reliability, and continuity rules."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Any

import numpy as np
import pandas as pd
from prodsys.simulation import sim as prodsys_sim

from common_data import (
    MachineInput,
    MachineReliabilityInput,
    MaintenanceTechnicianInput,
    ModelMode,
    OperationInput,
    PolicyInput,
    ProductKey,
    SimulationConfig,
    component_rng,
    ensure_unique,
    sample_lognormal,
)
from orders_materials import ProductionRelease


@dataclass(frozen=True)
class ProductRouteInput:
    product_id: str
    version: str
    operations: tuple[OperationInput, ...]

    @property
    def product_key(self) -> ProductKey:
        return ProductKey(self.product_id, self.version)


@dataclass(frozen=True)
class WorkerInput:
    worker_id: str
    default_time_multiplier: float = 1.0
    machine_type_time_multipliers: tuple[tuple[str, float], ...] = ()
    shift_index: int | None = None

    def multiplier_for(self, machine_type: str) -> float:
        return dict(self.machine_type_time_multipliers).get(
            machine_type, self.default_time_multiplier
        )


@dataclass(frozen=True)
class Module2Config:
    transport_time: float = 0.0
    transport_time_cv: float = 0.0
    material_retrieval_time: float = 0.0
    cutting_tool_retrieval_time: float = 0.0
    retrieval_time_cv: float = 0.0
    unloading_time_per_cycle: float = 0.0
    # A worker may supervise several automatically processing machines, but
    # remains responsible for unloading every machine that they set up.
    max_machines_per_worker: int = 3
    # Three continuous eight-hour shifts starting at midnight, 08:00, and 16:00.
    shift_start_hours: tuple[float, ...] = (0.0, 8.0, 16.0)
    worker_attendance_rate: float = 1.0


@dataclass(frozen=True)
class JobProductionResult:
    order_id: str
    product_id: str
    version: str
    production_quantity: int
    release_time: float
    due_time: float
    production_start: float | None
    completion_time: float | None
    initial_queue_time: float | None
    automatic_processing_time: float
    manufacturing_flow_time: float | None
    tardiness: float | None
    completed: bool
    completed_operation_count: int
    total_operation_count: int
    remaining_operation_count: int
    remaining_nominal_processing_time: float


@dataclass(frozen=True)
class MachinePerformance:
    machine_id: str
    machine_type: str
    productive_time: float
    setup_and_load_time: float
    unloading_time: float
    preventive_maintenance_count: int
    preventive_maintenance_time: float
    preventive_maintenance_cost: float
    breakdown_count: int
    technician_queue_time: float
    technician_response_time: float
    repair_time: float
    repair_cost: float
    waiting_for_unload_time: float
    ending_productive_age: float
    wear_index: float
    occupied_utilization: float
    availability: float
    operating_cost: float


@dataclass(frozen=True)
class WorkerPerformance:
    worker_id: str
    busy_time: float
    utilization: float
    retrieval_time: float
    setup_and_load_time: float
    unloading_time: float
    preventive_maintenance_time: float
    activities_completed: int
    maximum_simultaneous_machine_responsibilities: int
    time_responsible_for_at_least_one_machine: float
    machine_responsibility_time: float
    scheduled_shift_count: int
    attended_shift_count: int
    observed_attendance_rate: float


@dataclass(frozen=True)
class TechnicianPerformance:
    technician_id: str
    busy_time: float
    utilization: float
    repairs_completed: int


@dataclass(frozen=True)
class Module2Result:
    jobs: tuple[JobProductionResult, ...]
    machines: tuple[MachinePerformance, ...]
    workers: tuple[WorkerPerformance, ...]
    technicians: tuple[TechnicianPerformance, ...]
    event_log: pd.DataFrame

    @property
    def total_pm_cost(self) -> float:
        return sum(item.preventive_maintenance_cost for item in self.machines)

    @property
    def total_repair_cost(self) -> float:
        return sum(item.repair_cost for item in self.machines)


def _validate_inputs(
    releases,
    routes,
    machines,
    workers,
    reliability,
    technician,
    simulation,
    config,
    mode,
):
    if simulation.horizon <= 0:
        raise ValueError("Simulation horizon must be positive.")
    if not workers:
        raise ValueError("At least one worker is required.")
    if (
        not isinstance(config.max_machines_per_worker, int)
        or config.max_machines_per_worker <= 0
    ):
        raise ValueError("max_machines_per_worker must be a positive integer.")
    if min(
        config.transport_time,
        config.transport_time_cv,
        config.material_retrieval_time,
        config.cutting_tool_retrieval_time,
        config.retrieval_time_cv,
        config.unloading_time_per_cycle,
    ) < 0:
        raise ValueError("Module 2 times and coefficients of variation cannot be negative.")

    ensure_unique((item.machine_id for item in machines), "Machine IDs")
    ensure_unique((item.worker_id for item in workers), "Worker IDs")
    ensure_unique((item.product_key for item in routes), "Route product/version keys")
    ensure_unique((item.machine_id for item in reliability), "Reliability machine IDs")
    ensure_unique(technician.technician_ids, "Technician IDs")
    if mode.weibull_breakdowns and technician.capacity <= 0:
        raise ValueError("At least one external technician is required for breakdown repair.")
    if any(item.capacity != 1 for item in machines):
        raise ValueError(
            "Each MachineInput must represent one physical capacity-one machine. "
            "Create multiple machine IDs for parallel machines."
        )
    for worker in workers:
        multipliers = [worker.default_time_multiplier] + [
            value for _, value in worker.machine_type_time_multipliers
        ]
        if any(value <= 0 for value in multipliers):
            raise ValueError(f"{worker.worker_id}: time multipliers must be positive.")

    machine_ids = {item.machine_id for item in machines}
    reliability_ids = {item.machine_id for item in reliability}
    missing = machine_ids - reliability_ids
    if missing:
        raise ValueError(f"Missing reliability inputs for machines: {sorted(missing)}")
    reliability_by_id = {item.machine_id: item for item in reliability}
    for item in reliability:
        if item.machine_id not in machine_ids:
            raise ValueError(f"Reliability input references unknown machine {item.machine_id}.")
        _ = item.weibull_scale
        numeric = [
            item.pm_duration_mean,
            item.pm_duration_cv,
            item.pm_fixed_cost,
            item.pm_cost_per_time_unit,
            item.technician_response_time_mean,
            item.technician_response_time_cv,
            item.repair_time_mean,
            item.repair_time_cv,
            item.breakdown_fixed_cost,
            item.technician_cost_per_time_unit,
        ]
        if min(numeric) < 0:
            raise ValueError(f"{item.machine_id}: maintenance inputs cannot be negative.")

    route_by_key = {item.product_key: item for item in routes}
    available_types = {item.machine_type for item in machines}
    for release in releases:
        if release.production_quantity > 0 and release.product_key not in route_by_key:
            raise ValueError(f"No route for {release.product_id}-{release.version}.")
    for route in routes:
        if not route.operations:
            raise ValueError(f"{route.product_id}-{route.version}: route is empty.")
        for operation in route.operations:
            if operation.requires_outsourcing:
                raise ValueError(f"{operation.operation_id} belongs in Module 3.")
            if operation.parts_per_cycle <= 0:
                raise ValueError(f"{operation.operation_id}: parts_per_cycle must be positive.")
            if operation.nominal_processing_time_per_cycle < 0:
                raise ValueError(f"{operation.operation_id}: processing time cannot be negative.")
            if not set(operation.eligible_machine_types) & available_types:
                raise ValueError(f"No machine can perform {operation.operation_id}.")
    return reliability_by_id


def _wear_increment(age0: float, age1: float, safe_age: float) -> float:
    return (
        max(age1 - safe_age, 0.0) ** 3
        - max(age0 - safe_age, 0.0) ** 3
    ) / (3.0 * safe_age * safe_age)


def run_machine_production(
    releases: list[ProductionRelease] | tuple[ProductionRelease, ...],
    routes: list[ProductRouteInput],
    machines: list[MachineInput],
    workers: list[WorkerInput],
    reliability: list[MachineReliabilityInput],
    technician: MaintenanceTechnicianInput,
    policy: PolicyInput,
    simulation: SimulationConfig,
    mode: ModelMode,
    base_seed: int,
    config: Module2Config = Module2Config(),
) -> Module2Result:
    """Run the Prodsys-clocked simulation with hard operation continuity.

    Worker dispatch priority is owner-specific unloading, worker-performed PM,
    setup/loading, then material/tool retrieval. A worker remains responsible
    for a machine from setup through unloading and may supervise at most the
    configured number of machines. Corrective repair uses a separate external
    technician queue. Both PM and repair renew the machine to age zero.

    After an operation finishes, the machine is reserved for the same job when
    the immediately following route operation is compatible with that physical
    machine. The reservation remains active through transport, preparation,
    setup, and any required maintenance, so no other job can be inserted
    between the linked operations.
    """

    releases = [item for item in releases if item.production_quantity > 0]
    reliability_by_id = _validate_inputs(
        releases,
        routes,
        machines,
        workers,
        reliability,
        technician,
        simulation,
        config,
        mode,
    )
    if not releases:
        columns = [
            "Time", "Order ID", "Product", "Resource", "State Type",
            "State", "Activity", "Worker", "Machine", "Technician",
        ]
        return Module2Result((), (), (), (), pd.DataFrame(columns=columns))

    route_by_key = {item.product_key: item for item in routes}
    machine_by_id = {item.machine_id: item for item in machines}
    worker_by_id = {item.worker_id: item for item in workers}
    worker_ids = sorted(worker_by_id)
    attendance_day_count = math.ceil(simulation.horizon) + 1
    if mode.stochastic_worker_attendance:
        attendance_rng = component_rng(base_seed, "worker_attendance_matrix")
        attendance_matrix = attendance_rng.random(
            (attendance_day_count, len(worker_ids))
        ) < config.worker_attendance_rate
    else:
        attendance_matrix = np.ones(
            (attendance_day_count, len(worker_ids)), dtype=bool
        )
    attendance_by_day = {
        day: {
            worker_id
            for worker_id, present in zip(worker_ids, attendance_matrix[day])
            if present
        }
        for day in range(attendance_day_count)
    }
    scheduled_by_shift = {
        shift_index: {
            worker_id
            for worker_id in worker_ids
            if worker_by_id[worker_id].shift_index in (None, shift_index)
        }
        for shift_index in range(len(config.shift_start_hours))
    }
    active_workers_by_day_shift = {
        (day, shift_index): scheduled_by_shift[shift_index] & attendance_by_day[day]
        for day in range(attendance_day_count)
        for shift_index in range(len(config.shift_start_hours))
    }

    machine_state = {item.machine_id: "idle" for item in machines}
    machine_job: dict[str, str | None] = {item.machine_id: None for item in machines}
    machine_waiting_for_unload_since: dict[str, float | None] = {
        item.machine_id: None for item in machines
    }
    machine_age = {item.machine_id: 0.0 for item in machines}
    machine_failure_index = {item.machine_id: 0 for item in machines}
    machine_pm_index = {item.machine_id: 0 for item in machines}
    machine_breakdown_index = {item.machine_id: 0 for item in machines}
    machine_failure_age: dict[str, float] = {}
    machine_continuity_job: dict[str, str | None] = {
        item.machine_id: None for item in machines
    }
    job_continuity_machine: dict[str, str] = {}

    def sample_failure_age(machine_id: str) -> float:
        if not mode.weibull_breakdowns:
            return math.inf
        item = reliability_by_id[machine_id]
        index = machine_failure_index[machine_id]
        rng = component_rng(base_seed, "weibull_failure_age", machine_id, index)
        return float(item.weibull_scale * rng.weibull(item.weibull_shape))

    for machine_id in machine_by_id:
        machine_failure_age[machine_id] = sample_failure_age(machine_id)

    worker_idle = set(worker_ids)
    worker_idle_since = {worker_id: 0.0 for worker_id in worker_ids}
    worker_machines: dict[str, set[str]] = {
        worker_id: set() for worker_id in worker_ids
    }
    machine_responsible_worker: dict[str, str | None] = {
        machine_id: None for machine_id in machine_by_id
    }
    worker_responsibility_last_update = {
        worker_id: 0.0 for worker_id in worker_ids
    }
    worker_responsibility_stats = {
        worker_id: {"any_time": 0.0, "machine_time": 0.0, "maximum": 0}
        for worker_id in worker_ids
    }
    worker_stats = {
        worker_id: {"retrieval": 0.0, "setup": 0.0, "unload": 0.0, "pm": 0.0, "count": 0}
        for worker_id in worker_ids
    }
    technician_idle = set(technician.technician_ids)
    technician_stats = {
        tech_id: {"busy": 0.0, "count": 0} for tech_id in technician.technician_ids
    }
    machine_stats = {
        machine.machine_id: {
            "productive": 0.0,
            "setup": 0.0,
            "unload": 0.0,
            "pm_count": 0,
            "pm_time": 0.0,
            "pm_cost": 0.0,
            "breakdowns": 0,
            "tech_queue": 0.0,
            "tech_response": 0.0,
            "repair": 0.0,
            "repair_cost": 0.0,
            "unload_wait": 0.0,
            "wear": 0.0,
        }
        for machine in machines
    }

    jobs: dict[str, dict[str, Any]] = {}
    prep_queue: list[tuple[float, int, str]] = []
    setup_queue: list[tuple[float, int, str]] = []
    unload_queue: list[tuple[float, int, str, str]] = []
    repair_queue: list[tuple[float, int, str, str]] = []
    # Prodsys owns the simulation clock and future-event scheduling.  The
    # factory-specific dispatch, worker, reliability, and continuity rules stay
    # in this adapter because they are stricter than Prodsys' stock policies.
    simulation_env = prodsys_sim.Environment(seed=base_seed)
    ready_events: list[tuple[float, int, str, dict[str, Any]]] = []
    event_rows: list[dict[str, Any]] = []
    seq = 0
    handover_requested = False
    last_handover_slot = (0, 0)

    def push_event(time: float, kind: str, payload: dict[str, Any]) -> None:
        nonlocal seq
        event_time = float(time)
        if event_time < simulation_env.now - 1e-12:
            raise RuntimeError(
                f"Cannot schedule {kind!r} at {event_time}; "
                f"Prodsys time is already {simulation_env.now}."
            )
        seq += 1
        scheduled = (event_time, seq, kind, payload)
        timeout = simulation_env.timeout(
            max(0.0, event_time - float(simulation_env.now))
        )
        timeout.callbacks.append(
            lambda _event, item=scheduled: heapq.heappush(ready_events, item)
        )

    def queue_push(queue, time: float, *values) -> None:
        nonlocal seq
        seq += 1
        heapq.heappush(queue, (float(time), seq, *values))

    def log(
        time,
        order_id,
        resource,
        state_type,
        state,
        activity,
        worker=None,
        machine=None,
        technician_id=None,
    ) -> None:
        if not mode.collect_event_log:
            return
        release = jobs[order_id]["release"]
        event_rows.append(
            {
                "Time": float(time),
                "Order ID": order_id,
                "Product": f"{release.product_id}-{release.version}",
                "Resource": resource,
                "State Type": state_type,
                "State": state,
                "Activity": activity,
                "Worker": worker,
                "Machine": machine,
                "Technician": technician_id,
                "Worker Assigned Machine Count": (
                    len(worker_machines[worker]) if worker in worker_machines else None
                ),
            }
        )

    for release in releases:
        jobs[release.order_id] = {
            "release": release,
            "route": route_by_key[release.product_key],
            "op_index": 0,
            "production_start": None,
            "completion": None,
            "realizations": {},
            "remaining_processing": 0.0,
            "automatic_processing": 0.0,
        }
        push_event(
            release.production_release_time,
            "operation_ready",
            {"job_id": release.order_id},
        )

    for day in range(math.ceil(simulation.horizon)):
        for start_hour in config.shift_start_hours:
            boundary = day + start_hour / 24.0
            if 0.0 < boundary <= simulation.horizon:
                push_event(boundary, "shift_change", {"job_id": None})

    def current_operation(job_id: str) -> OperationInput:
        job = jobs[job_id]
        return job["route"].operations[job["op_index"]]

    def cycles(job_id: str, operation: OperationInput) -> int:
        return math.ceil(
            jobs[job_id]["release"].production_quantity / operation.parts_per_cycle
        )

    def operation_realization(job_id: str) -> dict[str, float | int]:
        job = jobs[job_id]
        op_index = job["op_index"]
        if op_index in job["realizations"]:
            return job["realizations"][op_index]
        operation = current_operation(job_id)
        count = cycles(job_id, operation)
        processing_rng = component_rng(base_seed, "processing", job_id, op_index)
        setup_rng = component_rng(base_seed, "setup", job_id, op_index)
        clamping_rng = component_rng(base_seed, "clamping", job_id, op_index)
        realization = {
            "cycles": count,
            "processing": count
            * sample_lognormal(
                operation.nominal_processing_time_per_cycle,
                operation.processing_time_cv,
                processing_rng,
                stochastic=mode.stochastic_processing,
            ),
            "setup": sample_lognormal(
                operation.nominal_setup_time,
                operation.setup_time_cv,
                setup_rng,
                stochastic=mode.stochastic_setup_and_clamping,
            ),
            "clamping": count
            * sample_lognormal(
                operation.nominal_clamping_time_per_cycle,
                operation.clamping_time_cv,
                clamping_rng,
                stochastic=mode.stochastic_setup_and_clamping,
            ),
        }
        job["realizations"][op_index] = realization
        return realization

    def active_worker_ids(now: float) -> set[str]:
        hour = (max(now, 0.0) % 1.0) * 24.0
        shift_index = max(
            index
            for index, start_hour in enumerate(config.shift_start_hours)
            if hour >= start_hour
        )
        day = int(math.floor(max(now, 0.0)))
        return active_workers_by_day_shift[(day, shift_index)]

    def choose_idle_worker(now: float, require_machine_capacity: bool = False) -> str | None:
        candidates = worker_idle & active_worker_ids(now)
        if require_machine_capacity:
            candidates = {
                worker_id for worker_id in candidates
                if len(worker_machines[worker_id]) < config.max_machines_per_worker
            }
        if not candidates:
            return None
        return min(
            candidates,
            key=lambda item: (
                len(worker_machines[item]), worker_idle_since[item], item
            ),
        )

    def update_responsibility_clock(worker_id: str, now: float) -> None:
        previous = worker_responsibility_last_update[worker_id]
        elapsed = max(0.0, now - previous)
        count = len(worker_machines[worker_id])
        worker_responsibility_stats[worker_id]["machine_time"] += elapsed * count
        if count:
            worker_responsibility_stats[worker_id]["any_time"] += elapsed
        worker_responsibility_last_update[worker_id] = now

    def assign_machine(worker_id: str, machine_id: str, now: float) -> None:
        if machine_responsible_worker[machine_id] is not None:
            raise RuntimeError(f"{machine_id} already has a responsible worker.")
        if len(worker_machines[worker_id]) >= config.max_machines_per_worker:
            raise RuntimeError(f"{worker_id} exceeded the machine-responsibility limit.")
        update_responsibility_clock(worker_id, now)
        worker_machines[worker_id].add(machine_id)
        machine_responsible_worker[machine_id] = worker_id
        worker_responsibility_stats[worker_id]["maximum"] = max(
            worker_responsibility_stats[worker_id]["maximum"],
            len(worker_machines[worker_id]),
        )

    def release_machine(worker_id: str, machine_id: str, now: float) -> None:
        if machine_responsible_worker[machine_id] != worker_id:
            raise RuntimeError(
                f"{worker_id} cannot release {machine_id}; it is owned by "
                f"{machine_responsible_worker[machine_id]}."
            )
        update_responsibility_clock(worker_id, now)
        worker_machines[worker_id].remove(machine_id)
        machine_responsible_worker[machine_id] = None

    def hand_over_shift_responsibilities(now: float) -> None:
        active = active_worker_ids(now)
        for machine_id, previous_worker in sorted(machine_responsible_worker.items()):
            if (
                previous_worker is None
                or previous_worker in active
                or machine_state[machine_id] == "unloading"
            ):
                continue
            candidates = [
                worker_id
                for worker_id in active
                if len(worker_machines[worker_id]) < config.max_machines_per_worker
            ]
            if not candidates:
                continue
            next_worker = min(candidates, key=lambda item: (len(worker_machines[item]), item))
            release_machine(previous_worker, machine_id, now)
            assign_machine(next_worker, machine_id, now)
            job_id = machine_job[machine_id]
            if job_id is not None:
                log(
                    now,
                    job_id,
                    machine_id,
                    "worker",
                    "shift handover",
                    "transfer machine responsibility",
                    next_worker,
                    machine_id,
                )

    def select_owner_unload(now: float):
        active = active_worker_ids(now)
        candidates = []
        for entry in unload_queue:
            _, _, _, machine_id = entry
            owner = machine_responsible_worker[machine_id]
            if owner is not None and owner in worker_idle and owner in active:
                candidates.append(entry)
        if not candidates:
            return None
        entry = min(candidates)
        unload_queue.remove(entry)
        heapq.heapify(unload_queue)
        _, _, job_id, machine_id = entry
        return job_id, machine_id, machine_responsible_worker[machine_id]

    def compatible(machine: MachineInput, operation: OperationInput) -> bool:
        return machine.machine_type in operation.eligible_machine_types

    def next_operation_uses_machine(job_id: str, machine_id: str) -> bool:
        """Return whether the next route operation can stay on this machine."""
        job = jobs[job_id]
        next_index = job["op_index"] + 1
        if next_index >= len(job["route"].operations):
            return False
        return compatible(
            machine_by_id[machine_id],
            job["route"].operations[next_index],
        )

    def priority_key(entry, machine: MachineInput):
        ready_time, entry_seq, job_id = entry
        if policy.dispatch_rule == "fifo":
            # Strict machine-queue FIFO: the time this operation entered the
            # setup queue is decisive. entry_seq resolves simultaneous entries
            # reproducibly; neither order release time nor customer priority
            # is allowed to jump the queue.
            return (ready_time, entry_seq, job_id, machine.machine_id)
        if policy.dispatch_rule != "priority":
            raise ValueError(
                f"Unsupported dispatch rule: {policy.dispatch_rule!r}. "
                "Expected 'fifo' or 'priority'."
            )
        release = jobs[job_id]["release"]
        operation = current_operation(job_id)
        rank = policy.rank_for(machine.machine_id, job_id, operation.operation_id)
        return (
            rank if rank is not None else 10**9,
            -release.customer_priority,
            ready_time,
            entry_seq,
            job_id,
            machine.machine_id,
        )

    def select_setup_assignment():
        candidates = []
        for entry in setup_queue:
            job_id = entry[2]
            operation = current_operation(entry[2])
            reserved_machine = job_continuity_machine.get(job_id)
            for machine in machines:
                machine_id = machine.machine_id
                if reserved_machine is not None and machine_id != reserved_machine:
                    continue
                reservation_owner = machine_continuity_job[machine_id]
                if reservation_owner is not None and reservation_owner != job_id:
                    continue
                if machine_state[machine_id] == "idle" and compatible(machine, operation):
                    candidates.append((priority_key(entry, machine), entry, machine))
        if not candidates:
            return None
        _, entry, machine = min(candidates, key=lambda item: item[0])
        setup_queue.remove(entry)
        heapq.heapify(setup_queue)
        return entry[2], machine

    def renew_machine(machine_id: str) -> None:
        machine_age[machine_id] = 0.0
        machine_failure_index[machine_id] += 1
        machine_failure_age[machine_id] = sample_failure_age(machine_id)

    def pm_due(job_id: str, machine_id: str) -> bool:
        if not mode.preventive_maintenance:
            return False
        threshold = policy.pm_thresholds.get(
            machine_id, reliability_by_id[machine_id].safe_age
        )
        if threshold <= 0:
            raise ValueError(f"{machine_id}: PM threshold must be positive.")
        projected_age = machine_age[machine_id] + float(
            operation_realization(job_id)["processing"]
        )
        return machine_age[machine_id] > 0 and projected_age > threshold

    def start_processing_segment(now: float, job_id: str, machine_id: str) -> None:
        job = jobs[job_id]
        remaining = job["remaining_processing"]
        machine_state[machine_id] = "automatic_processing"
        log(
            now,
            job_id,
            machine_id,
            "production",
            current_operation(job_id).operation_id,
            "start or resume automatic processing",
            machine=machine_id,
        )
        time_to_failure = machine_failure_age[machine_id] - machine_age[machine_id]
        if mode.weibull_breakdowns and remaining > time_to_failure + 1e-12:
            push_event(
                now + max(0.0, time_to_failure),
                "breakdown",
                {
                    "job_id": job_id,
                    "machine_id": machine_id,
                    "productive_segment": max(0.0, time_to_failure),
                },
            )
        else:
            push_event(
                now + remaining,
                "automatic_done",
                {
                    "job_id": job_id,
                    "machine_id": machine_id,
                    "productive_segment": remaining,
                },
            )

    def dispatch_technicians(now: float) -> None:
        while technician_idle and repair_queue:
            failure_time, _, job_id, machine_id = heapq.heappop(repair_queue)
            technician_id = min(technician_idle)
            technician_idle.remove(technician_id)
            item = reliability_by_id[machine_id]
            breakdown_index = machine_breakdown_index[machine_id]
            response_rng = component_rng(
                base_seed, "technician_response", machine_id, breakdown_index
            )
            repair_rng = component_rng(
                base_seed, "repair_duration", machine_id, breakdown_index
            )
            response = sample_lognormal(
                item.technician_response_time_mean,
                item.technician_response_time_cv,
                response_rng,
                stochastic=mode.stochastic_repair,
            )
            repair = sample_lognormal(
                item.repair_time_mean,
                item.repair_time_cv,
                repair_rng,
                stochastic=mode.stochastic_repair,
            )
            queue_time = now - failure_time
            machine_stats[machine_id]["tech_queue"] += queue_time
            machine_state[machine_id] = "corrective_repair"
            log(
                now,
                job_id,
                technician_id,
                "maintenance",
                "external technician response and repair",
                "start state",
                machine=machine_id,
                technician_id=technician_id,
            )
            push_event(
                now + response + repair,
                "repair_done",
                {
                    "job_id": job_id,
                    "machine_id": machine_id,
                    "technician_id": technician_id,
                    "response": response,
                    "repair": repair,
                },
            )

    def dispatch_workers(now: float) -> None:
        nonlocal handover_requested, last_handover_slot
        day = int(math.floor(max(now, 0.0)))
        hour = (max(now, 0.0) % 1.0) * 24.0
        shift_index = max(
            index
            for index, start_hour in enumerate(config.shift_start_hours)
            if hour >= start_hour
        )
        current_slot = (day, shift_index)
        if current_slot != last_handover_slot:
            handover_requested = True
            last_handover_slot = current_slot
        if handover_requested:
            hand_over_shift_responsibilities(now)
            handover_requested = False
        while True:
            # A completed machine can only be unloaded by the worker who set it
            # up and remained responsible throughout automatic processing.
            unload_assignment = select_owner_unload(now)
            if unload_assignment is not None:
                job_id, machine_id, worker_id = unload_assignment
                operation = current_operation(job_id)
                count = int(operation_realization(job_id)["cycles"])
                worker = worker_by_id[worker_id]
                duration = (
                    count
                    * config.unloading_time_per_cycle
                    * worker.multiplier_for(machine_by_id[machine_id].machine_type)
                )
                worker_idle.remove(worker_id)
                machine_state[machine_id] = "unloading"
                waiting_since = machine_waiting_for_unload_since[machine_id]
                if waiting_since is not None:
                    machine_stats[machine_id]["unload_wait"] += now - waiting_since
                log(
                    now,
                    job_id,
                    worker_id,
                    "worker",
                    "unloading",
                    "start state",
                    worker_id,
                    machine_id,
                )
                push_event(
                    now + duration,
                    "unload_done",
                    {
                        "job_id": job_id,
                        "machine_id": machine_id,
                        "worker_id": worker_id,
                        "duration": duration,
                    },
                )
                continue

            worker_id = choose_idle_worker(now, require_machine_capacity=True)
            assignment = select_setup_assignment() if worker_id is not None else None
            if assignment is not None and worker_id is not None:
                job_id, machine = assignment
                worker = worker_by_id[worker_id]
                if pm_due(job_id, machine.machine_id):
                    item = reliability_by_id[machine.machine_id]
                    pm_index = machine_pm_index[machine.machine_id]
                    pm_rng = component_rng(
                        base_seed, "pm_duration", machine.machine_id, pm_index
                    )
                    duration = sample_lognormal(
                        item.pm_duration_mean,
                        item.pm_duration_cv,
                        pm_rng,
                        stochastic=mode.stochastic_pm_duration,
                    ) * worker.multiplier_for(machine.machine_type)
                    machine_pm_index[machine.machine_id] += 1
                    worker_idle.remove(worker_id)
                    machine_state[machine.machine_id] = "preventive_maintenance"
                    machine_job[machine.machine_id] = job_id
                    log(
                        now,
                        job_id,
                        worker_id,
                        "maintenance",
                        "worker preventive maintenance",
                        "start state",
                        worker_id,
                        machine.machine_id,
                    )
                    push_event(
                        now + duration,
                        "pm_done",
                        {
                            "job_id": job_id,
                            "machine_id": machine.machine_id,
                            "worker_id": worker_id,
                            "duration": duration,
                        },
                    )
                    continue

                realization = operation_realization(job_id)
                duration = (
                    float(realization["setup"]) + float(realization["clamping"])
                ) * worker.multiplier_for(machine.machine_type)
                worker_idle.remove(worker_id)
                assign_machine(worker_id, machine.machine_id, now)
                machine_state[machine.machine_id] = "setup_load"
                machine_job[machine.machine_id] = job_id
                if jobs[job_id]["production_start"] is None:
                    jobs[job_id]["production_start"] = now
                log(
                    now,
                    job_id,
                    machine.machine_id,
                    "production",
                    current_operation(job_id).operation_id,
                    "start setup/load",
                    worker_id,
                    machine.machine_id,
                )
                push_event(
                    now + duration,
                    "setup_done",
                    {
                        "job_id": job_id,
                        "machine_id": machine.machine_id,
                        "worker_id": worker_id,
                        "duration": duration,
                    },
                )
                continue

            worker_id = choose_idle_worker(now, require_machine_capacity=False)
            if prep_queue and worker_id is not None:
                _, _, job_id = heapq.heappop(prep_queue)
                worker = worker_by_id[worker_id]
                op_index = jobs[job_id]["op_index"]
                nominal = (
                    config.material_retrieval_time
                    + config.cutting_tool_retrieval_time
                )
                retrieval_rng = component_rng(
                    base_seed, "retrieval", job_id, op_index
                )
                duration = sample_lognormal(
                    nominal,
                    config.retrieval_time_cv,
                    retrieval_rng,
                    stochastic=mode.stochastic_setup_and_clamping,
                ) * worker.default_time_multiplier
                worker_idle.remove(worker_id)
                log(
                    now,
                    job_id,
                    worker_id,
                    "worker",
                    "material/tool retrieval",
                    "start state",
                    worker_id,
                )
                push_event(
                    now + duration,
                    "prep_done",
                    {
                        "job_id": job_id,
                        "worker_id": worker_id,
                        "duration": duration,
                    },
                )
                continue
            return

    now = 0.0
    while ready_events or simulation_env.peek() <= simulation.horizon:
        if not ready_events:
            simulation_env.step()
            continue
        now, _, kind, payload = heapq.heappop(ready_events)
        job_id = payload.get("job_id")

        if kind == "shift_change":
            handover_requested = True
        elif kind == "operation_ready":
            queue_push(prep_queue, now, job_id)
        elif kind == "prep_done":
            worker_id = payload["worker_id"]
            worker_idle.add(worker_id)
            worker_idle_since[worker_id] = now
            worker_stats[worker_id]["retrieval"] += payload["duration"]
            worker_stats[worker_id]["count"] += 1
            log(
                now,
                job_id,
                worker_id,
                "worker",
                "material/tool retrieval",
                "end state",
                worker_id,
            )
            queue_push(setup_queue, now, job_id)
        elif kind == "pm_done":
            machine_id = payload["machine_id"]
            worker_id = payload["worker_id"]
            duration = payload["duration"]
            item = reliability_by_id[machine_id]
            worker_idle.add(worker_id)
            worker_idle_since[worker_id] = now
            worker_stats[worker_id]["pm"] += duration
            worker_stats[worker_id]["count"] += 1
            machine_stats[machine_id]["pm_count"] += 1
            machine_stats[machine_id]["pm_time"] += duration
            machine_stats[machine_id]["pm_cost"] += (
                item.pm_fixed_cost + duration * item.pm_cost_per_time_unit
            )
            renew_machine(machine_id)
            machine_state[machine_id] = "idle"
            machine_job[machine_id] = None
            log(
                now,
                job_id,
                worker_id,
                "maintenance",
                "worker preventive maintenance",
                "end state; machine renewed",
                worker_id,
                machine_id,
            )
            queue_push(setup_queue, now, job_id)
        elif kind == "setup_done":
            machine_id = payload["machine_id"]
            worker_id = payload["worker_id"]
            duration = payload["duration"]
            worker_idle.add(worker_id)
            worker_idle_since[worker_id] = now
            worker_stats[worker_id]["setup"] += duration
            worker_stats[worker_id]["count"] += 1
            machine_stats[machine_id]["setup"] += duration
            jobs[job_id]["remaining_processing"] = float(
                operation_realization(job_id)["processing"]
            )
            start_processing_segment(now, job_id, machine_id)
        elif kind == "breakdown":
            machine_id = payload["machine_id"]
            segment = payload["productive_segment"]
            age0 = machine_age[machine_id]
            machine_age[machine_id] += segment
            machine_stats[machine_id]["productive"] += segment
            machine_stats[machine_id]["wear"] += _wear_increment(
                age0,
                machine_age[machine_id],
                reliability_by_id[machine_id].safe_age,
            )
            jobs[job_id]["remaining_processing"] -= segment
            jobs[job_id]["automatic_processing"] += segment
            machine_stats[machine_id]["breakdowns"] += 1
            machine_breakdown_index[machine_id] += 1
            machine_state[machine_id] = "failed_waiting_for_technician"
            log(
                now,
                job_id,
                machine_id,
                "breakdown",
                "failed waiting for external technician",
                "breakdown",
                machine=machine_id,
            )
            queue_push(repair_queue, now, job_id, machine_id)
        elif kind == "repair_done":
            machine_id = payload["machine_id"]
            technician_id = payload["technician_id"]
            response = payload["response"]
            repair = payload["repair"]
            item = reliability_by_id[machine_id]
            technician_idle.add(technician_id)
            technician_stats[technician_id]["busy"] += response + repair
            technician_stats[technician_id]["count"] += 1
            machine_stats[machine_id]["tech_response"] += response
            machine_stats[machine_id]["repair"] += repair
            machine_stats[machine_id]["repair_cost"] += (
                item.breakdown_fixed_cost
                + (response + repair) * item.technician_cost_per_time_unit
            )
            renew_machine(machine_id)
            log(
                now,
                job_id,
                technician_id,
                "maintenance",
                "corrective repair",
                "end state; machine renewed",
                machine=machine_id,
                technician_id=technician_id,
            )
            start_processing_segment(now, job_id, machine_id)
        elif kind == "automatic_done":
            machine_id = payload["machine_id"]
            segment = payload["productive_segment"]
            age0 = machine_age[machine_id]
            machine_age[machine_id] += segment
            machine_stats[machine_id]["productive"] += segment
            machine_stats[machine_id]["wear"] += _wear_increment(
                age0,
                machine_age[machine_id],
                reliability_by_id[machine_id].safe_age,
            )
            jobs[job_id]["remaining_processing"] = 0.0
            jobs[job_id]["automatic_processing"] += segment
            machine_state[machine_id] = "waiting_for_unload"
            machine_waiting_for_unload_since[machine_id] = now
            log(
                now,
                job_id,
                machine_id,
                "production",
                current_operation(job_id).operation_id,
                "automatic processing complete; waiting for unload",
                machine=machine_id,
            )
            queue_push(unload_queue, now, job_id, machine_id)
        elif kind == "unload_done":
            machine_id = payload["machine_id"]
            worker_id = payload["worker_id"]
            duration = payload["duration"]
            worker_idle.add(worker_id)
            worker_idle_since[worker_id] = now
            worker_stats[worker_id]["unload"] += duration
            worker_stats[worker_id]["count"] += 1
            machine_stats[machine_id]["unload"] += duration
            log(
                now,
                job_id,
                worker_id,
                "worker",
                "unloading",
                "end state",
                worker_id,
                machine_id,
            )
            machine_state[machine_id] = "idle"
            machine_job[machine_id] = None
            machine_waiting_for_unload_since[machine_id] = None
            release_machine(worker_id, machine_id, now)
            handover_requested = True

            continue_on_same_machine = next_operation_uses_machine(
                job_id, machine_id
            )
            if continue_on_same_machine:
                previous_owner = machine_continuity_job[machine_id]
                if previous_owner not in (None, job_id):
                    raise RuntimeError(
                        f"{machine_id} is reserved for {previous_owner}, "
                        f"not {job_id}."
                    )
                machine_continuity_job[machine_id] = job_id
                job_continuity_machine[job_id] = machine_id
                log(
                    now,
                    job_id,
                    machine_id,
                    "continuity",
                    current_operation(job_id).operation_id,
                    "reserve machine for next compatible operation",
                    machine=machine_id,
                )
            else:
                reserved_machine = job_continuity_machine.pop(job_id, None)
                if reserved_machine is not None:
                    if machine_continuity_job[reserved_machine] != job_id:
                        raise RuntimeError(
                            f"Inconsistent continuity reservation for {job_id}."
                        )
                    machine_continuity_job[reserved_machine] = None
                    log(
                        now,
                        job_id,
                        reserved_machine,
                        "continuity",
                        current_operation(job_id).operation_id,
                        "release continuity reservation",
                        machine=reserved_machine,
                    )
            jobs[job_id]["op_index"] += 1
            completed_op_index = jobs[job_id]["op_index"] - 1
            transport_rng = component_rng(
                base_seed, "transport", job_id, completed_op_index
            )
            duration = sample_lognormal(
                config.transport_time,
                config.transport_time_cv,
                transport_rng,
                stochastic=mode.stochastic_setup_and_clamping,
            )
            push_event(now + duration, "transport_done", {"job_id": job_id})
        elif kind == "transport_done":
            job = jobs[job_id]
            if job["op_index"] >= len(job["route"].operations):
                job["completion"] = now
                log(
                    now,
                    job_id,
                    f"sink__{job_id}",
                    "sink",
                    "finished product",
                    "finished product",
                )
            else:
                queue_push(prep_queue, now, job_id)

        dispatch_technicians(now)
        dispatch_workers(now)

    job_results = []
    for job_id, job in jobs.items():
        release = job["release"]
        completion = job["completion"]
        start = job["production_start"]
        operations = job["route"].operations
        completed_operation_count = min(job["op_index"], len(operations))
        remaining_operations = operations[completed_operation_count:]
        remaining_nominal_processing_time = sum(
            math.ceil(release.production_quantity / operation.parts_per_cycle)
            * operation.nominal_processing_time_per_cycle
            for operation in remaining_operations
        )
        job_results.append(
            JobProductionResult(
                order_id=job_id,
                product_id=release.product_id,
                version=release.version,
                production_quantity=release.production_quantity,
                release_time=release.production_release_time,
                due_time=release.due_time,
                production_start=start,
                completion_time=completion,
                initial_queue_time=(
                    start - release.production_release_time if start is not None else None
                ),
                automatic_processing_time=job["automatic_processing"],
                manufacturing_flow_time=(
                    completion - release.production_release_time
                    if completion is not None
                    else None
                ),
                tardiness=(
                    max(0.0, completion - release.due_time)
                    if completion is not None
                    else None
                ),
                completed=completion is not None,
                completed_operation_count=completed_operation_count,
                total_operation_count=len(operations),
                remaining_operation_count=len(remaining_operations),
                remaining_nominal_processing_time=(
                    remaining_nominal_processing_time
                ),
            )
        )

    machine_results = []
    for machine in machines:
        stat = machine_stats[machine.machine_id]
        planned = simulation.horizon
        failure_downtime = stat["tech_queue"] + stat["tech_response"] + stat["repair"]
        maintenance_downtime = stat["pm_time"] + failure_downtime
        occupied = (
            stat["productive"]
            + stat["setup"]
            + stat["unload"]
            + maintenance_downtime
            + stat["unload_wait"]
        )
        machine_results.append(
            MachinePerformance(
                machine_id=machine.machine_id,
                machine_type=machine.machine_type,
                productive_time=stat["productive"],
                setup_and_load_time=stat["setup"],
                unloading_time=stat["unload"],
                preventive_maintenance_count=stat["pm_count"],
                preventive_maintenance_time=stat["pm_time"],
                preventive_maintenance_cost=stat["pm_cost"],
                breakdown_count=stat["breakdowns"],
                technician_queue_time=stat["tech_queue"],
                technician_response_time=stat["tech_response"],
                repair_time=stat["repair"],
                repair_cost=stat["repair_cost"],
                waiting_for_unload_time=stat["unload_wait"],
                ending_productive_age=machine_age[machine.machine_id],
                wear_index=stat["wear"] / reliability_by_id[machine.machine_id].safe_age,
                occupied_utilization=min(1.0, occupied / planned),
                availability=max(0.0, 1.0 - maintenance_downtime / planned),
                operating_cost=(
                    stat["productive"] + stat["setup"] + stat["unload"]
                )
                * machine.cost_per_time_unit,
            )
        )

    scheduled_shift_count_by_worker = {}
    attended_shift_count_by_worker = {}
    available_time_by_worker = {}
    for worker in workers:
        if worker.shift_index is None:
            shift_start, shift_end = 0.0, 1.0
        else:
            shift_start = config.shift_start_hours[worker.shift_index] / 24.0
            shift_end = (
                config.shift_start_hours[worker.shift_index + 1] / 24.0
                if worker.shift_index + 1 < len(config.shift_start_hours)
                else 1.0
            )
        scheduled = attended = 0
        available_time = 0.0
        for day in range(math.ceil(simulation.horizon)):
            duration = max(
                0.0,
                min(simulation.horizon, day + shift_end)
                - max(0.0, day + shift_start),
            )
            if duration <= 0.0:
                continue
            scheduled += 1
            if worker.worker_id in attendance_by_day[day]:
                attended += 1
                available_time += duration
        scheduled_shift_count_by_worker[worker.worker_id] = scheduled
        attended_shift_count_by_worker[worker.worker_id] = attended
        available_time_by_worker[worker.worker_id] = available_time

    worker_results = []
    for worker_id in worker_ids:
        update_responsibility_clock(worker_id, simulation.horizon)
    for worker in workers:
        stat = worker_stats[worker.worker_id]
        responsibility = worker_responsibility_stats[worker.worker_id]
        busy = stat["retrieval"] + stat["setup"] + stat["unload"] + stat["pm"]
        scheduled_shift_count = scheduled_shift_count_by_worker[worker.worker_id]
        attended_shift_count = attended_shift_count_by_worker[worker.worker_id]
        denominator = available_time_by_worker[worker.worker_id]
        worker_results.append(
            WorkerPerformance(
                worker_id=worker.worker_id,
                busy_time=busy,
                utilization=busy / denominator if denominator else 0.0,
                retrieval_time=stat["retrieval"],
                setup_and_load_time=stat["setup"],
                unloading_time=stat["unload"],
                preventive_maintenance_time=stat["pm"],
                activities_completed=stat["count"],
                maximum_simultaneous_machine_responsibilities=int(
                    responsibility["maximum"]
                ),
                time_responsible_for_at_least_one_machine=responsibility["any_time"],
                machine_responsibility_time=responsibility["machine_time"],
                scheduled_shift_count=scheduled_shift_count,
                attended_shift_count=attended_shift_count,
                observed_attendance_rate=(
                    attended_shift_count / scheduled_shift_count
                    if scheduled_shift_count
                    else 0.0
                ),
            )
        )

    technician_results = tuple(
        TechnicianPerformance(
            technician_id=technician_id,
            busy_time=stat["busy"],
            utilization=stat["busy"] / simulation.horizon,
            repairs_completed=stat["count"],
        )
        for technician_id, stat in technician_stats.items()
    )
    columns = [
        "Time",
        "Order ID",
        "Product",
        "Resource",
        "State Type",
        "State",
        "Activity",
        "Worker",
        "Machine",
        "Technician",
        "Worker Assigned Machine Count",
    ]
    event_log = (
        pd.DataFrame(event_rows, columns=columns)
        .sort_values(["Time", "Order ID"], kind="stable")
        .reset_index(drop=True)
    )
    return Module2Result(
        tuple(job_results),
        tuple(machine_results),
        tuple(worker_results),
        technician_results,
        event_log,
    )
