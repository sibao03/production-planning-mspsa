"""Module 6: shipment, loss in transit, and delivery performance."""

from __future__ import annotations

from dataclasses import dataclass

from common_data import ModelMode, SimulationConfig, component_rng, sample_lognormal
from orders_materials import ProductionRelease
from warehouse import WarehouseJobResult


@dataclass(frozen=True)
class ShipmentConfig:
    nominal_shipping_time: float
    shipping_time_cv: float
    loss_probability_per_part: float = 0.0001


@dataclass(frozen=True)
class ShipmentJobResult:
    order_id: str
    product_id: str
    version: str
    ordered_quantity: int
    released_quantity: int
    lost_quantity: int
    delivered_quantity: int
    unfulfilled_quantity: int
    ship_time: float | None
    sampled_shipping_time: float | None
    delivery_time: float | None
    due_time: float
    delivery_difference: float | None
    delivery_band: str
    on_time_quantity: int
    completed_within_horizon: bool


@dataclass(frozen=True)
class Module6Result:
    jobs: tuple[ShipmentJobResult, ...]

    @property
    def total_delivered_quantity(self) -> int:
        return sum(item.delivered_quantity for item in self.jobs)

    @property
    def total_lost_quantity(self) -> int:
        return sum(item.lost_quantity for item in self.jobs)

    @property
    def total_unfulfilled_quantity(self) -> int:
        return sum(item.unfulfilled_quantity for item in self.jobs)

    @property
    def quantity_weighted_otd(self) -> float:
        total = sum(item.ordered_quantity for item in self.jobs)
        on_time = sum(item.on_time_quantity for item in self.jobs)
        return on_time / total if total else 0.0

    @property
    def conventional_order_otd(self) -> float:
        if not self.jobs:
            return 0.0
        on_time = sum(
            item.delivered_quantity == item.ordered_quantity
            and item.delivery_time is not None
            and item.delivery_time <= item.due_time
            for item in self.jobs
        )
        return on_time / len(self.jobs)


def classify_delivery_band(delivery_time: float | None, due_time: float) -> str:
    if delivery_time is None:
        return "UNDELIVERED"
    difference = delivery_time - due_time
    if difference < -5:
        return "A"
    if difference <= 0:
        return "B"
    if difference <= 1:
        return "C"
    if difference <= 4:
        return "D"
    if difference <= 15:
        return "E"
    return "F"


def run_shipments(
    warehouse_jobs: tuple[WarehouseJobResult, ...] | list[WarehouseJobResult],
    releases: tuple[ProductionRelease, ...] | list[ProductionRelease],
    config: ShipmentConfig,
    simulation: SimulationConfig,
    mode: ModelMode,
    base_seed: int,
) -> Module6Result:
    if config.nominal_shipping_time < 0 or config.shipping_time_cv < 0:
        raise ValueError("Shipping times and variation cannot be negative.")
    if not 0.0 <= config.loss_probability_per_part <= 1.0:
        raise ValueError("Shipping loss probability must be between zero and one.")
    release_by_order = {item.order_id: item for item in releases}
    if len(release_by_order) != len(releases):
        raise ValueError("Production release order IDs must be unique.")

    results = []
    for warehouse_job in warehouse_jobs:
        release = release_by_order[warehouse_job.order_id]
        released = warehouse_job.quantity_released_for_shipment
        ship_time = warehouse_job.ready_for_shipment_time
        if released == 0 or ship_time is None:
            shipping_time = delivery_time = None
            lost = delivered = 0
        else:
            time_rng = component_rng(base_seed, "shipping_time", release.order_id)
            shipping_time = sample_lognormal(
                config.nominal_shipping_time,
                config.shipping_time_cv,
                time_rng,
                stochastic=mode.stochastic_shipping,
            )
            delivery_time = ship_time + shipping_time
            if mode.stochastic_shipping_loss:
                loss_rng = component_rng(base_seed, "shipping_loss", release.order_id)
                lost = int(loss_rng.binomial(released, config.loss_probability_per_part))
            else:
                lost = 0
            delivered = released - lost
        band = classify_delivery_band(delivery_time, release.due_time)
        # Preserve the earlier model's definition: delivery bands B and C earn credit.
        on_time_quantity = delivered if band in {"B", "C"} else 0
        results.append(
            ShipmentJobResult(
                warehouse_job.order_id,
                warehouse_job.product_id,
                warehouse_job.version,
                warehouse_job.ordered_quantity,
                released,
                lost,
                delivered,
                warehouse_job.ordered_quantity - delivered,
                ship_time,
                shipping_time,
                delivery_time,
                release.due_time,
                delivery_time - release.due_time if delivery_time is not None else None,
                band,
                on_time_quantity,
                delivery_time is not None and delivery_time <= simulation.horizon,
            )
        )
    return Module6Result(tuple(results))
