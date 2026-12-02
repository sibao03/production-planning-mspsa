"""Module 1: orders, finished inventory, materials, and production release."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from common_data import (
    ModelMode,
    OrderInput,
    ProductKey,
    component_rng,
    ensure_unique,
    sample_lognormal,
)


@dataclass(frozen=True)
class RawMaterialInput:
    material_id: str
    initial_inventory: float
    unit_cost: float
    supplier_lead_time: float
    supplier_lead_time_cv: float = 0.0
    purchase_fixed_cost: float = 0.0


@dataclass(frozen=True)
class ProductInput:
    product_id: str
    version: str
    bill_of_materials: tuple[tuple[str, float], ...]
    initial_finished_inventory: int = 0
    production_allowance_rate: float = 0.0
    raw_material_lead_time_mean: float = 0.0
    raw_material_lead_time_cv: float = 0.0

    @property
    def product_key(self) -> ProductKey:
        return ProductKey(self.product_id, self.version)


@dataclass
class InventoryState:
    raw_materials: dict[str, float]
    finished_goods: dict[ProductKey, int]


@dataclass(frozen=True)
class MaterialPurchase:
    order_id: str
    material_id: str
    quantity: float
    order_time: float
    nominal_lead_time: float
    sampled_lead_time: float
    arrival_time: float
    variable_cost: float
    fixed_cost: float

    @property
    def total_cost(self) -> float:
        return self.variable_cost + self.fixed_cost


@dataclass(frozen=True)
class ProductionRelease:
    order_id: str
    product_id: str
    version: str
    ordered_quantity: int
    quantity_from_finished_stock: int
    net_quantity_to_produce: int
    production_allowance_rate: float
    allowance_quantity: int
    production_quantity: int
    original_arrival_time: float
    production_release_time: float
    nominal_raw_material_lead_time: float
    sampled_raw_material_lead_time: float
    due_time: float
    customer_priority: int
    material_waiting_time: float
    material_purchase_cost: float
    purchases: tuple[MaterialPurchase, ...] = ()

    @property
    def product_key(self) -> ProductKey:
        return ProductKey(self.product_id, self.version)


@dataclass(frozen=True)
class Module1Result:
    production_releases: tuple[ProductionRelease, ...]
    ending_inventory: InventoryState

    @property
    def purchases(self) -> tuple[MaterialPurchase, ...]:
        return tuple(
            purchase
            for release in self.production_releases
            for purchase in release.purchases
        )


def create_initial_inventory(
    materials: list[RawMaterialInput],
    products: list[ProductInput],
) -> InventoryState:
    return InventoryState(
        raw_materials={item.material_id: item.initial_inventory for item in materials},
        finished_goods={
            item.product_key: item.initial_finished_inventory for item in products
        },
    )


def _validate_inputs(orders, products, materials) -> None:
    ensure_unique((item.order_id for item in orders), "Order IDs")
    ensure_unique((item.product_key for item in products), "Product/version keys")
    ensure_unique((item.material_id for item in materials), "Material IDs")
    if any(item.initial_inventory < 0 for item in materials):
        raise ValueError("Initial raw-material inventory cannot be negative.")
    if any(item.initial_finished_inventory < 0 for item in products):
        raise ValueError("Initial finished inventory cannot be negative.")


def prepare_production_releases(
    orders: list[OrderInput],
    products: list[ProductInput],
    materials: list[RawMaterialInput],
    inventory: InventoryState,
    base_seed: int,
    mode: ModelMode,
    finished_stock_allocations: dict[str, int] | None = None,
) -> list[ProductionRelease]:
    """Reserve stock and materials, purchasing order-specific shortages."""

    _validate_inputs(orders, products, materials)
    product_by_key = {item.product_key: item for item in products}
    material_by_id = {item.material_id: item for item in materials}
    releases: list[ProductionRelease] = []

    for order in sorted(
        orders,
        key=lambda item: (
            item.arrival_time,
            -item.customer_priority,
            item.due_time,
            item.order_id,
        ),
    ):
        if order.quantity <= 0:
            raise ValueError(f"Order {order.order_id} must have a positive quantity.")
        if order.arrival_time < 0:
            raise ValueError(f"Order {order.order_id} cannot arrive before time zero.")
        if order.due_time < order.arrival_time:
            raise ValueError(f"Order {order.order_id} is due before it arrives.")
        if order.product_key not in product_by_key:
            raise ValueError(
                f"Order {order.order_id} requests undefined product/version "
                f"{order.product_id}-{order.version}."
            )

        product = product_by_key[order.product_key]
        if not 0.0 <= product.production_allowance_rate <= 1.0:
            raise ValueError(
                f"{product.product_id}-{product.version}: production allowance "
                "must be between zero and one."
            )

        if finished_stock_allocations is None:
            available_finished = inventory.finished_goods[order.product_key]
            from_finished = min(order.quantity, available_finished)
            inventory.finished_goods[order.product_key] -= from_finished
        else:
            from_finished = int(
                finished_stock_allocations.get(order.order_id, 0)
            )
            if not 0 <= from_finished <= order.quantity:
                raise ValueError(
                    f"{order.order_id}: finished-stock allocation must be "
                    "between zero and the ordered quantity."
                )
        net_quantity = order.quantity - from_finished
        production_quantity = math.ceil(
            net_quantity * (1.0 + product.production_allowance_rate)
        )
        allowance_quantity = production_quantity - net_quantity

        purchases: list[MaterialPurchase] = []
        nominal_raw_material_lead_time = 0.0
        sampled_raw_material_lead_time = 0.0
        release_time = order.arrival_time
        if net_quantity > 0:
            nominal_raw_material_lead_time = product.raw_material_lead_time_mean
            rng = component_rng(
                base_seed,
                "order_raw_material_lead_time",
                order.order_id,
            )
            sampled_raw_material_lead_time = sample_lognormal(
                product.raw_material_lead_time_mean,
                product.raw_material_lead_time_cv,
                rng,
                stochastic=mode.stochastic_material_lead_times,
            )
            release_time += sampled_raw_material_lead_time
        for material_id, quantity_per_unit in product.bill_of_materials:
            if material_id not in material_by_id:
                raise ValueError(
                    f"{product.product_id}-{product.version} requires undefined "
                    f"material {material_id}."
                )
            if quantity_per_unit < 0:
                raise ValueError(f"{material_id}: quantity per unit cannot be negative.")

            required = production_quantity * quantity_per_unit
            available = inventory.raw_materials.get(material_id, 0.0)
            from_inventory = min(required, available)
            inventory.raw_materials[material_id] = available - from_inventory
            shortage = required - from_inventory
            if shortage <= 0:
                continue

            material = material_by_id[material_id]
            rng = component_rng(
                base_seed, "material_lead_time", order.order_id, material_id
            )
            lead_time = sample_lognormal(
                material.supplier_lead_time,
                material.supplier_lead_time_cv,
                rng,
                stochastic=mode.stochastic_material_lead_times,
            )
            arrival_time = order.arrival_time + lead_time
            purchase = MaterialPurchase(
                order_id=order.order_id,
                material_id=material_id,
                quantity=shortage,
                order_time=order.arrival_time,
                nominal_lead_time=material.supplier_lead_time,
                sampled_lead_time=lead_time,
                arrival_time=arrival_time,
                variable_cost=shortage * material.unit_cost,
                fixed_cost=material.purchase_fixed_cost,
            )
            purchases.append(purchase)
            release_time = max(release_time, arrival_time)

        releases.append(
            ProductionRelease(
                order_id=order.order_id,
                product_id=order.product_id,
                version=order.version,
                ordered_quantity=order.quantity,
                quantity_from_finished_stock=from_finished,
                net_quantity_to_produce=net_quantity,
                production_allowance_rate=product.production_allowance_rate,
                allowance_quantity=allowance_quantity,
                production_quantity=production_quantity,
                original_arrival_time=order.arrival_time,
                production_release_time=release_time,
                nominal_raw_material_lead_time=(
                    nominal_raw_material_lead_time
                ),
                sampled_raw_material_lead_time=(
                    sampled_raw_material_lead_time
                ),
                due_time=order.due_time,
                customer_priority=order.customer_priority,
                material_waiting_time=release_time - order.arrival_time,
                material_purchase_cost=sum(item.total_cost for item in purchases),
                purchases=tuple(purchases),
            )
        )

    return releases


def run_orders_and_materials(
    orders: list[OrderInput],
    products: list[ProductInput],
    materials: list[RawMaterialInput],
    base_seed: int,
    mode: ModelMode,
    finished_stock_allocations: dict[str, int] | None = None,
) -> Module1Result:
    inventory = create_initial_inventory(materials, products)
    releases = prepare_production_releases(
        orders,
        products,
        materials,
        inventory,
        base_seed,
        mode,
        finished_stock_allocations,
    )
    return Module1Result(tuple(releases), inventory)
