"""Shared, time-aware finished-goods inventory and surplus allocation."""

from __future__ import annotations

from dataclasses import dataclass, replace

from common_data import OrderInput
from inspection import InspectionJobResult
from orders_materials import ProductInput, ProductionRelease
from shipment import ShipmentJobResult


@dataclass(frozen=True)
class FinishedGoodsAllocation:
    product_id: str
    source_order_id: str | None
    destination_order_id: str
    quantity: int
    inventory_entry_time: float
    allocation_time: float
    inventory_exit_time: float
    reservation_holding_time: float
    holding_time: float


@dataclass(frozen=True)
class FinishedGoodsEndingLot:
    product_id: str
    source_order_id: str | None
    quantity: int
    inventory_entry_time: float
    age_at_cutoff: float


@dataclass(frozen=True)
class FinishedGoodsInventoryResult:
    allocations: tuple[tuple[str, int], ...]
    transactions: tuple[FinishedGoodsAllocation, ...]
    ending_lots: tuple[FinishedGoodsEndingLot, ...]
    total_initial_inventory: int
    total_produced_surplus: int
    total_allocated_quantity: int
    total_reused_surplus_quantity: int
    total_ending_inventory: int
    total_reservation_inventory_time: float
    total_inventory_time: float
    reconciliation_iterations: int = 1

    @property
    def allocation_by_order(self) -> dict[str, int]:
        return dict(self.allocations)

    @property
    def ending_inventory_by_product(self) -> dict[str, int]:
        result: dict[str, int] = {}
        for lot in self.ending_lots:
            result[lot.product_id] = result.get(lot.product_id, 0) + lot.quantity
        return result

    def with_reconciliation_iterations(
        self, iterations: int
    ) -> "FinishedGoodsInventoryResult":
        return replace(self, reconciliation_iterations=int(iterations))


@dataclass
class _AvailableLot:
    product_id: str
    source_order_id: str | None
    quantity: int
    entry_time: float
    sequence: int


def build_finished_goods_inventory(
    orders: tuple[OrderInput, ...] | list[OrderInput],
    products: tuple[ProductInput, ...] | list[ProductInput],
    releases: tuple[ProductionRelease, ...] | list[ProductionRelease],
    inspection_jobs: tuple[InspectionJobResult, ...] | list[InspectionJobResult],
    shipment_jobs: tuple[ShipmentJobResult, ...] | list[ShipmentJobResult],
    cutoff: float,
) -> FinishedGoodsInventoryResult:
    """Allocate only inventory physically available at each order arrival.

    Product versions are intentionally ignored. Initial stock is available at
    time zero. Produced surplus becomes available only when inspection is
    complete, and FIFO lots are reserved immediately when a later order arrives.
    Reserved units remain physically in inventory until the destination order
    ships, or until the cutoff when shipment has not occurred by month end.
    """

    if cutoff < 0:
        raise ValueError("Finished-goods inventory cutoff cannot be negative.")

    inspection_by_order = {item.order_id: item for item in inspection_jobs}
    shipment_by_order = {item.order_id: item for item in shipment_jobs}
    if len({item.order_id for item in orders}) != len(orders):
        raise ValueError("Finished-goods inventory requires unique order IDs.")
    if len({item.order_id for item in releases}) != len(releases):
        raise ValueError("Production releases must have unique order IDs.")
    if len(inspection_by_order) != len(inspection_jobs):
        raise ValueError("Inspection jobs must have unique order IDs.")
    if len(shipment_by_order) != len(shipment_jobs):
        raise ValueError("Shipment jobs must have unique order IDs.")

    initial_by_product: dict[str, int] = {}
    for product in products:
        if product.initial_finished_inventory < 0:
            raise ValueError("Initial finished inventory cannot be negative.")
        initial_by_product[product.product_id] = (
            initial_by_product.get(product.product_id, 0)
            + product.initial_finished_inventory
        )

    available: dict[str, list[_AvailableLot]] = {}
    sequence = 0
    for product_id, quantity in sorted(initial_by_product.items()):
        if quantity <= 0:
            continue
        sequence += 1
        available.setdefault(product_id, []).append(
            _AvailableLot(product_id, None, int(quantity), 0.0, sequence)
        )

    events = []
    total_produced_surplus = 0
    for release in releases:
        inspection = inspection_by_order.get(release.order_id)
        if (
            inspection is None
            or inspection.inspection_completion_time is None
            or inspection.inspection_completion_time > cutoff
        ):
            continue
        surplus = max(
            0,
            inspection.passed_quantity - release.net_quantity_to_produce,
        )
        if surplus <= 0:
            continue
        total_produced_surplus += surplus
        events.append(
            (
                float(inspection.inspection_completion_time),
                0,
                0,
                release.order_id,
                "surplus",
                release.product_id,
                int(surplus),
            )
        )

    for order in orders:
        if order.arrival_time > cutoff:
            continue
        events.append(
            (
                float(order.arrival_time),
                1,
                -int(order.customer_priority),
                float(order.due_time),
                order.order_id,
                "order",
                order.product_id,
                int(order.quantity),
            )
        )

    # Surplus completions precede order arrivals at an identical timestamp.
    events.sort()
    allocations = {order.order_id: 0 for order in orders}
    transactions: list[FinishedGoodsAllocation] = []

    for event in events:
        if event[4] == "surplus":
            event_time, _, _, source_order_id, _, product_id, quantity = event
            sequence += 1
            available.setdefault(product_id, []).append(
                _AvailableLot(
                    product_id,
                    source_order_id,
                    quantity,
                    float(event_time),
                    sequence,
                )
            )
            continue

        (
            event_time,
            _,
            _,
            _,
            destination_order_id,
            _,
            product_id,
            requested,
        ) = event
        remaining = requested
        lots = available.setdefault(product_id, [])
        lots.sort(key=lambda lot: (lot.entry_time, lot.sequence))
        for lot in lots:
            if remaining <= 0:
                break
            if lot.quantity <= 0:
                continue
            allocated = min(remaining, lot.quantity)
            lot.quantity -= allocated
            remaining -= allocated
            allocations[destination_order_id] += allocated
            shipment = shipment_by_order.get(destination_order_id)
            inventory_exit_time = (
                min(float(shipment.ship_time), cutoff)
                if shipment is not None and shipment.ship_time is not None
                else cutoff
            )
            if inventory_exit_time < float(event_time):
                raise ValueError(
                    "Finished goods cannot exit inventory before allocation."
                )
            transactions.append(
                FinishedGoodsAllocation(
                    product_id=product_id,
                    source_order_id=lot.source_order_id,
                    destination_order_id=destination_order_id,
                    quantity=allocated,
                    inventory_entry_time=lot.entry_time,
                    allocation_time=float(event_time),
                    inventory_exit_time=inventory_exit_time,
                    reservation_holding_time=max(
                        0.0, float(event_time) - lot.entry_time
                    ),
                    holding_time=max(0.0, inventory_exit_time - lot.entry_time),
                )
            )
        available[product_id] = [lot for lot in lots if lot.quantity > 0]

    ending_lots = tuple(
        FinishedGoodsEndingLot(
            product_id=lot.product_id,
            source_order_id=lot.source_order_id,
            quantity=lot.quantity,
            inventory_entry_time=lot.entry_time,
            age_at_cutoff=max(0.0, cutoff - lot.entry_time),
        )
        for product_lots in available.values()
        for lot in sorted(product_lots, key=lambda item: (item.entry_time, item.sequence))
        if lot.quantity > 0
    )
    transaction_reservation_inventory_time = sum(
        item.quantity * item.reservation_holding_time for item in transactions
    )
    transaction_inventory_time = sum(
        item.quantity * item.holding_time for item in transactions
    )
    ending_inventory_time = sum(
        item.quantity * item.age_at_cutoff for item in ending_lots
    )

    return FinishedGoodsInventoryResult(
        allocations=tuple(sorted(allocations.items())),
        transactions=tuple(transactions),
        ending_lots=ending_lots,
        total_initial_inventory=sum(initial_by_product.values()),
        total_produced_surplus=total_produced_surplus,
        total_allocated_quantity=sum(allocations.values()),
        total_reused_surplus_quantity=sum(
            item.quantity
            for item in transactions
            if item.source_order_id is not None
        ),
        total_ending_inventory=sum(item.quantity for item in ending_lots),
        total_reservation_inventory_time=(
            transaction_reservation_inventory_time + ending_inventory_time
        ),
        total_inventory_time=transaction_inventory_time + ending_inventory_time,
    )
