from __future__ import annotations

from dataclasses import dataclass

from ggufusion.gguf.catalog import TensorCatalog, TensorGroup
from ggufusion.topology import TopologyInfo


@dataclass(frozen=True)
class PlacementBlock:
    group_index: int | None
    tensor_count: int
    planned_bytes: int
    device: str


@dataclass(frozen=True)
class PlacementDevice:
    logical: str
    budget_bytes: int
    planned_bytes: int
    block_count: int


@dataclass(frozen=True)
class PlacementCommunicationSummary:
    planned_boundary_count: int
    planned_routes: list[str]
    unique_routes: list[str]
    route_changes: int
    bounce_count: int
    start_device: str | None
    end_device: str | None

    def to_json(self) -> dict[str, object]:
        return {
            "planned_boundary_count": self.planned_boundary_count,
            "planned_routes": self.planned_routes,
            "unique_routes": self.unique_routes,
            "route_changes": self.route_changes,
            "bounce_count": self.bounce_count,
            "start_device": self.start_device,
            "end_device": self.end_device,
        }


@dataclass(frozen=True)
class PlacementPlan:
    schema: str
    strategy: str
    feasible: bool
    reason: str
    devices: list[PlacementDevice]
    blocks: list[PlacementBlock]
    boundary_count: int
    boundary_bytes_estimate: int

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "strategy": self.strategy,
            "feasible": self.feasible,
            "reason": self.reason,
            "devices": [
                {
                    "logical": device.logical,
                    "budget_bytes": device.budget_bytes,
                    "planned_bytes": device.planned_bytes,
                    "block_count": device.block_count,
                }
                for device in self.devices
            ],
            "blocks": [
                {
                    "group_index": block.group_index,
                    "tensor_count": block.tensor_count,
                    "planned_bytes": block.planned_bytes,
                    "device": block.device,
                }
                for block in self.blocks
            ],
            "boundary_count": self.boundary_count,
            "boundary_bytes_estimate": self.boundary_bytes_estimate,
            "communication": placement_communication_summary(self).to_json(),
        }


def _boundary_routes(blocks: list[PlacementBlock]) -> list[str]:
    routes: list[str] = []
    for left, right in zip(blocks, blocks[1:]):
        if left.device != right.device:
            routes.append(f"{left.device}->{right.device}")
    return routes


def placement_communication_summary(plan: PlacementPlan) -> PlacementCommunicationSummary:
    routes = _boundary_routes(plan.blocks)
    bounce_count = 0
    for left, right in zip(routes, routes[1:]):
        left_from, left_to = left.split("->", 1)
        right_from, right_to = right.split("->", 1)
        if left_from == right_to and left_to == right_from:
            bounce_count += 1
    return PlacementCommunicationSummary(
        planned_boundary_count=len(routes),
        planned_routes=routes,
        unique_routes=sorted(set(routes)),
        route_changes=sum(1 for left, right in zip(routes, routes[1:]) if left != right),
        bounce_count=bounce_count,
        start_device=plan.blocks[0].device if plan.blocks else None,
        end_device=plan.blocks[-1].device if plan.blocks else None,
    )


def _rebuild_plan_with_blocks(
    plan: PlacementPlan,
    blocks: list[PlacementBlock],
    *,
    strategy: str | None = None,
) -> PlacementPlan:
    devices = [
        PlacementDevice(
            logical=device.logical,
            budget_bytes=device.budget_bytes,
            planned_bytes=sum(block.planned_bytes for block in blocks if block.device == device.logical),
            block_count=sum(1 for block in blocks if block.device == device.logical),
        )
        for device in plan.devices
    ]
    feasible = all(device.planned_bytes <= device.budget_bytes for device in devices)
    reason = "ok" if feasible else "planned bytes exceed at least one device budget"
    return PlacementPlan(
        schema=plan.schema,
        strategy=strategy or plan.strategy,
        feasible=feasible,
        reason=reason,
        devices=devices,
        blocks=blocks,
        boundary_count=len(_boundary_routes(blocks)),
        boundary_bytes_estimate=plan.boundary_bytes_estimate,
    )


def swap_two_device_plan(plan: PlacementPlan, *, strategy_suffix: str = "swap_two_device_v1") -> PlacementPlan:
    if len(plan.devices) < 2 or not plan.blocks:
        return plan
    first = plan.devices[0].logical
    second = plan.devices[1].logical
    mapping = {first: second, second: first}
    blocks = [
        PlacementBlock(
            group_index=block.group_index,
            tensor_count=block.tensor_count,
            planned_bytes=block.planned_bytes,
            device=mapping.get(block.device, block.device),
        )
        for block in plan.blocks
    ]
    return _rebuild_plan_with_blocks(
        plan,
        blocks,
        strategy=f"{plan.strategy}+{strategy_suffix}",
    )


def _device_budgets(topology: TopologyInfo, override: list[int] | None = None) -> list[tuple[str, int]]:
    if override:
        if len(override) > len(topology.devices):
            raise ValueError("more budgets than topology devices")
        return [(topology.devices[index].logical, budget) for index, budget in enumerate(override)]
    budgets: list[tuple[str, int]] = []
    for device in topology.devices:
        budget = device.free_memory_bytes or device.total_memory_bytes
        if budget is None:
            raise ValueError(f"device {device.logical} has no memory budget; pass --device-budget-bytes")
        budgets.append((device.logical, budget))
    return budgets


def _ordered_groups(catalog: TensorCatalog) -> list[TensorGroup]:
    grouped = [group for group in catalog.groups if group.group_index is not None]
    ungrouped = [group for group in catalog.groups if group.group_index is None]
    return grouped + ungrouped


def plan_capacity_balanced(
    catalog: TensorCatalog,
    topology: TopologyInfo,
    *,
    device_budget_bytes: list[int] | None = None,
) -> PlacementPlan:
    budgets = _device_budgets(topology, device_budget_bytes)
    if len(budgets) < 2:
        return PlacementPlan(
            schema="ggufusion.placement_plan.v1",
            strategy="capacity_balanced_v1",
            feasible=False,
            reason="at least two devices are required for block placement",
            devices=[
                PlacementDevice(logical=logical, budget_bytes=budget, planned_bytes=0, block_count=0)
                for logical, budget in budgets
            ],
            blocks=[],
            boundary_count=0,
            boundary_bytes_estimate=0,
        )

    groups = _ordered_groups(catalog)
    if not groups:
        return PlacementPlan(
            schema="ggufusion.placement_plan.v1",
            strategy="capacity_balanced_v1",
            feasible=False,
            reason="catalog has no groups to place",
            devices=[
                PlacementDevice(logical=logical, budget_bytes=budget, planned_bytes=0, block_count=0)
                for logical, budget in budgets
            ],
            blocks=[],
            boundary_count=0,
            boundary_bytes_estimate=0,
        )

    target = catalog.planned_bytes_total / min(2, len(budgets))
    first_device, first_budget = budgets[0]
    second_device, second_budget = budgets[1]
    first_total = 0
    second_total = 0
    placed: list[PlacementBlock] = []
    switched = False
    for group in groups:
        if not switched and first_total > 0 and first_total + group.planned_bytes > target:
            switched = True
        device = second_device if switched else first_device
        if switched:
            second_total += group.planned_bytes
        else:
            first_total += group.planned_bytes
        placed.append(
            PlacementBlock(
                group_index=group.group_index,
                tensor_count=len(group.tensor_indices),
                planned_bytes=group.planned_bytes,
                device=device,
            )
        )

    device_planned = {first_device: first_total, second_device: second_total}
    feasible = first_total <= first_budget and second_total <= second_budget
    reason = "ok" if feasible else "planned bytes exceed at least one device budget"
    boundary_count = 0
    for left, right in zip(placed, placed[1:]):
        if left.device != right.device:
            boundary_count += 1

    return PlacementPlan(
        schema="ggufusion.placement_plan.v1",
        strategy="capacity_balanced_v1",
        feasible=feasible,
        reason=reason,
        devices=[
            PlacementDevice(
                logical=logical,
                budget_bytes=budget,
                planned_bytes=device_planned.get(logical, 0),
                block_count=sum(1 for block in placed if block.device == logical),
            )
            for logical, budget in budgets[:2]
        ],
        blocks=placed,
        boundary_count=boundary_count,
        boundary_bytes_estimate=0,
    )
