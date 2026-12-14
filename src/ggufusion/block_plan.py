from __future__ import annotations

from dataclasses import dataclass

from ggufusion.activation_trace import ActivationTrace
from ggufusion.introspect import ModuleScan
from ggufusion.planner import PlacementBlock, PlacementDevice, PlacementPlan
from ggufusion.topology import TopologyInfo


@dataclass(frozen=True)
class RuntimeBlockInput:
    index: int
    name: str
    parameter_bytes: int


def blocks_from_module_scan(scan: ModuleScan) -> list[RuntimeBlockInput]:
    return [
        RuntimeBlockInput(
            index=block.index,
            name=block.name,
            parameter_bytes=block.parameter_bytes,
        )
        for block in scan.blocks
    ]


def plan_blocks_capacity_balanced(
    blocks: list[RuntimeBlockInput],
    topology: TopologyInfo,
    *,
    device_budget_bytes: list[int] | None = None,
) -> PlacementPlan:
    if device_budget_bytes is not None:
        budgets = [
            (topology.devices[index].logical, budget)
            for index, budget in enumerate(device_budget_bytes)
        ]
    else:
        budgets = [
            (
                device.logical,
                device.free_memory_bytes or device.total_memory_bytes or 0,
            )
            for device in topology.devices
        ]
    if len(budgets) < 2:
        return PlacementPlan(
            schema="ggufusion.placement_plan.v1",
            strategy="runtime_block_capacity_balanced_v1",
            feasible=False,
            reason="at least two devices are required for runtime block placement",
            devices=[
                PlacementDevice(logical=logical, budget_bytes=budget, planned_bytes=0, block_count=0)
                for logical, budget in budgets
            ],
            blocks=[],
            boundary_count=0,
            boundary_bytes_estimate=0,
        )
    if not blocks:
        return PlacementPlan(
            schema="ggufusion.placement_plan.v1",
            strategy="runtime_block_capacity_balanced_v1",
            feasible=False,
            reason="module scan has no runtime blocks",
            devices=[
                PlacementDevice(logical=logical, budget_bytes=budget, planned_bytes=0, block_count=0)
                for logical, budget in budgets[:2]
            ],
            blocks=[],
            boundary_count=0,
            boundary_bytes_estimate=0,
        )

    total_bytes = sum(block.parameter_bytes for block in blocks)
    target = total_bytes / 2.0
    first_device, first_budget = budgets[0]
    second_device, second_budget = budgets[1]
    first_total = 0
    second_total = 0
    switched = False
    placed: list[PlacementBlock] = []
    for block in sorted(blocks, key=lambda item: item.index):
        if not switched and first_total > 0 and first_total + block.parameter_bytes > target:
            switched = True
        device = second_device if switched else first_device
        if switched:
            second_total += block.parameter_bytes
        else:
            first_total += block.parameter_bytes
        placed.append(
            PlacementBlock(
                group_index=block.index,
                tensor_count=1,
                planned_bytes=block.parameter_bytes,
                device=device,
            )
        )

    feasible = first_total <= first_budget and second_total <= second_budget
    boundary_count = sum(1 for left, right in zip(placed, placed[1:]) if left.device != right.device)
    return PlacementPlan(
        schema="ggufusion.placement_plan.v1",
        strategy="runtime_block_capacity_balanced_v1",
        feasible=feasible,
        reason="ok" if feasible else "planned bytes exceed at least one device budget",
        devices=[
            PlacementDevice(
                logical=first_device,
                budget_bytes=first_budget,
                planned_bytes=first_total,
                block_count=sum(1 for block in placed if block.device == first_device),
            ),
            PlacementDevice(
                logical=second_device,
                budget_bytes=second_budget,
                planned_bytes=second_total,
                block_count=sum(1 for block in placed if block.device == second_device),
            ),
        ],
        blocks=placed,
        boundary_count=boundary_count,
        boundary_bytes_estimate=0,
    )


def _runtime_device_budgets(
    topology: TopologyInfo,
    device_budget_bytes: list[int] | None = None,
) -> list[tuple[str, int]]:
    if device_budget_bytes is not None:
        return [
            (topology.devices[index].logical, budget)
            for index, budget in enumerate(device_budget_bytes)
        ]
    return [
        (
            device.logical,
            device.free_memory_bytes or device.total_memory_bytes or 0,
        )
        for device in topology.devices
    ]


def _empty_runtime_plan(
    *,
    strategy: str,
    reason: str,
    budgets: list[tuple[str, int]],
) -> PlacementPlan:
    return PlacementPlan(
        schema="ggufusion.placement_plan.v1",
        strategy=strategy,
        feasible=False,
        reason=reason,
        devices=[
            PlacementDevice(logical=logical, budget_bytes=budget, planned_bytes=0, block_count=0)
            for logical, budget in budgets[:2]
        ],
        blocks=[],
        boundary_count=0,
        boundary_bytes_estimate=0,
    )


def plan_blocks_trace_balanced(
    blocks: list[RuntimeBlockInput],
    topology: TopologyInfo,
    trace: ActivationTrace,
    *,
    device_budget_bytes: list[int] | None = None,
) -> PlacementPlan:
    budgets = _runtime_device_budgets(topology, device_budget_bytes)
    strategy = "runtime_block_trace_balanced_v1"
    if len(budgets) < 2:
        return _empty_runtime_plan(
            strategy=strategy,
            reason="at least two devices are required for trace-balanced block placement",
            budgets=budgets,
        )
    ordered = sorted(blocks, key=lambda item: item.index)
    if len(ordered) < 2:
        return _empty_runtime_plan(
            strategy=strategy,
            reason="trace-balanced placement requires at least two runtime blocks",
            budgets=budgets,
        )

    elapsed_by_index = {event.block_index: event.elapsed_ms for event in trace.events}
    missing_elapsed = [block.index for block in ordered if block.index not in elapsed_by_index]
    if missing_elapsed:
        return _empty_runtime_plan(
            strategy=strategy,
            reason=f"activation trace is missing runtime blocks: {missing_elapsed}",
            budgets=budgets,
        )

    stage_count = min(len(budgets), len(ordered))
    prefix_ms = [0.0]
    prefix_bytes = [0]
    for block in ordered:
        prefix_ms.append(prefix_ms[-1] + float(elapsed_by_index[block.index]))
        prefix_bytes.append(prefix_bytes[-1] + block.parameter_bytes)

    def stage_ms(start: int, end: int) -> float:
        return prefix_ms[end] - prefix_ms[start]

    def stage_bytes(start: int, end: int) -> int:
        return prefix_bytes[end] - prefix_bytes[start]

    dp: dict[tuple[int, int], tuple[tuple[float, ...], list[int]]] = {(0, 0): ((0.0, 0.0, 0.0, 0.0), [])}
    for stage_index in range(stage_count):
        next_dp: dict[tuple[int, int], tuple[tuple[float, ...], list[int]]] = {}
        remaining_stages = stage_count - stage_index - 1
        for (used_stages, start), (score, cuts) in dp.items():
            if used_stages != stage_index:
                continue
            min_end = start + 1
            max_end = len(ordered) - remaining_stages
            for end in range(min_end, max_end + 1):
                current_ms = stage_ms(start, end)
                current_bytes = stage_bytes(start, end)
                budget = budgets[stage_index][1]
                overflow = max(0, current_bytes - budget)
                boundary_bytes = 0 if end >= len(ordered) else _trace_output_bytes(trace, ordered[end - 1].index)
                new_score = (
                    score[0] + float(overflow),
                    max(score[1], current_ms),
                    score[2] + float(boundary_bytes),
                    score[3] + current_ms * current_ms,
                )
                key = (stage_index + 1, end)
                previous = next_dp.get(key)
                new_cuts = [*cuts, end]
                if previous is None or new_score < previous[0]:
                    next_dp[key] = (new_score, new_cuts)
        dp = next_dp

    best = dp.get((stage_count, len(ordered)))
    if best is None:
        return _empty_runtime_plan(
            strategy=strategy,
            reason="trace-balanced placement could not build a contiguous stage plan",
            budgets=budgets,
        )
    cuts = best[1]

    placed: list[PlacementBlock] = []
    start = 0
    for stage_index, end in enumerate(cuts):
        device = budgets[stage_index][0]
        for block in ordered[start:end]:
            placed.append(
                PlacementBlock(
                    group_index=block.index,
                    tensor_count=1,
                    planned_bytes=block.parameter_bytes,
                    device=device,
                )
            )
        start = end

    feasible = True
    for device, budget in budgets[:stage_count]:
        planned_bytes = sum(block.planned_bytes for block in placed if block.device == device)
        if planned_bytes > budget:
            feasible = False
            break
    return PlacementPlan(
        schema="ggufusion.placement_plan.v1",
        strategy=strategy,
        feasible=feasible,
        reason="ok" if feasible else "planned bytes exceed at least one device budget",
        devices=[
            PlacementDevice(
                logical=device,
                budget_bytes=budget,
                planned_bytes=sum(block.planned_bytes for block in placed if block.device == device),
                block_count=sum(1 for block in placed if block.device == device),
            )
            for device, budget in budgets[:stage_count]
        ],
        blocks=placed,
        boundary_count=sum(1 for left, right in zip(placed, placed[1:]) if left.device != right.device),
        boundary_bytes_estimate=estimate_boundary_activation_bytes(
            PlacementPlan(
                schema="ggufusion.placement_plan.v1",
                strategy=strategy,
                feasible=feasible,
                reason="ok" if feasible else "planned bytes exceed at least one device budget",
                devices=[],
                blocks=placed,
                boundary_count=0,
                boundary_bytes_estimate=0,
            ),
            trace,
        ),
    )


def _trace_output_bytes(trace: ActivationTrace, block_index: int) -> int:
    for event in trace.events:
        if event.block_index == block_index:
            return sum(item.bytes or 0 for item in event.outputs)
    return 0


def estimate_boundary_activation_bytes(plan: PlacementPlan, trace: ActivationTrace) -> int:
    if not plan.blocks or not trace.events:
        return 0
    event_by_index = {event.block_index: event for event in trace.events}
    total = 0
    for left, right in zip(plan.blocks, plan.blocks[1:]):
        if left.device == right.device:
            continue
        if left.group_index is None:
            continue
        event = event_by_index.get(left.group_index)
        if event is None:
            continue
        total += sum(item.bytes or 0 for item in event.outputs)
    return total


def enrich_plan_with_activation_trace(plan: PlacementPlan, trace: ActivationTrace) -> PlacementPlan:
    return PlacementPlan(
        schema=plan.schema,
        strategy=plan.strategy,
        feasible=plan.feasible,
        reason=plan.reason,
        devices=plan.devices,
        blocks=plan.blocks,
        boundary_count=plan.boundary_count,
        boundary_bytes_estimate=estimate_boundary_activation_bytes(plan, trace),
    )
