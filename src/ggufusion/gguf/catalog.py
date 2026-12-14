from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class TensorCatalogEntry:
    index: int
    name: str
    type_name: str
    dimensions: list[int]
    physical_size: int
    logical_size: int | None
    planned_size: int
    group_index: int | None
    role: str


@dataclass(frozen=True)
class TensorGroup:
    group_index: int | None
    tensor_indices: list[int]
    physical_bytes: int
    logical_bytes: int
    planned_bytes: int


@dataclass(frozen=True)
class TensorCatalog:
    grouping: str
    tensor_count: int
    named_tensor_count: int
    duplicate_name_count: int
    group_count: int
    ungrouped_tensor_count: int
    physical_bytes_total: int
    logical_bytes_total: int
    planned_bytes_total: int
    tensors: list[TensorCatalogEntry]
    groups: list[TensorGroup]


_BLK_PATTERN = re.compile(r"^blk\.(\d+)\.(.+)$")


def _parse_group(name: str, grouping: str) -> tuple[int | None, str]:
    if grouping == "none":
        first = name.split(".", 1)[0]
        return None, first
    match = _BLK_PATTERN.match(name)
    if match:
        return int(match.group(1)), match.group(2)
    first = name.split(".", 1)[0]
    return None, first


def build_tensor_catalog(info: object, *, grouping: str = "auto") -> TensorCatalog:
    if grouping == "auto":
        grouping = "blk" if any(str(tensor.name).startswith("blk.") for tensor in getattr(info, "tensors")) else "none"
    entries: list[TensorCatalogEntry] = []
    seen: set[str] = set()
    duplicate_name_count = 0
    named_tensor_count = 0
    physical_total = 0
    logical_total = 0
    planned_total = 0
    groups: dict[int | None, list[int]] = {}

    for index, tensor in enumerate(getattr(info, "tensors")):
        group_index, role = _parse_group(tensor.name, grouping)
        planned = tensor.logical_size if tensor.logical_size is not None else tensor.physical_size
        entries.append(
            TensorCatalogEntry(
                index=index,
                name=tensor.name,
                type_name=tensor.type_name,
                dimensions=tensor.dimensions,
                physical_size=tensor.physical_size,
                logical_size=tensor.logical_size,
                planned_size=planned,
                group_index=group_index,
                role=role,
            )
        )
        if tensor.name:
            named_tensor_count += 1
            if tensor.name in seen:
                duplicate_name_count += 1
            seen.add(tensor.name)
        physical_total += tensor.physical_size
        if tensor.logical_size is not None:
            logical_total += tensor.logical_size
        planned_total += planned
        groups.setdefault(group_index, []).append(index)

    group_views: list[TensorGroup] = []
    for group_index, indices in groups.items():
        physical = sum(entries[index].physical_size for index in indices)
        logical = sum(entries[index].logical_size or 0 for index in indices)
        planned = sum(entries[index].planned_size for index in indices)
        group_views.append(
            TensorGroup(
                group_index=group_index,
                tensor_indices=indices,
                physical_bytes=physical,
                logical_bytes=logical,
                planned_bytes=planned,
            )
        )
    group_views.sort(key=lambda item: (item.group_index is None, -1 if item.group_index is None else item.group_index))

    return TensorCatalog(
        grouping=grouping,
        tensor_count=len(entries),
        named_tensor_count=named_tensor_count,
        duplicate_name_count=duplicate_name_count,
        group_count=sum(1 for group in group_views if group.group_index is not None),
        ungrouped_tensor_count=len(groups.get(None, [])),
        physical_bytes_total=physical_total,
        logical_bytes_total=logical_total,
        planned_bytes_total=planned_total,
        tensors=entries,
        groups=group_views,
    )

