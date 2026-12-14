from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
import struct
from typing import BinaryIO

from ggufusion.gguf.quantization import ggml_type_name, logical_tensor_size


class MetadataType(IntEnum):
    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


_TYPE_NAMES = {
    MetadataType.UINT8: "UINT8",
    MetadataType.INT8: "INT8",
    MetadataType.UINT16: "UINT16",
    MetadataType.INT16: "INT16",
    MetadataType.UINT32: "UINT32",
    MetadataType.INT32: "INT32",
    MetadataType.FLOAT32: "FLOAT32",
    MetadataType.BOOL: "BOOL",
    MetadataType.STRING: "STRING",
    MetadataType.ARRAY: "ARRAY",
    MetadataType.UINT64: "UINT64",
    MetadataType.INT64: "INT64",
    MetadataType.FLOAT64: "FLOAT64",
}


@dataclass(frozen=True)
class MetadataEntry:
    key: str
    type: MetadataType
    type_name: str
    summary: str
    value: object | None = None


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dimensions: list[int]
    ggml_type: int
    type_name: str
    offset: int
    absolute_offset: int
    physical_size: int
    logical_size: int | None
    padding_size: int


@dataclass(frozen=True)
class ModelInfo:
    path: Path
    file_size: int
    version: int
    alignment: int
    tensor_data_offset: int
    metadata: list[MetadataEntry]
    tensors: list[TensorInfo]


def _read_exact(handle: BinaryIO, size: int) -> bytes:
    data = handle.read(size)
    if len(data) != size:
        raise ValueError("unexpected end of file while reading GGUF data")
    return data


def _read_struct(handle: BinaryIO, fmt: str) -> tuple[object, ...]:
    return struct.unpack(fmt, _read_exact(handle, struct.calcsize(fmt)))


def _read_u32(handle: BinaryIO) -> int:
    return int(_read_struct(handle, "<I")[0])


def _read_u64(handle: BinaryIO) -> int:
    return int(_read_struct(handle, "<Q")[0])


def _read_string(handle: BinaryIO) -> str:
    size = _read_u64(handle)
    return _read_exact(handle, size).decode("utf-8", errors="replace")


def _truncate(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[:limit] + "..."


def _read_scalar(handle: BinaryIO, metadata_type: MetadataType) -> object:
    if metadata_type == MetadataType.UINT8:
        return _read_struct(handle, "<B")[0]
    if metadata_type == MetadataType.INT8:
        return _read_struct(handle, "<b")[0]
    if metadata_type == MetadataType.UINT16:
        return _read_struct(handle, "<H")[0]
    if metadata_type == MetadataType.INT16:
        return _read_struct(handle, "<h")[0]
    if metadata_type == MetadataType.UINT32:
        return _read_struct(handle, "<I")[0]
    if metadata_type == MetadataType.INT32:
        return _read_struct(handle, "<i")[0]
    if metadata_type == MetadataType.FLOAT32:
        return _read_struct(handle, "<f")[0]
    if metadata_type == MetadataType.BOOL:
        return bool(_read_struct(handle, "<?")[0])
    if metadata_type == MetadataType.STRING:
        return _read_string(handle)
    if metadata_type == MetadataType.UINT64:
        return _read_struct(handle, "<Q")[0]
    if metadata_type == MetadataType.INT64:
        return _read_struct(handle, "<q")[0]
    if metadata_type == MetadataType.FLOAT64:
        return _read_struct(handle, "<d")[0]
    raise ValueError(f"unsupported scalar metadata type {metadata_type}")


def _summarize(value: object, string_limit: int) -> str:
    if isinstance(value, str):
        return '"' + _truncate(value, string_limit) + '"'
    if isinstance(value, list):
        return "[" + ", ".join(_summarize(item, string_limit) for item in value[:8]) + (", ..." if len(value) > 8 else "") + "]"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _align_up(value: int, alignment: int) -> int:
    if alignment <= 0:
        raise ValueError("GGUF alignment must be positive")
    remainder = value % alignment
    if remainder == 0:
        return value
    return value + alignment - remainder


class GGUFReader:
    def __init__(self, *, max_string_preview: int = 120) -> None:
        self.max_string_preview = max_string_preview

    def read(self, path: Path | str) -> ModelInfo:
        model_path = Path(path)
        file_size = model_path.stat().st_size
        with model_path.open("rb") as handle:
            if _read_exact(handle, 4) != b"GGUF":
                raise ValueError("not a GGUF file")
            version = _read_u32(handle)
            tensor_count = _read_u64(handle)
            metadata_count = _read_u64(handle)

            metadata: list[MetadataEntry] = []
            alignment = 32
            for _ in range(metadata_count):
                key = _read_string(handle)
                metadata_type = MetadataType(_read_u32(handle))
                if metadata_type == MetadataType.ARRAY:
                    element_type = MetadataType(_read_u32(handle))
                    count = _read_u64(handle)
                    value = [_read_scalar(handle, element_type) for _ in range(count)]
                    type_name = f"ARRAY<{_TYPE_NAMES[element_type]}>"
                else:
                    value = _read_scalar(handle, metadata_type)
                    type_name = _TYPE_NAMES[metadata_type]
                if key == "general.alignment" and isinstance(value, int):
                    alignment = int(value)
                metadata.append(
                    MetadataEntry(
                        key=key,
                        type=metadata_type,
                        type_name=type_name,
                        summary=_summarize(value, self.max_string_preview),
                        value=value,
                    )
                )

            raw_tensors = []
            for _ in range(tensor_count):
                name = _read_string(handle)
                dim_count = _read_u32(handle)
                dimensions = [_read_u64(handle) for _ in range(dim_count)]
                ggml_type = _read_u32(handle)
                offset = _read_u64(handle)
                raw_tensors.append((name, dimensions, ggml_type, offset))

            tensor_data_offset = _align_up(handle.tell(), alignment)
            tensors: list[TensorInfo] = []
            for index, (name, dimensions, ggml_type, offset) in enumerate(raw_tensors):
                absolute_offset = tensor_data_offset + offset
                next_offset = raw_tensors[index + 1][3] if index + 1 < len(raw_tensors) else file_size - tensor_data_offset
                physical_size = max(0, next_offset - offset)
                logical_size = logical_tensor_size(ggml_type, dimensions)
                padding_size = physical_size - logical_size if logical_size is not None and physical_size >= logical_size else 0
                tensors.append(
                    TensorInfo(
                        name=name,
                        dimensions=dimensions,
                        ggml_type=ggml_type,
                        type_name=ggml_type_name(ggml_type),
                        offset=offset,
                        absolute_offset=absolute_offset,
                        physical_size=physical_size,
                        logical_size=logical_size,
                        padding_size=padding_size,
                    )
                )

        return ModelInfo(
            path=model_path,
            file_size=file_size,
            version=version,
            alignment=alignment,
            tensor_data_offset=tensor_data_offset,
            metadata=metadata,
            tensors=tensors,
        )

