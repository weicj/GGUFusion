from __future__ import annotations

from dataclasses import dataclass
from math import prod
import struct
from typing import Iterable


@dataclass(frozen=True)
class GGMLTypeLayout:
    ggml_type: int
    name: str
    block_size: int
    type_size: int
    quantized: bool
    dequantize_supported: bool
    quantize_supported: bool = False


_LAYOUTS: dict[int, GGMLTypeLayout] = {
    0: GGMLTypeLayout(0, "F32", 1, 4, False, True),
    1: GGMLTypeLayout(1, "F16", 1, 2, False, True),
    2: GGMLTypeLayout(2, "Q4_0", 32, 18, True, True),
    3: GGMLTypeLayout(3, "Q4_1", 32, 20, True, True),
    6: GGMLTypeLayout(6, "Q5_0", 32, 22, True, True),
    7: GGMLTypeLayout(7, "Q5_1", 32, 24, True, True),
    8: GGMLTypeLayout(8, "Q8_0", 32, 34, True, True),
    9: GGMLTypeLayout(9, "Q8_1", 32, 36, True, True),
    10: GGMLTypeLayout(10, "Q2_K", 256, 84, True, False),
    11: GGMLTypeLayout(11, "Q3_K", 256, 110, True, False),
    12: GGMLTypeLayout(12, "Q4_K", 256, 144, True, True),
    13: GGMLTypeLayout(13, "Q5_K", 256, 176, True, True),
    14: GGMLTypeLayout(14, "Q6_K", 256, 210, True, True),
    15: GGMLTypeLayout(15, "Q8_K", 256, 292, True, False),
    24: GGMLTypeLayout(24, "I8", 1, 1, False, True),
    25: GGMLTypeLayout(25, "I16", 1, 2, False, True),
    26: GGMLTypeLayout(26, "I32", 1, 4, False, True),
    27: GGMLTypeLayout(27, "I64", 1, 8, False, True),
    28: GGMLTypeLayout(28, "F64", 1, 8, False, True),
    30: GGMLTypeLayout(30, "BF16", 1, 2, False, True),
}


def ggml_type_layout(ggml_type: int) -> GGMLTypeLayout | None:
    return _LAYOUTS.get(ggml_type)


def ggml_type_name(ggml_type: int) -> str:
    layout = ggml_type_layout(ggml_type)
    return layout.name if layout else f"UNKNOWN_{ggml_type}"


def tensor_element_count(dimensions: Iterable[int]) -> int:
    dims = list(dimensions)
    if not dims:
        return 0
    if any(dim < 0 for dim in dims):
        raise ValueError("tensor dimensions cannot be negative")
    return prod(dims)


def logical_tensor_size(ggml_type: int, dimensions: Iterable[int]) -> int | None:
    layout = ggml_type_layout(ggml_type)
    if layout is None:
        return None
    elements = tensor_element_count(dimensions)
    blocks = (elements + layout.block_size - 1) // layout.block_size
    return blocks * layout.type_size


def _fp16(value: int) -> float:
    return struct.unpack("<e", struct.pack("<H", value))[0]


def _bf16(value: int) -> float:
    raw = value << 16
    return struct.unpack("<f", struct.pack("<I", raw))[0]


def _dequant_scalar(ggml_type: int, encoded: bytes, element_count: int, output_limit: int) -> list[float]:
    count = min(element_count, output_limit)
    out: list[float] = []
    if ggml_type == 0:
        for offset in range(count):
            out.append(struct.unpack_from("<f", encoded, offset * 4)[0])
    elif ggml_type == 1:
        for offset in range(count):
            out.append(struct.unpack_from("<e", encoded, offset * 2)[0])
    elif ggml_type == 24:
        for offset in range(count):
            out.append(float(struct.unpack_from("<b", encoded, offset)[0]))
    elif ggml_type == 25:
        for offset in range(count):
            out.append(float(struct.unpack_from("<h", encoded, offset * 2)[0]))
    elif ggml_type == 26:
        for offset in range(count):
            out.append(float(struct.unpack_from("<i", encoded, offset * 4)[0]))
    elif ggml_type == 27:
        for offset in range(count):
            out.append(float(struct.unpack_from("<q", encoded, offset * 8)[0]))
    elif ggml_type == 28:
        for offset in range(count):
            out.append(float(struct.unpack_from("<d", encoded, offset * 8)[0]))
    elif ggml_type == 30:
        for offset in range(count):
            out.append(_bf16(struct.unpack_from("<H", encoded, offset * 2)[0]))
    else:
        raise ValueError(f"scalar dequant unsupported for GGML type {ggml_type}")
    return out


def _dequant_q4_0(encoded: bytes, element_count: int, output_limit: int) -> list[float]:
    out: list[float] = []
    for block_offset in range(0, len(encoded), 18):
        if len(out) >= min(element_count, output_limit):
            break
        d = _fp16(struct.unpack_from("<H", encoded, block_offset)[0])
        qs = encoded[block_offset + 2 : block_offset + 18]
        values = [0.0] * 32
        for index, byte in enumerate(qs):
            values[index] = float((byte & 0x0F) - 8) * d
            values[index + 16] = float((byte >> 4) - 8) * d
        for value in values:
            if len(out) >= element_count or len(out) >= output_limit:
                break
            out.append(value)
    return out


def _dequant_q4_k(encoded: bytes, element_count: int, output_limit: int) -> list[float]:
    out: list[float] = []
    for block_offset in range(0, len(encoded), 144):
        if len(out) >= min(element_count, output_limit):
            break
        d = _fp16(struct.unpack_from("<H", encoded, block_offset)[0])
        dmin = _fp16(struct.unpack_from("<H", encoded, block_offset + 2)[0])
        scales = encoded[block_offset + 4 : block_offset + 16]
        qs = encoded[block_offset + 16 : block_offset + 144]
        scale_index = 0
        q_offset = 0
        for j in range(0, 256, 64):
            pairs = []
            for local in (0, 1):
                idx = scale_index + local
                if idx < 4:
                    scale = scales[idx] & 63
                    min_value = scales[idx + 4] & 63
                else:
                    scale = (scales[idx + 4] & 0x0F) | ((scales[idx - 4] >> 6) << 4)
                    min_value = (scales[idx + 4] >> 4) | ((scales[idx] >> 6) << 4)
                pairs.append((d * float(scale), dmin * float(min_value)))
            for lane in range(32):
                if len(out) >= element_count or len(out) >= output_limit:
                    break
                out.append(pairs[0][0] * float(qs[q_offset + lane] & 0x0F) - pairs[0][1])
            for lane in range(32):
                if len(out) >= element_count or len(out) >= output_limit:
                    break
                out.append(pairs[1][0] * float(qs[q_offset + lane] >> 4) - pairs[1][1])
            q_offset += 32
            scale_index += 2
    return out


def dequantize_to_f32(ggml_type: int, encoded: bytes, element_count: int, output_limit: int) -> list[float]:
    if output_limit <= 0:
        return []
    if ggml_type in {0, 1, 24, 25, 26, 27, 28, 30}:
        return _dequant_scalar(ggml_type, encoded, element_count, output_limit)
    if ggml_type == 2:
        return _dequant_q4_0(encoded, element_count, output_limit)
    if ggml_type == 12:
        return _dequant_q4_k(encoded, element_count, output_limit)
    raise ValueError(f"sample dequant unsupported for GGML type {ggml_type}")


def validate_quant_contract(name: str, ggml_type: int, dimensions: Iterable[int], encoded_span_bytes: int) -> dict[str, object]:
    layout = ggml_type_layout(ggml_type)
    element_count = tensor_element_count(dimensions)
    if layout is None:
        return {
            "name": name,
            "type": ggml_type_name(ggml_type),
            "contract_ok": False,
            "supported_type": False,
            "supported_operation": False,
            "element_count": element_count,
            "required_encoded_bytes": None,
            "error": f"unknown GGML type {ggml_type}",
        }
    blocks = (element_count + layout.block_size - 1) // layout.block_size
    required = blocks * layout.type_size
    return {
        "name": name,
        "type": layout.name,
        "contract_ok": required <= encoded_span_bytes,
        "supported_type": True,
        "supported_operation": layout.dequantize_supported,
        "element_count": element_count,
        "block_size": layout.block_size,
        "type_size": layout.type_size,
        "block_count": blocks,
        "required_encoded_bytes": required,
        "encoded_span_bytes": encoded_span_bytes,
        "quantized": layout.quantized,
        "dequantize_supported": layout.dequantize_supported,
    }


def build_quant_contract(info: object, tensor_name: str | None = None, sample_limit: int = 8) -> dict[str, object]:
    selected = []
    for tensor in getattr(info, "tensors"):
        if tensor_name is None or tensor.name == tensor_name:
            selected.append(tensor)
    if tensor_name is not None and not selected:
        return {
            "quant_contract_ready": False,
            "tensor_name_found": False,
            "tensor_count": len(getattr(info, "tensors")),
            "selected_tensor_count": 0,
            "tensors": [],
        }

    tensors = []
    known_type_count = 0
    contract_ok_count = 0
    dequant_supported_count = 0
    quantized_count = 0
    required_total = 0
    for tensor in selected:
        contract = validate_quant_contract(
            tensor.name,
            tensor.ggml_type,
            tensor.dimensions,
            tensor.physical_size,
        )
        if contract["supported_type"]:
            known_type_count += 1
        if contract["contract_ok"]:
            contract_ok_count += 1
        if contract["dequantize_supported"]:
            dequant_supported_count += 1
        if contract["quantized"]:
            quantized_count += 1
        if isinstance(contract["required_encoded_bytes"], int):
            required_total += contract["required_encoded_bytes"]
        tensors.append(contract)

    return {
        "quant_contract_ready": bool(selected) and contract_ok_count == len(selected),
        "tensor_name_found": tensor_name is None or bool(selected),
        "tensor_count": len(getattr(info, "tensors")),
        "selected_tensor_count": len(selected),
        "known_type_count": known_type_count,
        "contract_ok_count": contract_ok_count,
        "dequant_supported_count": dequant_supported_count,
        "quantized_count": quantized_count,
        "required_encoded_bytes_total": required_total,
        "tensors": tensors,
        "sample_limit": sample_limit,
    }

