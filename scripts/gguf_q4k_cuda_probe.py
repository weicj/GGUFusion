#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import torch
from torch.utils.cpp_extension import load


CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void q4k_dequant_kernel(
    const unsigned char* __restrict__ blocks,
    half* __restrict__ out,
    int n_blocks
) {
    int block_id = blockIdx.x;
    int thread_id = threadIdx.x;
    if (block_id >= n_blocks || thread_id >= 256) {
        return;
    }

    const unsigned char* block = blocks + block_id * 144;
    const half* d_ptr = reinterpret_cast<const half*>(block);
    const half* dmin_ptr = reinterpret_cast<const half*>(block + 2);
    const unsigned char* scales = block + 4;
    const unsigned char* qs = block + 16;

    int group = thread_id >> 5;
    int offset = thread_id & 31;
    unsigned char packed = qs[(group >> 1) * 32 + offset];
    unsigned char q = ((group & 1) == 0) ? (packed & 0x0f) : (packed >> 4);

    unsigned char d = scales[group & 3];
    unsigned char m = scales[4 + (group & 3)];
    unsigned char md = scales[8 + (group & 3)];
    unsigned char sc;
    unsigned char mn;
    if (group < 4) {
        sc = d & 0x3f;
        mn = m & 0x3f;
    } else {
        sc = (md & 0x0f) | ((d >> 2) & 0x30);
        mn = (md >> 4) | ((m >> 2) & 0x30);
    }

    half sc_h = __float2half(static_cast<float>(sc));
    half mn_h = __float2half(static_cast<float>(mn));
    half q_h = __float2half(static_cast<float>(q));
    half d_scale = __hmul(*d_ptr, sc_h);
    half d_min = __hmul(*dmin_ptr, mn_h);
    out[block_id * 256 + thread_id] = __hsub(__hmul(d_scale, q_h), d_min);
}

torch::Tensor q4k_dequant(torch::Tensor blocks) {
    TORCH_CHECK(blocks.is_cuda(), "blocks must be CUDA");
    TORCH_CHECK(blocks.scalar_type() == torch::kUInt8, "blocks must be uint8");
    TORCH_CHECK(blocks.dim() == 2 && blocks.size(1) == 144, "blocks must have shape [N, 144]");
    auto contiguous = blocks.contiguous();
    auto out = torch::empty({contiguous.size(0), 256}, contiguous.options().dtype(torch::kFloat16));
    int n_blocks = static_cast<int>(contiguous.size(0));
    q4k_dequant_kernel<<<n_blocks, 256>>>(
        contiguous.data_ptr<unsigned char>(),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        n_blocks
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q4k_dequant", &q4k_dequant, "Q4_K dequantize to fp16");
}
"""


CUDA_VARIANT_SRC = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

template<int MODE>
__global__ void q4k_dequant_variant_kernel(
    const unsigned char* __restrict__ blocks,
    half* __restrict__ out,
    int n_blocks
) {
    int block_id = blockIdx.x;
    int thread_id = threadIdx.x;
    if (block_id >= n_blocks || thread_id >= 256) {
        return;
    }
    const unsigned char* block = blocks + block_id * 144;
    const half* d_ptr = reinterpret_cast<const half*>(block);
    const half* dmin_ptr = reinterpret_cast<const half*>(block + 2);
    const unsigned char* scales = block + 4;
    const unsigned char* qs = block + 16;
    int group = thread_id >> 5;
    int offset = thread_id & 31;
    unsigned char packed = qs[(group >> 1) * 32 + offset];
    unsigned char q = ((group & 1) == 0) ? (packed & 0x0f) : (packed >> 4);
    unsigned char d = scales[group & 3];
    unsigned char m = scales[4 + (group & 3)];
    unsigned char md = scales[8 + (group & 3)];
    unsigned char sc;
    unsigned char mn;
    if (group < 4) {
        sc = d & 0x3f;
        mn = m & 0x3f;
    } else {
        sc = (md & 0x0f) | ((d >> 2) & 0x30);
        mn = (md >> 4) | ((m >> 2) & 0x30);
    }

    half sc_h = __float2half(static_cast<float>(sc));
    half mn_h = __float2half(static_cast<float>(mn));
    half q_h = __float2half(static_cast<float>(q));
    half value;
    if constexpr (MODE == 0) {
        half d_scale = __hmul(*d_ptr, sc_h);
        half d_min = __hmul(*dmin_ptr, mn_h);
        value = __hsub(__hmul(d_scale, q_h), d_min);
    } else if constexpr (MODE == 1) {
        float d_scale = __half2float(*d_ptr) * static_cast<float>(sc);
        float d_min = __half2float(*dmin_ptr) * static_cast<float>(mn);
        value = __float2half(d_scale * static_cast<float>(q) - d_min);
    } else if constexpr (MODE == 2) {
        half d_scale = __hmul(*d_ptr, sc_h);
        half d_min = __hmul(*dmin_ptr, mn_h);
        value = __hfma(d_scale, q_h, __hneg(d_min));
    } else if constexpr (MODE == 3) {
        half d_q = __hmul(*d_ptr, q_h);
        half d_min = __hmul(*dmin_ptr, mn_h);
        value = __hsub(__hmul(d_q, sc_h), d_min);
    } else {
        float d_q = __half2float(*d_ptr) * static_cast<float>(q);
        float d_min = __half2float(*dmin_ptr) * static_cast<float>(mn);
        value = __float2half(d_q * static_cast<float>(sc) - d_min);
    }
    out[block_id * 256 + thread_id] = value;
}

torch::Tensor q4k_dequant_variant(torch::Tensor blocks, int mode) {
    TORCH_CHECK(blocks.is_cuda(), "blocks must be CUDA");
    TORCH_CHECK(blocks.scalar_type() == torch::kUInt8, "blocks must be uint8");
    TORCH_CHECK(blocks.dim() == 2 && blocks.size(1) == 144, "blocks must have shape [N, 144]");
    auto contiguous = blocks.contiguous();
    auto out = torch::empty({contiguous.size(0), 256}, contiguous.options().dtype(torch::kFloat16));
    int n_blocks = static_cast<int>(contiguous.size(0));
    if (mode == 0) {
        q4k_dequant_variant_kernel<0><<<n_blocks, 256>>>(contiguous.data_ptr<unsigned char>(), reinterpret_cast<half*>(out.data_ptr<at::Half>()), n_blocks);
    } else if (mode == 1) {
        q4k_dequant_variant_kernel<1><<<n_blocks, 256>>>(contiguous.data_ptr<unsigned char>(), reinterpret_cast<half*>(out.data_ptr<at::Half>()), n_blocks);
    } else if (mode == 2) {
        q4k_dequant_variant_kernel<2><<<n_blocks, 256>>>(contiguous.data_ptr<unsigned char>(), reinterpret_cast<half*>(out.data_ptr<at::Half>()), n_blocks);
    } else if (mode == 3) {
        q4k_dequant_variant_kernel<3><<<n_blocks, 256>>>(contiguous.data_ptr<unsigned char>(), reinterpret_cast<half*>(out.data_ptr<at::Half>()), n_blocks);
    } else if (mode == 4) {
        q4k_dequant_variant_kernel<4><<<n_blocks, 256>>>(contiguous.data_ptr<unsigned char>(), reinterpret_cast<half*>(out.data_ptr<at::Half>()), n_blocks);
    } else {
        TORCH_CHECK(false, "unsupported variant mode");
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q4k_dequant_variant", &q4k_dequant_variant, "Q4_K dequantize fp16 arithmetic variants");
}
"""


def _load_comfy_dequant(comfy_root: Path) -> Any:
    dequant_path = comfy_root / "custom_nodes" / "ComfyUI-GGUF" / "dequant.py"
    spec = importlib.util.spec_from_file_location("ggufusion_probe_comfy_gguf_dequant", dequant_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load {dequant_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _build_extension(build_root: Path):
    source_path = build_root / "q4k_dequant_ext.cu"
    source_path.write_text(CUDA_SRC)
    return load(
        name="ggufusion_q4k_dequant_ext",
        sources=[str(source_path)],
        extra_cuda_cflags=["-O3"],
        verbose=False,
        build_directory=str(build_root),
    )


def _build_variant_extension(build_root: Path):
    source_path = build_root / "q4k_dequant_variant_ext.cu"
    source_path.write_text(CUDA_VARIANT_SRC)
    return load(
        name="ggufusion_q4k_dequant_variant_ext",
        sources=[str(source_path)],
        extra_cuda_cflags=["-O3"],
        verbose=False,
        build_directory=str(build_root),
    )


def _measure(fn, repeat: int) -> float:
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeat):
        result = fn()
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    del result
    return elapsed_ms / max(repeat, 1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--comfy-root", type=Path, default=Path(os.environ.get("LTX_SULPHUR_COMFY_ROOT", "ComfyUI")))
    parser.add_argument("--n-blocks", type=int, default=65536)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--diagnose-variants", action="store_true")
    args = parser.parse_args()

    if args.n_blocks <= 0:
        raise SystemExit("--n-blocks must be > 0")
    if args.repeat <= 0:
        raise SystemExit("--repeat must be > 0")
    if args.warmup < 0:
        raise SystemExit("--warmup must be >= 0")

    dequant = _load_comfy_dequant(args.comfy_root)
    build_root = Path(tempfile.mkdtemp(prefix="ggufusion-q4k-build-"))
    extension = _build_variant_extension(build_root) if args.diagnose_variants else _build_extension(build_root)

    torch.manual_seed(20260526)
    blocks = torch.randint(0, 256, (args.n_blocks, 144), device="cuda", dtype=torch.uint8)
    # Keep fp16 scale fields finite and away from NaN/Inf. The rest of the block remains random bytes.
    scale_words = torch.randint(1, 128, (args.n_blocks, 2), device="cuda", dtype=torch.int16)
    blocks[:, :4] = scale_words.view(torch.uint8).reshape(args.n_blocks, 4)

    reference = dequant.dequantize_blocks_Q4_K(blocks, 256, 144, torch.float16)
    candidate = extension.q4k_dequant_variant(blocks, 0) if args.diagnose_variants else extension.q4k_dequant(blocks)
    torch.cuda.synchronize()
    diff = (reference - candidate).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.float().mean().item())

    for _ in range(args.warmup):
        dequant.dequantize_blocks_Q4_K(blocks, 256, 144, torch.float16)
        if args.diagnose_variants:
            extension.q4k_dequant_variant(blocks, 0)
        else:
            extension.q4k_dequant(blocks)
    reference_ms = _measure(lambda: dequant.dequantize_blocks_Q4_K(blocks, 256, 144, torch.float16), args.repeat)
    candidate_ms = _measure(
        lambda: extension.q4k_dequant_variant(blocks, 0) if args.diagnose_variants else extension.q4k_dequant(blocks),
        args.repeat,
    )

    variants = []
    if args.diagnose_variants:
        reference_bits = reference.view(torch.uint16)
        for mode in range(5):
            variant = extension.q4k_dequant_variant(blocks, mode)
            torch.cuda.synchronize()
            variant_diff = (reference - variant).abs()
            variants.append(
                {
                    "mode": mode,
                    "max_abs": float(variant_diff.max().item()),
                    "mean_abs": float(variant_diff.float().mean().item()),
                    "bitwise_mismatch_count": int((reference_bits != variant.view(torch.uint16)).sum().item()),
                    "element_count": int(reference.numel()),
                }
            )

    payload = {
        "schema": "ggufusion.q4k_cuda_probe.v1",
        "n_blocks": args.n_blocks,
        "input_bytes": args.n_blocks * 144,
        "output_bytes": args.n_blocks * 256 * 2,
        "repeat": args.repeat,
        "reference_ms": reference_ms,
        "candidate_ms": candidate_ms,
        "speedup": None if candidate_ms <= 0 else reference_ms / candidate_ms,
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "diagnose_variants": args.diagnose_variants,
        "variants": variants,
        "build_root": str(build_root),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    if args.output:
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
