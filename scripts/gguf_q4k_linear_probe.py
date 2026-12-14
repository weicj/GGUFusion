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

__device__ __forceinline__ float q4k_value_float(
    const unsigned char* __restrict__ block,
    int element
) {
    const half* d_ptr = reinterpret_cast<const half*>(block);
    const half* dmin_ptr = reinterpret_cast<const half*>(block + 2);
    const unsigned char* scales = block + 4;
    const unsigned char* qs = block + 16;
    int group = element >> 5;
    int offset = element & 31;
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
    return (__half2float(*d_ptr) * static_cast<float>(sc) * static_cast<float>(q))
        - (__half2float(*dmin_ptr) * static_cast<float>(mn));
}

__global__ void q4k_linear_kernel(
    const half* __restrict__ input,
    const unsigned char* __restrict__ blocks,
    half* __restrict__ out,
    int n_rows,
    int out_features,
    int blocks_per_row
) {
    int row = blockIdx.x;
    int out_col = blockIdx.y;
    int tid = threadIdx.x;
    if (row >= n_rows || out_col >= out_features || tid >= 256) {
        return;
    }
    float acc = 0.0f;
    const half* input_row = input + row * blocks_per_row * 256;
    const unsigned char* weight_row = blocks + out_col * blocks_per_row * 144;
    for (int block_id = 0; block_id < blocks_per_row; ++block_id) {
        const unsigned char* block = weight_row + block_id * 144;
        float w = q4k_value_float(block, tid);
        float x = __half2float(input_row[block_id * 256 + tid]);
        acc += x * w;
    }
    __shared__ float partial[256];
    partial[tid] = acc;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[row * out_features + out_col] = __float2half(partial[0]);
    }
}

__global__ void q4k_linear_tiled_rows_kernel(
    const half* __restrict__ input,
    const unsigned char* __restrict__ blocks,
    half* __restrict__ out,
    int n_rows,
    int out_features,
    int blocks_per_row,
    int rows_per_block
) {
    constexpr int MAX_ROWS_PER_BLOCK = 16;
    int row_base = blockIdx.x * rows_per_block;
    int out_col = blockIdx.y;
    int tid = threadIdx.x;
    if (out_col >= out_features || tid >= 256) {
        return;
    }
    rows_per_block = min(rows_per_block, MAX_ROWS_PER_BLOCK);
    float acc[MAX_ROWS_PER_BLOCK];
    #pragma unroll
    for (int row_offset = 0; row_offset < MAX_ROWS_PER_BLOCK; ++row_offset) {
        acc[row_offset] = 0.0f;
    }
    const unsigned char* weight_row = blocks + out_col * blocks_per_row * 144;
    for (int block_id = 0; block_id < blocks_per_row; ++block_id) {
        const unsigned char* block = weight_row + block_id * 144;
        float w = q4k_value_float(block, tid);
        int input_col = block_id * 256 + tid;
        #pragma unroll
        for (int row_offset = 0; row_offset < MAX_ROWS_PER_BLOCK; ++row_offset) {
            if (row_offset < rows_per_block && row_base + row_offset < n_rows) {
                acc[row_offset] += __half2float(input[(row_base + row_offset) * blocks_per_row * 256 + input_col]) * w;
            }
        }
    }
    __shared__ float partial[MAX_ROWS_PER_BLOCK][256];
    #pragma unroll
    for (int row_offset = 0; row_offset < MAX_ROWS_PER_BLOCK; ++row_offset) {
        partial[row_offset][tid] = acc[row_offset];
    }
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            #pragma unroll
            for (int row_offset = 0; row_offset < MAX_ROWS_PER_BLOCK; ++row_offset) {
                partial[row_offset][tid] += partial[row_offset][tid + stride];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        #pragma unroll
        for (int row_offset = 0; row_offset < MAX_ROWS_PER_BLOCK; ++row_offset) {
            if (row_offset < rows_per_block && row_base + row_offset < n_rows) {
                out[(row_base + row_offset) * out_features + out_col] = __float2half(partial[row_offset][0]);
            }
        }
    }
}

torch::Tensor q4k_linear(torch::Tensor input, torch::Tensor blocks, int64_t out_features, int64_t in_features) {
    TORCH_CHECK(input.is_cuda(), "input must be CUDA");
    TORCH_CHECK(blocks.is_cuda(), "blocks must be CUDA");
    TORCH_CHECK(input.scalar_type() == torch::kFloat16, "input must be fp16");
    TORCH_CHECK(blocks.scalar_type() == torch::kUInt8, "blocks must be uint8");
    TORCH_CHECK(input.dim() == 2, "input must have shape [N, K]");
    TORCH_CHECK(blocks.dim() == 2 && blocks.size(1) == 144, "blocks must have shape [B, 144]");
    TORCH_CHECK(input.size(1) == in_features, "input K must match in_features");
    TORCH_CHECK(in_features % 256 == 0, "in_features must be divisible by 256");
    int64_t blocks_per_row = in_features / 256;
    TORCH_CHECK(blocks.size(0) == out_features * blocks_per_row, "block count must match out_features * in_features / 256");
    auto input_contig = input.contiguous();
    auto blocks_contig = blocks.contiguous();
    auto out = torch::empty({input_contig.size(0), out_features}, input_contig.options());
    dim3 grid(input_contig.size(0), out_features);
    q4k_linear_kernel<<<grid, 256>>>(
        reinterpret_cast<const half*>(input_contig.data_ptr<at::Half>()),
        blocks_contig.data_ptr<unsigned char>(),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        static_cast<int>(input_contig.size(0)),
        static_cast<int>(out_features),
        static_cast<int>(blocks_per_row)
    );
    return out;
}

torch::Tensor q4k_linear_tiled_rows(
    torch::Tensor input,
    torch::Tensor blocks,
    int64_t out_features,
    int64_t in_features,
    int64_t rows_per_block
) {
    TORCH_CHECK(input.is_cuda(), "input must be CUDA");
    TORCH_CHECK(blocks.is_cuda(), "blocks must be CUDA");
    TORCH_CHECK(input.scalar_type() == torch::kFloat16, "input must be fp16");
    TORCH_CHECK(blocks.scalar_type() == torch::kUInt8, "blocks must be uint8");
    TORCH_CHECK(input.dim() == 2, "input must have shape [N, K]");
    TORCH_CHECK(blocks.dim() == 2 && blocks.size(1) == 144, "blocks must have shape [B, 144]");
    TORCH_CHECK(input.size(1) == in_features, "input K must match in_features");
    TORCH_CHECK(in_features % 256 == 0, "in_features must be divisible by 256");
    TORCH_CHECK(rows_per_block >= 1 && rows_per_block <= 16, "rows_per_block must be in [1, 16]");
    int64_t blocks_per_row = in_features / 256;
    TORCH_CHECK(blocks.size(0) == out_features * blocks_per_row, "block count must match out_features * in_features / 256");
    auto input_contig = input.contiguous();
    auto blocks_contig = blocks.contiguous();
    auto out = torch::empty({input_contig.size(0), out_features}, input_contig.options());
    dim3 grid((input_contig.size(0) + rows_per_block - 1) / rows_per_block, out_features);
    q4k_linear_tiled_rows_kernel<<<grid, 256>>>(
        reinterpret_cast<const half*>(input_contig.data_ptr<at::Half>()),
        blocks_contig.data_ptr<unsigned char>(),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        static_cast<int>(input_contig.size(0)),
        static_cast<int>(out_features),
        static_cast<int>(blocks_per_row),
        static_cast<int>(rows_per_block)
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q4k_linear", &q4k_linear, "Direct Q4_K packed-weight linear");
    m.def("q4k_linear_tiled_rows", &q4k_linear_tiled_rows, "Direct Q4_K packed-weight linear with row tiling");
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
    source_path = build_root / "q4k_linear_ext.cu"
    source_path.write_text(CUDA_SRC)
    return load(
        name="ggufusion_q4k_linear_ext",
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
    parser.add_argument("--rows", type=int, default=2)
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--rows-per-block", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.rows <= 0 or args.in_features <= 0 or args.out_features <= 0:
        raise SystemExit("rows/in-features/out-features must be > 0")
    if args.in_features % 256 != 0:
        raise SystemExit("--in-features must be divisible by 256 for Q4_K")
    if args.repeat <= 0:
        raise SystemExit("--repeat must be > 0")
    if args.warmup < 0:
        raise SystemExit("--warmup must be >= 0")
    if not 1 <= args.rows_per_block <= 16:
        raise SystemExit("--rows-per-block must be in [1, 16]")

    dequant = _load_comfy_dequant(args.comfy_root)
    build_root = Path(tempfile.mkdtemp(prefix="ggufusion-q4k-linear-build-"))
    extension = _build_extension(build_root)

    blocks_per_row = args.in_features // 256
    n_blocks = args.out_features * blocks_per_row
    torch.manual_seed(20260526)
    blocks = torch.randint(0, 256, (n_blocks, 144), device="cuda", dtype=torch.uint8)
    scale_words = torch.randint(1, 128, (n_blocks, 2), device="cuda", dtype=torch.int16)
    blocks[:, :4] = scale_words.view(torch.uint8).reshape(n_blocks, 4)
    inputs = torch.randn((args.rows, args.in_features), device="cuda", dtype=torch.float16) * 0.125

    weight = dequant.dequantize_blocks_Q4_K(blocks, 256, 144, torch.float16).reshape(args.out_features, args.in_features)
    reference = torch.nn.functional.linear(inputs, weight)
    candidate = extension.q4k_linear(inputs, blocks, args.out_features, args.in_features)
    candidate_tiled = extension.q4k_linear_tiled_rows(
        inputs,
        blocks,
        args.out_features,
        args.in_features,
        args.rows_per_block,
    )
    torch.cuda.synchronize()
    diff = (reference - candidate).abs()
    tiled_diff = (reference - candidate_tiled).abs()

    for _ in range(args.warmup):
        weight = dequant.dequantize_blocks_Q4_K(blocks, 256, 144, torch.float16).reshape(args.out_features, args.in_features)
        torch.nn.functional.linear(inputs, weight)
        extension.q4k_linear(inputs, blocks, args.out_features, args.in_features)
        extension.q4k_linear_tiled_rows(inputs, blocks, args.out_features, args.in_features, args.rows_per_block)

    reference_ms = _measure(
        lambda: torch.nn.functional.linear(
            inputs,
            dequant.dequantize_blocks_Q4_K(blocks, 256, 144, torch.float16).reshape(args.out_features, args.in_features),
        ),
        args.repeat,
    )
    dense_linear_ms = _measure(lambda: torch.nn.functional.linear(inputs, weight), args.repeat)
    candidate_ms = _measure(lambda: extension.q4k_linear(inputs, blocks, args.out_features, args.in_features), args.repeat)
    candidate_tiled_ms = _measure(
        lambda: extension.q4k_linear_tiled_rows(inputs, blocks, args.out_features, args.in_features, args.rows_per_block),
        args.repeat,
    )

    payload = {
        "schema": "ggufusion.q4k_linear_probe.v1",
        "rows": args.rows,
        "in_features": args.in_features,
        "out_features": args.out_features,
        "blocks_per_row": blocks_per_row,
        "block_count": n_blocks,
        "input_bytes": args.rows * args.in_features * 2,
        "packed_weight_bytes": n_blocks * 144,
        "dense_weight_bytes": args.out_features * args.in_features * 2,
        "output_bytes": args.rows * args.out_features * 2,
        "repeat": args.repeat,
        "rows_per_block": args.rows_per_block,
        "reference_dequant_linear_ms": reference_ms,
        "dense_linear_only_ms": dense_linear_ms,
        "candidate_direct_linear_ms": candidate_ms,
        "candidate_tiled_rows_linear_ms": candidate_tiled_ms,
        "speedup_vs_dequant_linear": None if candidate_ms <= 0 else reference_ms / candidate_ms,
        "speedup_vs_dense_linear_only": None if candidate_ms <= 0 else dense_linear_ms / candidate_ms,
        "tiled_speedup_vs_dequant_linear": None if candidate_tiled_ms <= 0 else reference_ms / candidate_tiled_ms,
        "tiled_speedup_vs_dense_linear_only": None if candidate_tiled_ms <= 0 else dense_linear_ms / candidate_tiled_ms,
        "max_abs": float(diff.max().item()),
        "mean_abs": float(diff.float().mean().item()),
        "tiled_max_abs": float(tiled_diff.max().item()),
        "tiled_mean_abs": float(tiled_diff.float().mean().item()),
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
