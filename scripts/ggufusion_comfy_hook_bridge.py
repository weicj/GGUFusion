# GGUFusion env-controlled hook bridge v40
try:
    import atexit
    import functools
    import importlib.util
    import inspect
    import json
    import logging
    import os
    import signal
    import sys
    import time

    if (
        os.environ.get("GGUFUSION_COMFY_TIMING") == "1"
        or os.environ.get("GGUFUSION_COMFY_HOOKS") == "1"
        or os.environ.get("GGUFUSION_GGUF_DEQUANT_PROFILE") == "1"
        or os.environ.get("GGUFUSION_GGUF_LINEAR_PROFILE") == "1"
        or os.environ.get("GGUFUSION_GGUF_MATERIALIZATION_PROFILE") == "1"
        or os.environ.get("GGUFUSION_GGUF_LOAD_DEFERRED_SYNC") == "1"
        or os.environ.get("GGUFUSION_GGUF_ASYNC_WEIGHT_TRANSFER") == "1"
        or os.environ.get("GGUFUSION_PATCHED_LORA_BYPASS_LINEAR") == "1"
    ):
        _workspace = os.environ.get("GGUFUSION_WORKSPACE", "/tmp/ggufusion-workspace")
        for _path in (os.path.join(_workspace, "src"), os.path.join(_workspace, "scripts")):
            if _path not in sys.path:
                sys.path.insert(0, _path)
        _comfy_root = os.getcwd()
        _utils_dir = os.path.join(_comfy_root, "utils")
        _utils_init = os.path.join(_utils_dir, "__init__.py")
        if os.path.isfile(_utils_init):
            _utils_spec = importlib.util.spec_from_file_location(
                "utils",
                _utils_init,
                submodule_search_locations=[_utils_dir],
            )
            if _utils_spec is not None and _utils_spec.loader is not None:
                _utils_module = importlib.util.module_from_spec(_utils_spec)
                sys.modules["utils"] = _utils_module
                _utils_spec.loader.exec_module(_utils_module)
        _existing_utils = sys.modules.get("utils")
        if _existing_utils is not None and not hasattr(_existing_utils, "__path__"):
            sys.modules.pop("utils", None)

        _rec = None
        _states = {}
        _restores = []
        _gguf_hook_retry_state = {
            "schema": "ggufusion.gguf_hook_retry.v1",
            "enabled": (
                os.environ.get("GGUFUSION_COMFY_HOOKS") == "1"
                or os.environ.get("GGUFUSION_GGUF_DEQUANT_PROFILE") == "1"
                or os.environ.get("GGUFUSION_GGUF_LINEAR_PROFILE") == "1"
                or os.environ.get("GGUFUSION_GGUF_MATERIALIZATION_PROFILE") == "1"
                or os.environ.get("GGUFUSION_GGUF_LOAD_DEFERRED_SYNC") == "1"
                or os.environ.get("GGUFUSION_GGUF_ASYNC_WEIGHT_TRANSFER") == "1"
                or os.environ.get("GGUFUSION_PATCHED_LORA_BYPASS_LINEAR") == "1"
            ),
            "attempts": 0,
            "successful_groups": [],
            "pending_groups": [],
            "last_reason": None,
            "last_attempt_at_ms": None,
            "last_success_at_ms": None,
        }
        _allow_direct_linear_cold_build_env = os.environ.get("GGUFUSION_DIRECT_LINEAR_ALLOW_COLD_BUILD")
        _allow_direct_linear_cold_build_default = (
            _allow_direct_linear_cold_build_env not in {"0", "false", "False", "no", "NO"}
        )
        _timing = {
            "schema": "ggufusion.comfy_timing.v1",
            "sampler_custom_advanced_calls": 0,
            "sampler_custom_advanced_wall_ms": 0.0,
            "sampler_custom_advanced_cuda_ms": 0.0,
            "sampler_custom_advanced_last": None,
            "cfg_guider_sample_calls": 0,
            "cfg_guider_sample_wall_ms": 0.0,
            "cfg_guider_sample_cuda_ms": 0.0,
            "cfg_guider_sample_last": None,
            "cfg_guider_inner_sample_calls": 0,
            "cfg_guider_inner_sample_wall_ms": 0.0,
            "cfg_guider_inner_sample_cuda_ms": 0.0,
            "cfg_guider_inner_sample_last": None,
            "sampler_phases": {},
            "sampler_phase_events": [],
            "partially_load_events": [],
            "sync_cuda": os.environ.get("GGUFUSION_COMFY_TIMING_SYNC") == "1",
        }
        _node_timing = {
            "schema": "ggufusion.comfy_node_timing.v1",
            "sync_cuda": os.environ.get("GGUFUSION_COMFY_TIMING_SYNC") == "1",
            "calls": 0,
            "total_wall_ms": 0.0,
            "by_class": {},
            "by_node": {},
            "by_prompt": {},
            "last": [],
        }
        _patched_cast_cache_profile_transition = {
            "enabled": os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_PROFILE_FIRST_PROMPT") == "1",
            "first_prompt_id": None,
            "plan_built_at_prompt_id": None,
            "attempts": 0,
        }
        _gguf_layer_tagging_state = {
            "schema": "ggufusion.gguf_layer_tagging.v1",
            "enabled": False,
            "attempts": 0,
            "tagged_layers_total": 0,
            "last": [],
            "fallbacks": {},
        }
        _gguf_layer_tagged_roots = set()

        def _record_timing_bucket(bucket, key, elapsed_ms, status=None):
            if key is None:
                key = "unknown"
            key = str(key)
            entry = bucket.setdefault(key, {"calls": 0, "total_wall_ms": 0.0, "last_wall_ms": None})
            entry["calls"] += 1
            entry["total_wall_ms"] += elapsed_ms
            entry["last_wall_ms"] = elapsed_ms
            if status is not None:
                entry["last_status"] = status

        def _record_sampler_phase(name, elapsed_ms, status=None, detail=None):
            _record_timing_bucket(_timing["sampler_phases"], name, elapsed_ms, status)
            event = {
                "name": str(name),
                "elapsed_ms": elapsed_ms,
                "status": status,
            }
            if detail is not None:
                event["detail"] = detail
            _timing["sampler_phase_events"].append(event)
            if len(_timing["sampler_phase_events"]) > 256:
                del _timing["sampler_phase_events"][:-256]

        def _safe_model_detail(model_patcher):
            try:
                model = getattr(model_patcher, "model", None)
                inner = getattr(model, "model", None)
                loaded_size = getattr(model_patcher, "loaded_size", None)
                model_size = getattr(model_patcher, "model_size", None)
                current_device = getattr(model_patcher, "current_loaded_device", None)
                return {
                    "patcher_id": id(model_patcher),
                    "model_id": id(model),
                    "inner_model_id": id(inner),
                    "class": type(model_patcher).__name__,
                    "model_class": type(inner).__name__ if inner is not None else None,
                    "load_device": str(getattr(model_patcher, "load_device", None)),
                    "offload_device": str(getattr(model_patcher, "offload_device", None)),
                    "current_device": str(current_device()) if callable(current_device) else None,
                    "loaded_size": loaded_size() if callable(loaded_size) else None,
                    "model_size": model_size() if callable(model_size) else None,
                    "is_dynamic": bool(model_patcher.is_dynamic()) if hasattr(model_patcher, "is_dynamic") else None,
                }
            except Exception as exc:
                return {"detail_error": repr(exc)}

        def _gguf_layer_tagging_requested():
            return (
                os.environ.get("GGUFUSION_PATCHED_CAST_CACHE") == "1"
                or os.environ.get("GGUFUSION_GGUF_DEQUANT_CACHE_RECORD_ENTRIES") == "1"
                or os.environ.get("GGUFUSION_GGUF_DEQUANT_CACHE_ADMISSION_POLICY") == "profile"
            )

        def _remember_gguf_layer_tagging_event(event):
            _gguf_layer_tagging_state["last"].append(event)
            if len(_gguf_layer_tagging_state["last"]) > 32:
                del _gguf_layer_tagging_state["last"][:-32]

        def _iter_gguf_layer_tagging_candidates(root):
            seen = set()
            stack = [(root, "root", 0)]
            while stack:
                obj, path, depth = stack.pop()
                if obj is None:
                    continue
                ident = id(obj)
                if ident in seen:
                    continue
                seen.add(ident)
                yield obj, path
                if depth >= 4:
                    continue
                for attr in ("model", "diffusion_model", "inner_model", "module"):
                    try:
                        child = getattr(obj, attr, None)
                    except Exception:
                        child = None
                    if child is not None:
                        stack.append((child, f"{path}.{attr}", depth + 1))

        def _tag_gguf_layers_for_root(root, reason):
            if not _gguf_layer_tagging_requested() or root is None:
                return
            root_id = id(root)
            if root_id in _gguf_layer_tagged_roots:
                return
            _gguf_layer_tagged_roots.add(root_id)
            _gguf_layer_tagging_state["enabled"] = True
            _gguf_layer_tagging_state["attempts"] += 1
            try:
                import ltx_sulphur_comfy_sampler_probe as _ggf_tagging

                tag_fn = getattr(_ggf_tagging, "_tag_gguf_layers", None)
                if not callable(tag_fn):
                    _gguf_layer_tagging_state["fallbacks"]["missing_tag_fn"] = (
                        _gguf_layer_tagging_state["fallbacks"].get("missing_tag_fn", 0) + 1
                    )
                    return
                tagged_total = 0
                candidate_count = 0
                tagged_paths = []
                for candidate, path in _iter_gguf_layer_tagging_candidates(root):
                    candidate_count += 1
                    try:
                        tagged = int(tag_fn(candidate) or 0)
                    except Exception:
                        _gguf_layer_tagging_state["fallbacks"]["tag_exception"] = (
                            _gguf_layer_tagging_state["fallbacks"].get("tag_exception", 0) + 1
                        )
                        continue
                    if tagged > 0:
                        tagged_total += tagged
                        tagged_paths.append(
                            {
                                "path": path,
                                "class": type(candidate).__name__,
                                "tagged_layers": tagged,
                            }
                        )
                _gguf_layer_tagging_state["tagged_layers_total"] += tagged_total
                _remember_gguf_layer_tagging_event(
                    {
                        "reason": str(reason),
                        "root_class": type(root).__name__,
                        "candidate_count": candidate_count,
                        "tagged_layers": tagged_total,
                        "tagged_paths": tagged_paths[:8],
                    }
                )
            except Exception:
                _gguf_layer_tagging_state["fallbacks"]["exception"] = (
                    _gguf_layer_tagging_state["fallbacks"].get("exception", 0) + 1
                )
                logging.exception("GGUFusion GGUF layer tagging failed")

        def _record_partially_load_event(phase_name, model_patcher, device_to, extra_memory, force_patch_weights, elapsed_ms, status, result, before_detail):
            after_detail = _safe_model_detail(model_patcher)
            event = {
                "phase": str(phase_name),
                "elapsed_ms": elapsed_ms,
                "status": status,
                "device_to": str(device_to),
                "extra_memory": float(extra_memory) if isinstance(extra_memory, (int, float)) else repr(extra_memory),
                "force_patch_weights": bool(force_patch_weights),
                "result": result if result is None or isinstance(result, (int, float, str, bool)) else repr(result),
                "before": before_detail,
                "after": after_detail,
            }
            _timing["partially_load_events"].append(event)
            if len(_timing["partially_load_events"]) > 64:
                del _timing["partially_load_events"][:-64]

        def _record_node_timing(prompt_id, node_id, class_type, elapsed_ms, status=None):
            prompt_key = str(prompt_id) if prompt_id is not None else "unknown"
            node_key = str(node_id) if node_id is not None else "unknown"
            class_key = str(class_type) if class_type is not None else "unknown"
            _node_timing["calls"] += 1
            _node_timing["total_wall_ms"] += elapsed_ms
            _record_timing_bucket(_node_timing["by_class"], class_key, elapsed_ms, status)
            _record_timing_bucket(_node_timing["by_node"], node_key, elapsed_ms, status)
            _node_timing["by_node"][node_key]["class_type"] = class_key
            prompt_entry = _node_timing["by_prompt"].setdefault(
                prompt_key,
                {"calls": 0, "total_wall_ms": 0.0, "by_class": {}, "by_node": {}},
            )
            prompt_entry["calls"] += 1
            prompt_entry["total_wall_ms"] += elapsed_ms
            _record_timing_bucket(prompt_entry["by_class"], class_key, elapsed_ms, status)
            _record_timing_bucket(prompt_entry["by_node"], node_key, elapsed_ms, status)
            prompt_entry["by_node"][node_key]["class_type"] = class_key
            _node_timing["last"].append(
                {
                    "prompt_id": prompt_key,
                    "node_id": node_key,
                    "class_type": class_key,
                    "elapsed_ms": elapsed_ms,
                    "status": status,
                }
            )
            if len(_node_timing["last"]) > 128:
                del _node_timing["last"][:-128]

        def _maybe_sync_cuda():
            if not _timing["sync_cuda"]:
                return
            try:
                import torch as _torch
                _cuda = getattr(_torch, "cuda", None)
                _sync = getattr(_cuda, "synchronize", None)
                if callable(_sync):
                    _sync()
            except Exception:
                pass

        def _patched_cast_cache_free_bytes_by_device():
            try:
                import ltx_sulphur_comfy_sampler_probe as _ggf
            except Exception:
                return {}
            try:
                snapshot = _ggf._cuda_memory_snapshot()
            except Exception:
                return {}
            if not isinstance(snapshot, dict) or not snapshot.get("available"):
                return {}
            devices = snapshot.get("devices")
            if not isinstance(devices, list):
                return {}
            free_bytes_by_device = {}
            for item in devices:
                if not isinstance(item, dict):
                    continue
                logical = item.get("logical")
                free_bytes = item.get("free_bytes")
                if logical is None or not isinstance(free_bytes, (int, float)):
                    continue
                free_bytes_by_device[str(logical)] = int(free_bytes)
            return free_bytes_by_device

        def _maybe_finalize_patched_cast_cache_profile(prompt_id):
            if not _patched_cast_cache_profile_transition["enabled"] or prompt_id is None:
                return
            prompt_key = str(prompt_id)
            first_prompt_id = _patched_cast_cache_profile_transition["first_prompt_id"]
            if first_prompt_id is None:
                _patched_cast_cache_profile_transition["first_prompt_id"] = prompt_key
                return
            if prompt_key == first_prompt_id:
                return
            if _patched_cast_cache_profile_transition["plan_built_at_prompt_id"] is not None:
                return
            state = _states.get("gguf_patched_cast_cache")
            if state is None:
                _patched_cast_cache_profile_transition["plan_built_at_prompt_id"] = prompt_key
                return
            if getattr(state, "admission_plan_built", False):
                _patched_cast_cache_profile_transition["plan_built_at_prompt_id"] = prompt_key
                return
            _patched_cast_cache_profile_transition["attempts"] += 1
            try:
                if hasattr(state, "set_profiling_enabled"):
                    state.set_profiling_enabled(False)
                if getattr(state, "auto_budget", False) and hasattr(state, "apply_auto_budget"):
                    state.apply_auto_budget(
                        enabled=True,
                        free_bytes_by_device=_patched_cast_cache_free_bytes_by_device(),
                        reserve_bytes=int(getattr(state, "auto_budget_reserve_bytes", 0) or 0),
                        max_extra_bytes_per_device=getattr(state, "auto_budget_max_extra_bytes_per_device", None),
                    )
                if hasattr(state, "build_admission_plan"):
                    state.build_admission_plan()
                _patched_cast_cache_profile_transition["plan_built_at_prompt_id"] = prompt_key
                if _rec is not None:
                    _rec.mark(
                        "gguf_patched_cast_cache.admission_plan_built",
                        {
                            "first_prompt_id": first_prompt_id,
                            "measured_prompt_id": prompt_key,
                            "attempts": _patched_cast_cache_profile_transition["attempts"],
                            "plan": getattr(state, "_admission_plan_payload", lambda: None)(),
                        },
                    )
            except Exception:
                logging.exception("GGUFusion patched cast cache admission build failed before prompt %s", prompt_key)

        def _install_execution_node_timing():
            try:
                import execution as _execution

                _original_execute_node = getattr(_execution, "execute", None)
                if _original_execute_node is None or getattr(_original_execute_node, "_ggufusion_node_timed", False):
                    return

                @functools.wraps(_original_execute_node)
                async def _timed_execute_node(*args, **kwargs):
                    _maybe_install_pending_gguf_hooks("execution_before", allow_direct_linear_cold_build=False)
                    _dynprompt = kwargs.get("dynprompt")
                    if _dynprompt is None and len(args) > 1:
                        _dynprompt = args[1]
                    _node_id = kwargs.get("current_item")
                    if _node_id is None and len(args) > 3:
                        _node_id = args[3]
                    _prompt_id = kwargs.get("prompt_id")
                    if _prompt_id is None and len(args) > 6:
                        _prompt_id = args[6]
                    _class_type = None
                    try:
                        if _dynprompt is not None and _node_id is not None:
                            _node = _dynprompt.get_node(_node_id)
                            if isinstance(_node, dict):
                                _class_type = _node.get("class_type")
                    except Exception:
                        _class_type = None
                    _status = None
                    _maybe_finalize_patched_cast_cache_profile(_prompt_id)
                    _maybe_sync_cuda()
                    _started = time.perf_counter()
                    try:
                        _result = await _original_execute_node(*args, **kwargs)
                        try:
                            if isinstance(_result, tuple) and len(_result) > 0:
                                _status = getattr(_result[0], "name", str(_result[0]))
                        except Exception:
                            _status = None
                        return _result
                    finally:
                        _maybe_sync_cuda()
                        _elapsed_ms = (time.perf_counter() - _started) * 1000.0
                        _record_node_timing(_prompt_id, _node_id, _class_type, _elapsed_ms, _status)
                        _maybe_install_pending_gguf_hooks("execution_after", allow_direct_linear_cold_build=False)

                _timed_execute_node._ggufusion_node_timed = True
                _execution.execute = _timed_execute_node
            except Exception:
                logging.exception("GGUFusion execution node timing hook install failed")

        class _JsonState:
            def __init__(self, payload):
                self.payload = payload

            def to_json(self):
                return dict(self.payload)

        def _add_state(name, pair):
            _restore, _state = pair
            _restores.append(_restore)
            _states[name] = _state

        _states["gguf_hook_retry"] = _JsonState(_gguf_hook_retry_state)
        _states["gguf_layer_tagging"] = _JsonState(_gguf_layer_tagging_state)

        def _state_installed(state):
            return bool(getattr(state, "installed", False))

        def _state_has_activity(state):
            if state is None:
                return False
            if _state_installed(state):
                return True
            if not bool(getattr(state, "enabled", True)):
                return True
            activity_fields = (
                "calls",
                "load_calls",
                "hits",
                "misses",
                "stores",
                "entry_count",
                "profile_calls",
                "total_calls",
            )
            for field in activity_fields:
                value = getattr(state, field, None)
                if isinstance(value, (int, float)) and value > 0:
                    return True
            entries = getattr(state, "entries", None)
            if isinstance(entries, dict) and entries:
                return True
            items = getattr(state, "items", None)
            if isinstance(items, dict) and items:
                return True
            return False

        def _state_unavailable_for_later(state):
            skips = getattr(state, "skips", None)
            if isinstance(skips, dict):
                retryable = (
                    "gguf_ops_module_not_loaded",
                    "gguf_dequant_module_not_loaded",
                    "gguf_nodes_module_not_loaded",
                )
                if any(skips.get(reason) for reason in retryable):
                    return True
            return False

        def _remember_gguf_install_result(name, restore, state, *, required):
            _states[name] = state
            resolved = (
                _state_installed(state)
                or _state_has_activity(state)
                or not required
                or not _state_unavailable_for_later(state)
            )
            if resolved:
                _restores.append(restore)
            if resolved:
                if name not in _gguf_hook_retry_state["successful_groups"]:
                    _gguf_hook_retry_state["successful_groups"].append(name)
            elif required and _state_unavailable_for_later(state):
                if name not in _gguf_hook_retry_state["pending_groups"]:
                    _gguf_hook_retry_state["pending_groups"].append(name)
            else:
                try:
                    restore()
                except Exception:
                    logging.exception("GGUFusion unused restore failed for %s", name)

        def _compact_gguf_pending_groups():
            installed = set(_gguf_hook_retry_state["successful_groups"])
            pending = []
            for name in _gguf_hook_retry_state["pending_groups"]:
                if name not in installed and name not in pending:
                    pending.append(name)
            _gguf_hook_retry_state["pending_groups"] = pending

        def _gguf_dequant_cache_install_args(_ggf):
            kwargs = {
                "enabled": os.environ.get("GGUFUSION_GGUF_DEQUANT_CACHE") == "1",
                "max_bytes_per_device": int(
                    os.environ.get("GGUFUSION_GGUF_DEQUANT_CACHE_MAX_BYTES_PER_DEVICE", str(2 * 1024 * 1024 * 1024))
                ),
                "min_bytes": int(os.environ.get("GGUFUSION_GGUF_DEQUANT_CACHE_MIN_BYTES", "1")),
                "max_tensor_bytes": None
                if not os.environ.get("GGUFUSION_GGUF_DEQUANT_CACHE_MAX_TENSOR_BYTES")
                else int(os.environ["GGUFUSION_GGUF_DEQUANT_CACHE_MAX_TENSOR_BYTES"]),
                "record_entries": os.environ.get("GGUFUSION_GGUF_DEQUANT_CACHE_RECORD_ENTRIES") == "1",
                "top_entries": int(os.environ.get("GGUFUSION_GGUF_DEQUANT_CACHE_TOP_ENTRIES", "20")),
                "runtime_reserve_bytes": int(
                    os.environ.get("GGUFUSION_GGUF_DEQUANT_CACHE_RUNTIME_RESERVE_BYTES", "0")
                ),
            }
            install_fn = getattr(_ggf, "_install_gguf_dequant_cache", None)
            if not callable(install_fn):
                return kwargs
            try:
                parameters = inspect.signature(install_fn).parameters
            except Exception:
                logging.exception("GGUFusion hook bridge failed to inspect %s signature", "gguf_dequant_cache")
                return kwargs
            if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values()):
                return kwargs
            allowed = {
                name
                for name, param in parameters.items()
                if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            }
            filtered = {key: value for key, value in kwargs.items() if key in allowed}
            dropped = sorted(set(kwargs) - set(filtered))
            if dropped:
                logging.warning(
                    "GGUFusion hook bridge dropping unsupported %s kwargs: %s",
                    "gguf_dequant_cache",
                    ", ".join(dropped),
                )
            return filtered

        def _gguf_patched_cast_cache_install_args(_ggf):
            kwargs = {
                "enabled": os.environ.get("GGUFUSION_PATCHED_CAST_CACHE") == "1",
                "max_bytes_per_device": int(
                    os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_MAX_BYTES_PER_DEVICE", str(2 * 1024 * 1024 * 1024))
                ),
                "min_bytes": int(os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_MIN_BYTES", "1")),
                "max_tensor_bytes": None
                if not os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_MAX_TENSOR_BYTES")
                else int(os.environ["GGUFUSION_PATCHED_CAST_CACHE_MAX_TENSOR_BYTES"]),
                "record_entries": os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_RECORD_ENTRIES", "1") != "0",
                "top_entries": int(os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_TOP_ENTRIES", "20")),
                "admission_policy": os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_ADMISSION_POLICY", "first-fit"),
                "admission_score": os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_ADMISSION_SCORE", "cast-ms"),
                "min_cast_ms_per_mib": None
                if not os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_MIN_CAST_MS_PER_MIB")
                else float(os.environ["GGUFUSION_PATCHED_CAST_CACHE_MIN_CAST_MS_PER_MIB"]),
                "target_cast_ms_coverage": None
                if not os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_TARGET_CAST_MS_COVERAGE")
                else float(os.environ["GGUFUSION_PATCHED_CAST_CACHE_TARGET_CAST_MS_COVERAGE"]),
                "profiling_enabled": os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_PROFILE_FIRST_PROMPT") == "1",
                "shape_filter": _ggf._parse_q4k_direct_linear_shape_filter(os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_SHAPE_FILTER")),
                "enable_cold_replacement": os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_COLD_REPLACEMENT") == "1",
                "evict_after_hits": None
                if not os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_EVICT_AFTER_HITS")
                else int(os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_EVICT_AFTER_HITS")),
                "evict_after_hits_require_budget_exhaustion": (
                    os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_EVICT_AFTER_HITS_REQUIRE_BUDGET_EXHAUSTION") == "1"
                ),
                "pool_shape_filtered_cuda_dequant": os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_POOL_SHAPE_FILTERED_CUDA_DEQUANT") == "1",
                "pool_rejected_cuda_dequant": os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_POOL_REJECTED_CUDA_DEQUANT") == "1",
                "auto_budget": os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_AUTO_BUDGET") == "1",
                "auto_budget_reserve_bytes": int(
                    os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_AUTO_BUDGET_RESERVE_BYTES", str(1 * 1024 * 1024 * 1024))
                ),
                "auto_budget_max_extra_bytes_per_device": None
                if not os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_AUTO_BUDGET_MAX_EXTRA_BYTES_PER_DEVICE")
                else int(os.environ["GGUFUSION_PATCHED_CAST_CACHE_AUTO_BUDGET_MAX_EXTRA_BYTES_PER_DEVICE"]),
                "runtime_reserve_bytes": int(
                    os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_RUNTIME_RESERVE_BYTES", str(1024 * 1024 * 1024))
                ),
                "shape_filter_auto_promote_after_skips": None
                if not os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_SHAPE_FILTER_AUTO_PROMOTE_AFTER_SKIPS")
                else int(os.environ["GGUFUSION_PATCHED_CAST_CACHE_SHAPE_FILTER_AUTO_PROMOTE_AFTER_SKIPS"]),
                "shape_filter_auto_promote_max_shapes": None
                if not os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_SHAPE_FILTER_AUTO_PROMOTE_MAX_SHAPES")
                else int(os.environ["GGUFUSION_PATCHED_CAST_CACHE_SHAPE_FILTER_AUTO_PROMOTE_MAX_SHAPES"]),
                "disable_low_reuse_shapes": os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_DISABLE_LOW_REUSE_SHAPES") == "1",
                "low_reuse_shape_miss_threshold": int(
                    os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_LOW_REUSE_MISS_THRESHOLD", "0")
                ),
                "low_reuse_shape_zero_hit_window": int(
                    os.environ.get("GGUFUSION_PATCHED_CAST_CACHE_LOW_REUSE_ZERO_HIT_WINDOW", "0")
                ),
            }
            install_fn = getattr(_ggf, "_install_gguf_patched_cast_cache", None)
            if not callable(install_fn):
                return kwargs
            try:
                parameters = inspect.signature(install_fn).parameters
            except Exception:
                logging.exception("GGUFusion hook bridge failed to inspect %s signature", "gguf_patched_cast_cache")
                return kwargs
            if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values()):
                return kwargs
            allowed = {
                name
                for name, param in parameters.items()
                if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            }
            filtered = {key: value for key, value in kwargs.items() if key in allowed}
            dropped = sorted(set(kwargs) - set(filtered))
            if dropped:
                logging.warning(
                    "GGUFusion hook bridge dropping unsupported %s kwargs: %s",
                    "gguf_patched_cast_cache",
                    ", ".join(dropped),
                )
            return filtered

        def _gguf_core_hooks_enabled():
            return os.environ.get("GGUFUSION_COMFY_HOOKS") == "1"

        def _gguf_profile_hooks_requested():
            return (
                os.environ.get("GGUFUSION_GGUF_DEQUANT_PROFILE") == "1"
                or os.environ.get("GGUFUSION_GGUF_LINEAR_PROFILE") == "1"
                or os.environ.get("GGUFUSION_GGUF_MATERIALIZATION_PROFILE") == "1"
                or os.environ.get("GGUFUSION_GGUF_LOAD_DEFERRED_SYNC") == "1"
                or os.environ.get("GGUFUSION_GGUF_ASYNC_WEIGHT_TRANSFER") == "1"
                or os.environ.get("GGUFUSION_PATCHED_LORA_BYPASS_LINEAR") == "1"
            )

        def _install_available_gguf_hooks(reason, *, allow_direct_linear_cold_build=None):
            if not _gguf_core_hooks_enabled() and not _gguf_profile_hooks_requested():
                return
            if _rec is None:
                return
            try:
                import ltx_sulphur_comfy_sampler_probe as _ggf
            except Exception:
                logging.exception("GGUFusion GGUF hook retry import failed")
                return
            _gguf_hook_retry_state["attempts"] += 1
            _gguf_hook_retry_state["last_reason"] = reason
            _gguf_hook_retry_state["last_attempt_at_ms"] = int(time.time() * 1000)
            if allow_direct_linear_cold_build is None:
                allow_direct_linear_cold_build = _allow_direct_linear_cold_build_default

            if _gguf_core_hooks_enabled():
                constant_state = _states.get("gguf_dequant_constant_cache")
                constant_payload = getattr(constant_state, "payload", None)
                if not isinstance(constant_payload, dict):
                    constant_payload = {
                        "schema": "ggufusion.gguf_dequant_constant_cache.retry.v1",
                        "installed": False,
                        "skips": {},
                    }
                if not constant_payload.get("installed"):
                    dequant_module = _ggf._find_gguf_dequant_module()
                    if dequant_module is None:
                        skips = constant_payload.setdefault("skips", {})
                        skips["gguf_dequant_module_not_loaded"] = skips.get("gguf_dequant_module_not_loaded", 0) + 1
                        if "gguf_dequant_constant_cache" not in _gguf_hook_retry_state["pending_groups"]:
                            _gguf_hook_retry_state["pending_groups"].append("gguf_dequant_constant_cache")
                    else:
                        _restores.append(_ggf._install_gguf_dequant_constant_cache(_rec, enabled=True))
                        constant_payload["installed"] = True
                        constant_payload["dequant_module"] = getattr(dequant_module, "__name__", None)
                        if "gguf_dequant_constant_cache" not in _gguf_hook_retry_state["successful_groups"]:
                            _gguf_hook_retry_state["successful_groups"].append("gguf_dequant_constant_cache")
                    _states["gguf_dequant_constant_cache"] = _JsonState(constant_payload)

            required_hooks = []
            if _gguf_core_hooks_enabled():
                required_hooks.extend(
                    [
                        "gguf_cast_device_fastpath",
                        "gguf_q4k_cuda_dequant",
                        "gguf_q5k_cuda_dequant",
                        "gguf_q6k_cuda_dequant",
                        "gguf_dequant_cache",
                        "gguf_patched_cast_cache",
                    ]
                )
            if _gguf_core_hooks_enabled() and os.environ.get("GGUFUSION_ENABLE_DIRECT_LINEAR") == "1":
                required_hooks.extend(["gguf_q4k_direct_linear", "gguf_q5k_direct_linear", "gguf_q6k_direct_linear"])
            if os.environ.get("GGUFUSION_LTX_ATTENTION_FASTPATH") == "1":
                required_hooks.append("ltx_attention_fastpath")
            if os.environ.get("GGUFUSION_LTX_EXECUTION_GRAPH") == "1":
                required_hooks.append("ltx_execution_graph")
            if os.environ.get("GGUFUSION_GGUF_DEQUANT_PROFILE") == "1":
                required_hooks.append("gguf_dequant_profile")
            if os.environ.get("GGUFUSION_GGUF_LINEAR_PROFILE") == "1":
                required_hooks.append("gguf_linear_profile")
            if os.environ.get("GGUFUSION_GGUF_MATERIALIZATION_PROFILE") == "1":
                required_hooks.append("gguf_materialization_profile")
            if os.environ.get("GGUFUSION_GGUF_LOAD_DEFERRED_SYNC") == "1":
                required_hooks.append("gguf_load_deferred_sync")
            if os.environ.get("GGUFUSION_GGUF_ASYNC_WEIGHT_TRANSFER") == "1":
                required_hooks.append("gguf_async_weight_transfer")
            if os.environ.get("GGUFUSION_PATCHED_LORA_BYPASS_LINEAR") == "1":
                required_hooks.append("gguf_patched_lora_bypass_linear")
            if os.environ.get("GGUFUSION_LTX_ATTENTION_SEQUENCE_PARALLEL") == "1":
                required_hooks.append("ltx_attention_sequence_parallel")

            def _needs_install(name):
                state = _states.get(name)
                return (
                    name in required_hooks
                    and name not in _gguf_hook_retry_state["successful_groups"]
                    and not _state_has_activity(state)
                )

            if _needs_install("gguf_cast_device_fastpath"):
                _remember_gguf_install_result(
                    "gguf_cast_device_fastpath",
                    *_ggf._install_gguf_cast_device_fastpath(
                        _rec,
                        enabled=os.environ.get("GGUFUSION_GGUF_CAST_DEVICE_FASTPATH", "1") != "0",
                    ),
                    required=True,
                )
            if _needs_install("gguf_q4k_cuda_dequant"):
                _remember_gguf_install_result(
                    "gguf_q4k_cuda_dequant",
                    *_ggf._install_gguf_q4k_cuda_dequant(_rec, enabled=True),
                    required=True,
                )
            if _needs_install("gguf_q5k_cuda_dequant"):
                _remember_gguf_install_result(
                    "gguf_q5k_cuda_dequant",
                    *_ggf._install_gguf_q5k_cuda_dequant(_rec, enabled=True),
                    required=True,
                )
            if _needs_install("gguf_q6k_cuda_dequant"):
                _remember_gguf_install_result(
                    "gguf_q6k_cuda_dequant",
                    *_ggf._install_gguf_q6k_cuda_dequant(_rec, enabled=True),
                    required=True,
                )
            if _needs_install("gguf_q4k_direct_linear"):
                _remember_gguf_install_result(
                    "gguf_q4k_direct_linear",
                    *_ggf._install_gguf_q4k_direct_linear(
                        _rec,
                        enabled=True,
                        rows_per_block=int(os.environ.get("GGUFUSION_Q4K_ROWS_PER_BLOCK", "16")),
                        dequant_mode=os.environ.get("GGUFUSION_Q4K_DEQUANT_MODE", "half"),
                        shape_filter=_ggf._parse_q4k_direct_linear_shape_filter(os.environ.get("GGUFUSION_Q4K_SHAPE_FILTER")),
                        shape_filter_auto_promote_after_skips=(
                            None
                            if os.environ.get("GGUFUSION_Q4K_SHAPE_FILTER_AUTO_PROMOTE_AFTER_SKIPS") is None
                            else int(os.environ.get("GGUFUSION_Q4K_SHAPE_FILTER_AUTO_PROMOTE_AFTER_SKIPS", "0"))
                        ),
                        shape_filter_auto_promote_max_shapes=(
                            None
                            if os.environ.get("GGUFUSION_Q4K_SHAPE_FILTER_AUTO_PROMOTE_MAX_SHAPES") is None
                            else int(os.environ.get("GGUFUSION_Q4K_SHAPE_FILTER_AUTO_PROMOTE_MAX_SHAPES", "0"))
                        ),
                        allow_cold_build=bool(allow_direct_linear_cold_build),
                    ),
                    required=True,
                )
            if _needs_install("gguf_q5k_direct_linear"):
                _remember_gguf_install_result(
                    "gguf_q5k_direct_linear",
                    *_ggf._install_gguf_q5k_direct_linear(
                        _rec,
                        enabled=True,
                        rows_per_block=int(os.environ.get("GGUFUSION_Q5K_ROWS_PER_BLOCK", "16")),
                        shape_filter=_ggf._parse_q4k_direct_linear_shape_filter(os.environ.get("GGUFUSION_Q5K_SHAPE_FILTER")),
                        allow_cold_build=bool(allow_direct_linear_cold_build),
                    ),
                    required=True,
                )
            if _needs_install("gguf_q6k_direct_linear"):
                _remember_gguf_install_result(
                    "gguf_q6k_direct_linear",
                    *_ggf._install_gguf_q6k_direct_linear(
                        _rec,
                        enabled=True,
                        rows_per_block=int(os.environ.get("GGUFUSION_Q6K_ROWS_PER_BLOCK", "16")),
                        shape_filter=_ggf._parse_q4k_direct_linear_shape_filter(os.environ.get("GGUFUSION_Q6K_SHAPE_FILTER")),
                        allow_cold_build=bool(allow_direct_linear_cold_build),
                    ),
                    required=True,
                )
            if _needs_install("ltx_attention_fastpath"):
                _remember_gguf_install_result(
                    "ltx_attention_fastpath",
                    *_ggf._install_ltx_attention_fastpath(
                        _rec,
                        enabled=True,
                        backend=os.environ.get("GGUFUSION_LTX_ATTENTION_FASTPATH_BACKEND", "auto"),
                        sdpa_kernel=os.environ.get("GGUFUSION_LTX_ATTENTION_FASTPATH_SDPA_KERNEL", "auto"),
                        min_tokens=int(os.environ.get("GGUFUSION_LTX_ATTENTION_FASTPATH_MIN_TOKENS", "16")),
                    ),
                    required=True,
                )
            if _needs_install("ltx_execution_graph"):
                _remember_gguf_install_result(
                    "ltx_execution_graph",
                    *_ggf._install_ltx_execution_graph(
                        _rec,
                        enabled=True,
                        backend=os.environ.get("GGUFUSION_LTX_EXECUTION_GRAPH_BACKEND", "torch_compile"),
                        mode=os.environ.get("GGUFUSION_LTX_EXECUTION_GRAPH_MODE", "reduce-overhead"),
                        fullgraph=os.environ.get("GGUFUSION_LTX_EXECUTION_GRAPH_FULLGRAPH") == "1",
                        dynamic=_ggf._parse_optional_bool_flag(
                            os.environ.get("GGUFUSION_LTX_EXECUTION_GRAPH_DYNAMIC", "auto")
                        ),
                        dynamic_runtime_fallback=(
                            os.environ.get("GGUFUSION_LTX_EXECUTION_GRAPH_DYNAMIC_RUNTIME_FALLBACK", "0") == "1"
                        ),
                    ),
                    required=True,
                )
            if _needs_install("ltx_attention_sequence_parallel"):
                _remember_gguf_install_result(
                    "ltx_attention_sequence_parallel",
                    *_ggf._install_ltx_attention_sequence_parallel(
                        _rec,
                        enabled=True,
                        devices=_ggf._parse_device_csv(os.environ.get("GGUFUSION_LTX_ATTENTION_SEQUENCE_PARALLEL_DEVICES", "")),
                        min_tokens=int(os.environ.get("GGUFUSION_LTX_ATTENTION_SEQUENCE_PARALLEL_MIN_TOKENS", "16")),
                    ),
                    required=True,
                )
            if _needs_install("gguf_dequant_cache"):
                _remember_gguf_install_result(
                    "gguf_dequant_cache",
                    *_ggf._install_gguf_dequant_cache(_rec, **_gguf_dequant_cache_install_args(_ggf)),
                    required=True,
                )
            if _needs_install("gguf_patched_cast_cache"):
                _remember_gguf_install_result(
                    "gguf_patched_cast_cache",
                    *_ggf._install_gguf_patched_cast_cache(_rec, **_gguf_patched_cast_cache_install_args(_ggf)),
                    required=True,
                )
            if _needs_install("gguf_dequant_profile"):
                _remember_gguf_install_result(
                    "gguf_dequant_profile",
                    *_ggf._install_gguf_dequant_profile(
                        _rec,
                        enabled=True,
                        top_entries=int(os.environ.get("GGUFUSION_GGUF_DEQUANT_PROFILE_TOP_ENTRIES", "20")),
                    ),
                    required=True,
                )
            if _needs_install("gguf_linear_profile"):
                _remember_gguf_install_result(
                    "gguf_linear_profile",
                    *_ggf._install_gguf_linear_profile(
                        _rec,
                        enabled=True,
                        top_entries=int(os.environ.get("GGUFUSION_GGUF_LINEAR_PROFILE_TOP_ENTRIES", "20")),
                    ),
                    required=True,
                )
            if _needs_install("gguf_materialization_profile"):
                _remember_gguf_install_result(
                    "gguf_materialization_profile",
                    *_ggf._install_gguf_materialization_profile(
                        _rec,
                        enabled=True,
                        top_entries=int(os.environ.get("GGUFUSION_GGUF_MATERIALIZATION_PROFILE_TOP_ENTRIES", "20")),
                    ),
                    required=True,
                )
            if _needs_install("gguf_load_deferred_sync"):
                _remember_gguf_install_result(
                    "gguf_load_deferred_sync",
                    *_ggf._install_gguf_load_deferred_sync(
                        _rec,
                        enabled=True,
                    ),
                    required=True,
                )
            if _needs_install("gguf_async_weight_transfer"):
                _remember_gguf_install_result(
                    "gguf_async_weight_transfer",
                    *_ggf._install_gguf_async_weight_transfer(
                        _rec,
                        enabled=True,
                    ),
                    required=True,
                )
            if _needs_install("gguf_patched_lora_bypass_linear"):
                _remember_gguf_install_result(
                    "gguf_patched_lora_bypass_linear",
                    *_ggf._install_gguf_patched_lora_bypass_linear(
                        _rec,
                        enabled=True,
                        top_entries=int(os.environ.get("GGUFUSION_PATCHED_LORA_BYPASS_LINEAR_TOP_ENTRIES", "20")),
                        delta_mode=os.environ.get("GGUFUSION_PATCHED_LORA_BYPASS_DELTA_MODE", "factorized"),
                        direct_base=os.environ.get("GGUFUSION_PATCHED_LORA_BYPASS_DIRECT_BASE") == "1",
                        direct_base_rows_per_block=int(os.environ.get("GGUFUSION_PATCHED_LORA_BYPASS_DIRECT_BASE_ROWS_PER_BLOCK", "16")),
                        direct_base_dequant_mode=os.environ.get("GGUFUSION_PATCHED_LORA_BYPASS_DIRECT_BASE_DEQUANT_MODE", "half"),
                        spec_cache_max_bytes=None
                        if not os.environ.get("GGUFUSION_PATCHED_LORA_BYPASS_SPEC_CACHE_MAX_BYTES")
                        else int(os.environ.get("GGUFUSION_PATCHED_LORA_BYPASS_SPEC_CACHE_MAX_BYTES")),
                    ),
                    required=True,
                )
            _compact_gguf_pending_groups()
            if not _gguf_hook_retry_state["pending_groups"]:
                _gguf_hook_retry_state["last_success_at_ms"] = int(time.time() * 1000)

        def _maybe_install_pending_gguf_hooks(reason, *, allow_direct_linear_cold_build=None):
            if not _gguf_core_hooks_enabled() and not _gguf_profile_hooks_requested():
                return
            if _gguf_hook_retry_state["attempts"] == 0 or _gguf_hook_retry_state["pending_groups"]:
                _install_available_gguf_hooks(
                    reason,
                    allow_direct_linear_cold_build=allow_direct_linear_cold_build,
                )

        _resident_guard_controller = None

        def _install_aimdo_multi_device_init():
            state = {
                "schema": "ggufusion.aimdo_multi_device_init.v1",
                "enabled": bool(os.environ.get("GGUFUSION_AIMDO_DEVICES")),
                "requested": os.environ.get("GGUFUSION_AIMDO_DEVICES"),
                "attempts": 0,
                "success": False,
                "devices": [],
                "lib_rebind_installed": False,
                "lib_rebind_attempts": 0,
                "lib_rebind_successes": 0,
                "lib_rebound_modules": [],
                "model_vbar_guard_installed": False,
                "wrapped_control_methods": [],
                "fallbacks": {},
            }

            def _patch_aimdo_model_vbar_guard(module):
                original_reset = getattr(module, "vbars_reset_watermark_limits", None)
                if not callable(original_reset) or getattr(original_reset, "_ggufusion_aimdo_guarded", False):
                    return

                @functools.wraps(original_reset)
                def _guarded_reset(*args, __original=original_reset, **kwargs):
                    aimdo_lib = getattr(module, "lib", None)
                    aimdo_control = getattr(module, "control", None)
                    devctxs = getattr(aimdo_control, "devctxs", None) if aimdo_control is not None else None
                    if aimdo_lib is None or not devctxs:
                        state["fallbacks"]["model_vbar_reset_skipped_uninitialized"] = (
                            state["fallbacks"].get("model_vbar_reset_skipped_uninitialized", 0) + 1
                        )
                        return None
                    return __original(*args, **kwargs)

                _guarded_reset._ggufusion_aimdo_guarded = True
                setattr(module, "vbars_reset_watermark_limits", _guarded_reset)
                state["model_vbar_guard_installed"] = True

            def _rebind_aimdo_lib_modules(_aimdo_control):
                state["lib_rebind_attempts"] += 1
                if getattr(_aimdo_control, "lib", None) is None:
                    state["fallbacks"]["rebind_no_lib"] = state["fallbacks"].get("rebind_no_lib", 0) + 1
                    return False
                rebound = []
                for module_name in ("comfy_aimdo.model_vbar", "comfy_aimdo.vram_buffer", "comfy_aimdo.host_buffer"):
                    module = sys.modules.get(module_name)
                    if module is None:
                        continue
                    try:
                        importlib.reload(module)
                        rebound.append(module_name)
                    except Exception:
                        state["fallbacks"][f"rebind_reload_failed:{module_name}"] = (
                            state["fallbacks"].get(f"rebind_reload_failed:{module_name}", 0) + 1
                        )
                        if hasattr(module, "lib"):
                            try:
                                setattr(module, "lib", _aimdo_control.lib)
                                rebound.append(module_name)
                            except Exception:
                                state["fallbacks"][f"rebind_set_failed:{module_name}"] = (
                                    state["fallbacks"].get(f"rebind_set_failed:{module_name}", 0) + 1
                                )
                    if module_name == "comfy_aimdo.model_vbar":
                        try:
                            _patch_aimdo_model_vbar_guard(module)
                        except Exception:
                            state["fallbacks"]["model_vbar_guard_exception"] = (
                                state["fallbacks"].get("model_vbar_guard_exception", 0) + 1
                            )
                if rebound:
                    state["lib_rebound_modules"] = sorted(set(state["lib_rebound_modules"]) | set(rebound))
                state["lib_rebind_successes"] += 1
                return True

            def _wrap_aimdo_control(_aimdo_control):
                for method_name in ("init", "init_device", "init_devices"):
                    original = getattr(_aimdo_control, method_name, None)
                    if not callable(original) or getattr(original, "_ggufusion_aimdo_rebind_wrapped", False):
                        continue

                    @functools.wraps(original)
                    def _wrapped(*args, __original=original, **kwargs):
                        result = __original(*args, **kwargs)
                        try:
                            _rebind_aimdo_lib_modules(_aimdo_control)
                        except Exception:
                            state["fallbacks"]["rebind_exception"] = state["fallbacks"].get("rebind_exception", 0) + 1
                            logging.exception("GGUFusion aimdo lib rebind failed")
                        return result

                    _wrapped._ggufusion_aimdo_rebind_wrapped = True
                    setattr(_aimdo_control, method_name, _wrapped)
                    state["wrapped_control_methods"].append(method_name)
                state["lib_rebind_installed"] = True

            requested = state["requested"]
            try:
                import comfy_aimdo.control as _aimdo_control
                import comfy_aimdo.model_vbar as _aimdo_model_vbar

                _patch_aimdo_model_vbar_guard(_aimdo_model_vbar)

                _wrap_aimdo_control(_aimdo_control)
                _rebind_aimdo_lib_modules(_aimdo_control)

                if not state["enabled"] or not requested:
                    return state

                import comfy.memory_management as _memory_management
                import comfy.model_patcher as _model_patcher

                devices = [int(item.strip()) for item in requested.split(",") if item.strip()]
                state["devices"] = devices
                if len(devices) <= 1:
                    state["fallbacks"]["single_device_request"] = state["fallbacks"].get("single_device_request", 0) + 1
                state["attempts"] += 1
                try:
                    _aimdo_control.deinit()
                except Exception:
                    state["fallbacks"]["deinit_exception"] = state["fallbacks"].get("deinit_exception", 0) + 1
                    logging.exception("GGUFusion aimdo deinit before multi-device init failed")
                if not _aimdo_control.init():
                    state["fallbacks"]["init_failed"] = state["fallbacks"].get("init_failed", 0) + 1
                    return state
                init_devices = devices
                if os.environ.get("GGUFUSION_TEXT_ENCODER_DISABLE_DYNAMIC") == "1":
                    init_devices = devices[:1]
                    state["fallbacks"]["text_encoder_disable_dynamic_single_aimdo"] = (
                        state["fallbacks"].get("text_encoder_disable_dynamic_single_aimdo", 0) + 1
                    )
                if not _aimdo_control.init_devices(init_devices):
                    state["fallbacks"]["init_devices_failed"] = state["fallbacks"].get("init_devices_failed", 0) + 1
                    return state

                _rebind_aimdo_lib_modules(_aimdo_control)

                _model_patcher.CoreModelPatcher = _model_patcher.ModelPatcherDynamic
                _memory_management.aimdo_enabled = True
                state["success"] = True
                state["initialized_devices"] = init_devices
                logging.warning("GGUFusion aimdo device init enabled for devices: %s", init_devices)
            except Exception:
                state["fallbacks"]["exception"] = state["fallbacks"].get("exception", 0) + 1
                logging.exception("GGUFusion aimdo multi-device init failed")
            return state

        def _clone_conditioning_result(result):
            try:
                if not isinstance(result, tuple) or len(result) != 1:
                    return result
                conds = result[0]
                if not isinstance(conds, list):
                    return result
                cloned = []
                for item in conds:
                    if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[1], dict):
                        cloned.append([item[0], dict(item[1])])
                    else:
                        cloned.append(item)
                return (cloned,)
            except Exception:
                return result

        def _conditioning_tensor_identities(tensor, meta=None):
            stable_identity = getattr(tensor, "_ggufusion_stable_cache_identity", None)
            attention_identity = getattr(tensor, "_ggufusion_attention_context_cache_identity", None)
            if not isinstance(stable_identity, tuple) and isinstance(meta, dict):
                meta_stable = meta.get("_ggufusion_stable_cache_identity")
                if isinstance(meta_stable, tuple):
                    stable_identity = meta_stable
            if not isinstance(attention_identity, tuple) and isinstance(meta, dict):
                meta_attention = meta.get("_ggufusion_attention_context_cache_identity")
                if isinstance(meta_attention, tuple):
                    attention_identity = meta_attention
            return stable_identity, attention_identity

        def _apply_conditioning_tensor_identities(tensor, stable_identity, attention_identity):
            try:
                if isinstance(stable_identity, tuple):
                    setattr(tensor, "_ggufusion_stable_cache_identity", stable_identity)
                if isinstance(attention_identity, tuple):
                    setattr(tensor, "_ggufusion_attention_context_cache_identity", attention_identity)
                elif isinstance(stable_identity, tuple):
                    setattr(tensor, "_ggufusion_attention_context_cache_identity", ("stable", stable_identity))
            except Exception:
                pass
            return tensor

        def _annotate_conditioning_result(result, stable_identity):
            try:
                if not isinstance(stable_identity, tuple) or not isinstance(result, tuple) or len(result) != 1:
                    return result
                conds = result[0]
                if not isinstance(conds, list):
                    return result
                structured_indices = [
                    index
                    for index, item in enumerate(conds)
                    if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[1], dict)
                ]
                multi_entry = len(structured_indices) > 1
                annotated = []
                for index, item in enumerate(conds):
                    if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[1], dict):
                        entry_identity = stable_identity + (int(index),) if multi_entry else stable_identity
                        tensor = _apply_conditioning_tensor_identities(item[0], entry_identity, ("stable", entry_identity))
                        meta = dict(item[1])
                        meta["_ggufusion_stable_cache_identity"] = entry_identity
                        meta["_ggufusion_attention_context_cache_identity"] = ("stable", entry_identity)
                        annotated.append([tensor, meta])
                    else:
                        annotated.append(item)
                return (annotated,)
            except Exception:
                logging.exception("GGUFusion conditioning identity annotate failed")
                return result

        def _move_conditioning_result(result, target_device):
            try:
                if not target_device or not isinstance(result, tuple) or len(result) != 1:
                    return result
                conds = result[0]
                if not isinstance(conds, list):
                    return result
                moved = []
                changed = False
                for item in conds:
                    if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[1], dict):
                        tensor = item[0]
                        meta = dict(item[1])
                        tensor_stable_identity, tensor_attention_identity = _conditioning_tensor_identities(tensor, meta)
                        if hasattr(tensor, "to") and str(getattr(tensor, "device", "")) != str(target_device):
                            tensor = tensor.to(target_device)
                            tensor = _apply_conditioning_tensor_identities(
                                tensor,
                                tensor_stable_identity,
                                tensor_attention_identity,
                            )
                            changed = True
                        for key, value in list(meta.items()):
                            if hasattr(value, "to") and str(getattr(value, "device", "")) != str(target_device):
                                moved_value = value.to(target_device)
                                if key in {
                                    "_ggufusion_stable_cache_identity",
                                    "_ggufusion_attention_context_cache_identity",
                                }:
                                    meta[key] = value
                                else:
                                    value_stable_identity, value_attention_identity = _conditioning_tensor_identities(value)
                                    meta[key] = _apply_conditioning_tensor_identities(
                                        moved_value,
                                        value_stable_identity,
                                        value_attention_identity,
                                    )
                                changed = True
                            elif isinstance(value, list):
                                new_values = []
                                value_changed = False
                                for sub_value in value:
                                    if hasattr(sub_value, "to") and str(getattr(sub_value, "device", "")) != str(target_device):
                                        moved_sub_value = sub_value.to(target_device)
                                        sub_stable_identity, sub_attention_identity = _conditioning_tensor_identities(sub_value)
                                        new_values.append(
                                            _apply_conditioning_tensor_identities(
                                                moved_sub_value,
                                                sub_stable_identity,
                                                sub_attention_identity,
                                            )
                                        )
                                        value_changed = True
                                    else:
                                        new_values.append(sub_value)
                                if value_changed:
                                    meta[key] = new_values
                                    changed = True
                        moved.append([tensor, meta])
                    else:
                        moved.append(item)
                return (moved,) if changed else result
            except Exception:
                logging.exception("GGUFusion conditioning device move failed")
                return result

        def _stable_clip_cache_key(clip, text):
            tokenizer = getattr(clip, "tokenizer", None)
            cond_stage_model = getattr(clip, "cond_stage_model", None)
            patcher = getattr(clip, "patcher", None)
            model_options = getattr(patcher, "model_options", None)
            return (
                type(clip).__module__,
                type(clip).__qualname__,
                type(tokenizer).__module__,
                type(tokenizer).__qualname__,
                id(tokenizer),
                type(cond_stage_model).__module__,
                type(cond_stage_model).__qualname__,
                id(cond_stage_model),
                repr(getattr(clip, "layer_idx", None)),
                repr(sorted((getattr(clip, "tokenizer_options", {}) or {}).items())),
                repr(model_options),
                id(getattr(clip, "apply_hooks_to_conds", None)),
                str(text),
            )

        def gguf_clip_release_excluded_models(clip):
            patcher = getattr(clip, "patcher", None)
            if patcher is None:
                return []
            return [patcher]

        def _is_cuda_oom_exception(exc):
            try:
                text = repr(exc).lower()
                return "outofmemoryerror" in text or "out of memory" in text or "cuda" in text and "memory" in text
            except Exception:
                return False

        def _install_clip_text_encode_cache():
            state = {
                "schema": "ggufusion.clip_text_encode_cache.v1",
                "enabled": os.environ.get("GGUFUSION_CLIP_ENCODE_CACHE") == "1",
                "hits": 0,
                "misses": 0,
                "stores": 0,
                "conditioning_moves": 0,
                "device_context_switches": 0,
                "fallbacks": {},
                "entries": 0,
                "key_mode": "stable_clip_components",
            }
            if not state["enabled"]:
                return None, state
            try:
                import nodes as _nodes

                _cls = getattr(_nodes, "CLIPTextEncode", None)
                _original_encode = getattr(_cls, "encode", None) if _cls is not None else None
                if _original_encode is None or getattr(_original_encode, "_ggufusion_clip_cached", False):
                    state["fallbacks"]["already_wrapped_or_missing"] = state["fallbacks"].get("already_wrapped_or_missing", 0) + 1
                    return None, state
                _cache = {}

                def _fallback(reason):
                    state["fallbacks"][reason] = state["fallbacks"].get(reason, 0) + 1

                def _encode_with_clip_device(self, clip, text):
                    clip_device = None
                    try:
                        clip_device = getattr(getattr(clip, "patcher", None), "load_device", None)
                    except Exception:
                        clip_device = None
                    if clip_device is not None and getattr(clip_device, "type", None) == "cuda":
                        import torch as _torch
                        state["device_context_switches"] += 1
                        with _torch.cuda.device(clip_device):
                            return _original_encode(self, clip, text)
                    return _original_encode(self, clip, text)

                @functools.wraps(_original_encode)
                def _cached_encode(self, clip, text):
                    try:
                        forced_hooks = getattr(getattr(clip, "patcher", None), "forced_hooks", None)
                        if forced_hooks is not None or getattr(clip, "use_clip_schedule", False):
                            _fallback("scheduled_or_hooked_clip")
                            return _encode_with_clip_device(self, clip, text)
                        key = _stable_clip_cache_key(clip, text)
                        cached = _cache.get(key)
                        if cached is not None:
                            state["hits"] += 1
                            return _clone_conditioning_result(cached)
                        state["misses"] += 1
                        excluded_models = gguf_clip_release_excluded_models(clip)
                        if _resident_guard_controller is not None and os.environ.get("GGUFUSION_SKIP_RESIDENT_RELEASE_FOR_CLIP") != "1":
                            try:
                                _resident_guard_controller.get("release_for_clip", lambda **_kwargs: None)(
                                    exclude_models=excluded_models
                                )
                            except Exception:
                                _fallback("resident_release_exception")
                                logging.exception("GGUFusion resident GGUF release before CLIP encode failed")
                        try:
                            result = _encode_with_clip_device(self, clip, text)
                        except Exception as exc:
                            if _resident_guard_controller is None or not _is_cuda_oom_exception(exc):
                                raise
                            _fallback("resident_retry_after_oom")
                            try:
                                _resident_guard_controller.get("release_for_clip_oom", lambda **_kwargs: None)(
                                    exclude_models=excluded_models
                                )
                            except Exception:
                                _fallback("resident_oom_release_exception")
                                logging.exception("GGUFusion resident GGUF full release after CLIP OOM failed")
                                raise
                            result = _encode_with_clip_device(self, clip, text)
                        result = _annotate_conditioning_result(result, ("clip_text_encode",) + tuple(key))
                        output_device = os.environ.get("GGUFUSION_CONDITIONING_OUTPUT_DEVICE")
                        if output_device:
                            moved = _move_conditioning_result(result, output_device)
                            if moved is not result:
                                state["conditioning_moves"] += 1
                            result = moved
                        result = _annotate_conditioning_result(result, ("clip_text_encode",) + tuple(key))
                        _cache[key] = _clone_conditioning_result(result)
                        state["stores"] += 1
                        state["entries"] = len(_cache)
                        return _clone_conditioning_result(result)
                    except Exception:
                        _fallback("exception")
                        logging.exception("GGUFusion CLIPTextEncode cache fallback")
                        return _encode_with_clip_device(self, clip, text)

                _cached_encode._ggufusion_clip_cached = True
                _cls.encode = _cached_encode

                def _restore():
                    _cls.encode = _original_encode

                return _restore, state
            except Exception:
                state["fallbacks"]["install_exception"] = state["fallbacks"].get("install_exception", 0) + 1
                logging.exception("GGUFusion CLIPTextEncode cache install failed")
                return None, state

        def _install_unet_loader_cache():
            state = {
                "schema": "ggufusion.unet_loader_cache.v1",
                "enabled": os.environ.get("GGUFUSION_UNET_LOADER_CACHE") == "1",
                "hits": 0,
                "misses": 0,
                "stores": 0,
                "fallbacks": {},
                "entries": 0,
            }
            if not state["enabled"]:
                return None, state
            try:
                _cls = None
                _source = None
                for _module_name, _module in list(sys.modules.items()):
                    if not _module_name.endswith(".nodes") and _module_name != "nodes":
                        continue
                    _mappings = getattr(_module, "NODE_CLASS_MAPPINGS", None)
                    if not isinstance(_mappings, dict):
                        continue
                    _candidate = _mappings.get("UnetLoaderGGUFAdvanced") or _mappings.get("UnetLoaderGGUF")
                    if _candidate is not None:
                        _cls = _candidate
                        _source = _module_name
                        break
                if _cls is None:
                    try:
                        from custom_nodes.ComfyUI_GGUF import nodes as _gguf_nodes  # type: ignore
                    except Exception:
                        _gguf_nodes = None
                    _mappings = getattr(_gguf_nodes, "NODE_CLASS_MAPPINGS", {}) if _gguf_nodes is not None else {}
                    _cls = _mappings.get("UnetLoaderGGUFAdvanced") or _mappings.get("UnetLoaderGGUF")
                    _source = "custom_nodes.ComfyUI_GGUF.nodes"
                _original_load_unet = getattr(_cls, "load_unet", None) if _cls is not None else None
                if _original_load_unet is None or getattr(_original_load_unet, "_ggufusion_unet_cached", False):
                    state["fallbacks"]["already_wrapped_or_missing"] = state["fallbacks"].get("already_wrapped_or_missing", 0) + 1
                    return None, state
                state["source_module"] = _source
                state["class_name"] = getattr(_cls, "__name__", repr(_cls))
                _cache = {}

                @functools.wraps(_original_load_unet)
                def _cached_load_unet(self, unet_name, dequant_dtype=None, patch_dtype=None, patch_on_device=None):
                    try:
                        key = (str(unet_name), str(dequant_dtype), str(patch_dtype), bool(patch_on_device))
                        cached = _cache.get(key)
                        if cached is not None:
                            state["hits"] += 1
                            return cached
                        state["misses"] += 1
                        result = _original_load_unet(self, unet_name, dequant_dtype, patch_dtype, patch_on_device)
                        _cache[key] = result
                        state["stores"] += 1
                        state["entries"] = len(_cache)
                        return result
                    except Exception:
                        state["fallbacks"]["exception"] = state["fallbacks"].get("exception", 0) + 1
                        logging.exception("GGUFusion UnetLoaderGGUF cache fallback")
                        return _original_load_unet(self, unet_name, dequant_dtype, patch_dtype, patch_on_device)

                _cached_load_unet._ggufusion_unet_cached = True
                _cls.load_unet = _cached_load_unet

                def _restore():
                    _cls.load_unet = _original_load_unet

                return _restore, state
            except Exception:
                state["fallbacks"]["install_exception"] = state["fallbacks"].get("install_exception", 0) + 1
                logging.exception("GGUFusion UnetLoaderGGUF cache install failed")
                return None, state

        def _install_ltxav_text_encoder_device_override():
            state = {
                "schema": "ggufusion.text_encoder_device_override.v2",
                "enabled": bool(os.environ.get("GGUFUSION_TEXT_ENCODER_DEVICE")),
                "target": os.environ.get("GGUFUSION_TEXT_ENCODER_DEVICE"),
                "calls": 0,
                "overrides": 0,
                "load_clip_calls": 0,
                "load_clip_overrides": 0,
                "clip_type_overrides": {},
                "fallbacks": {},
            }
            target = state["target"]
            if not state["enabled"] or not target:
                return None, state
            try:
                import torch as _torch
                import comfy.sd as _comfy_sd
                restores = []
                force_text_device = os.environ.get("GGUFUSION_FORCE_TEXT_ENCODER_DEVICE") == "1"
                forced_clip_types = {
                    item.strip().lower()
                    for item in os.environ.get("GGUFUSION_TEXT_ENCODER_CLIP_TYPES", "").split(",")
                    if item.strip()
                }

                def _clip_type_name(clip_type):
                    name = getattr(clip_type, "name", None)
                    if name:
                        return str(name).lower()
                    return str(clip_type).split(".")[-1].lower()

                def _should_override_clip_type(clip_type):
                    name = _clip_type_name(clip_type)
                    if force_text_device and not forced_clip_types:
                        return True
                    return name in forced_clip_types

                _original_load_clip = getattr(_comfy_sd, "load_clip", None)
                if _original_load_clip is not None and not getattr(_original_load_clip, "_ggufusion_text_device_override", False):
                    @functools.wraps(_original_load_clip)
                    def _load_clip_override(ckpt_paths, embedding_directory=None, clip_type=_comfy_sd.CLIPType.STABLE_DIFFUSION, model_options={}, disable_dynamic=False):
                        try:
                            state["load_clip_calls"] += 1
                            if not _should_override_clip_type(clip_type):
                                return _original_load_clip(ckpt_paths, embedding_directory, clip_type, model_options, disable_dynamic)
                            options = dict(model_options or {})
                            torch_device = _torch.device(target)
                            options["load_device"] = torch_device
                            options["offload_device"] = torch_device
                            state["load_clip_overrides"] += 1
                            clip_type_name = _clip_type_name(clip_type)
                            state["clip_type_overrides"][clip_type_name] = state["clip_type_overrides"].get(clip_type_name, 0) + 1
                            force_non_dynamic = os.environ.get("GGUFUSION_TEXT_ENCODER_DISABLE_DYNAMIC") == "1"
                            if force_non_dynamic:
                                state["fallbacks"]["disable_dynamic_text_encoder"] = state["fallbacks"].get("disable_dynamic_text_encoder", 0) + 1
                            return _original_load_clip(ckpt_paths, embedding_directory, clip_type, options, disable_dynamic or force_non_dynamic)
                        except Exception:
                            state["fallbacks"]["load_clip_override_exception"] = state["fallbacks"].get("load_clip_override_exception", 0) + 1
                            logging.exception("GGUFusion comfy.sd.load_clip text-device override failed")
                        return _original_load_clip(ckpt_paths, embedding_directory, clip_type, model_options, disable_dynamic)

                    _load_clip_override._ggufusion_text_device_override = True
                    _comfy_sd.load_clip = _load_clip_override
                    restores.append(lambda: setattr(_comfy_sd, "load_clip", _original_load_clip))

                try:
                    import comfy_extras.nodes_lt_audio as _lt_audio
                except Exception:
                    _lt_audio = None
                _cls = getattr(_lt_audio, "LTXAVTextEncoderLoader", None) if _lt_audio is not None else None
                _original_execute = getattr(_cls, "execute", None) if _cls is not None else None
                if _original_execute is None or getattr(_original_execute, "_ggufusion_text_device_override", False):
                    state["fallbacks"]["already_wrapped_or_missing"] = state["fallbacks"].get("already_wrapped_or_missing", 0) + 1
                    return (lambda: [restore() for restore in restores]) if restores else None, state

                @functools.wraps(_original_execute)
                def _execute_override(cls, text_encoder, ckpt_name, device="default"):
                    state["calls"] += 1
                    if os.environ.get("GGUFUSION_FORCE_TEXT_ENCODER_DEVICE") == "1":
                        try:
                            clip_type = _lt_audio.comfy.sd.CLIPType.LTXV
                            clip_path1 = _lt_audio.folder_paths.get_full_path_or_raise("text_encoders", text_encoder)
                            clip_path2 = _lt_audio.folder_paths.get_full_path_or_raise("checkpoints", ckpt_name)
                            torch_device = _torch.device(target)
                            model_options = {
                                "load_device": torch_device,
                                "offload_device": torch_device,
                            }
                            clip = _lt_audio.comfy.sd.load_clip(
                                ckpt_paths=[clip_path1, clip_path2],
                                embedding_directory=_lt_audio.folder_paths.get_folder_paths("embeddings"),
                                clip_type=clip_type,
                                model_options=model_options,
                            )
                            state["overrides"] += 1
                            return _lt_audio.io.NodeOutput(clip)
                        except Exception:
                            state["fallbacks"]["override_exception"] = state["fallbacks"].get("override_exception", 0) + 1
                            logging.exception("GGUFusion LTXAV text encoder device override failed")
                    return _original_execute(text_encoder, ckpt_name, device)

                _execute_override._ggufusion_text_device_override = True
                _cls.execute = classmethod(_execute_override)

                def _restore():
                    _cls.execute = _original_execute
                    for restore in restores:
                        restore()

                return _restore, state
            except Exception:
                state["fallbacks"]["install_exception"] = state["fallbacks"].get("install_exception", 0) + 1
                logging.exception("GGUFusion LTXAV text encoder device override install failed")
                return None, state

        def _install_vae_device_override():
            state = {
                "schema": "ggufusion.vae_device_override.v1",
                "enabled": bool(os.environ.get("GGUFUSION_VAE_DEVICE")),
                "target": os.environ.get("GGUFUSION_VAE_DEVICE"),
                "calls": 0,
                "overrides": 0,
                "explicit_device_bypass": 0,
                "fallbacks": {},
            }
            target = state["target"]
            if not state["enabled"] or not target:
                return None, state
            try:
                import torch as _torch
                import comfy.sd as _comfy_sd

                _original_init = getattr(_comfy_sd.VAE, "__init__", None)
                if _original_init is None or getattr(_original_init, "_ggufusion_vae_device_override", False):
                    state["fallbacks"]["already_wrapped_or_missing"] = state["fallbacks"].get("already_wrapped_or_missing", 0) + 1
                    return None, state

                @functools.wraps(_original_init)
                def _init_override(self, sd=None, device=None, config=None, dtype=None, metadata=None):
                    state["calls"] += 1
                    selected_device = device
                    if selected_device is None:
                        try:
                            selected_device = _torch.device(target)
                            state["overrides"] += 1
                        except Exception:
                            state["fallbacks"]["device_parse_exception"] = state["fallbacks"].get("device_parse_exception", 0) + 1
                            logging.exception("GGUFusion VAE device override parse failed")
                            selected_device = device
                    else:
                        state["explicit_device_bypass"] += 1
                    return _original_init(self, sd=sd, device=selected_device, config=config, dtype=dtype, metadata=metadata)

                _init_override._ggufusion_vae_device_override = True
                _comfy_sd.VAE.__init__ = _init_override

                def _restore():
                    _comfy_sd.VAE.__init__ = _original_init

                return _restore, state
            except Exception:
                state["fallbacks"]["install_exception"] = state["fallbacks"].get("install_exception", 0) + 1
                logging.exception("GGUFusion VAE device override install failed")
                return None, state

        def _install_unet_dtype_override():
            state = {
                "schema": "ggufusion.unet_dtype_override.v1",
                "enabled": bool(os.environ.get("GGUFUSION_FORCE_UNET_DTYPE")),
                "target": os.environ.get("GGUFUSION_FORCE_UNET_DTYPE"),
                "calls": 0,
                "overrides": 0,
                "fallbacks": {},
                "last": [],
            }
            target = state["target"]
            if not state["enabled"] or not target:
                return None, state
            try:
                import torch as _torch
                import comfy.sd as _comfy_sd

                dtype = getattr(_torch, str(target), None)
                if dtype is None:
                    state["fallbacks"]["unknown_dtype"] = state["fallbacks"].get("unknown_dtype", 0) + 1
                    return None, state

                _original_load_diffusion = getattr(_comfy_sd, "load_diffusion_model_state_dict", None)
                if _original_load_diffusion is None or getattr(_original_load_diffusion, "_ggufusion_unet_dtype_override", False):
                    state["fallbacks"]["already_wrapped_or_missing"] = state["fallbacks"].get("already_wrapped_or_missing", 0) + 1
                    return None, state

                @functools.wraps(_original_load_diffusion)
                def _load_diffusion_dtype_override(sd, model_options={}, *args, **kwargs):
                    state["calls"] += 1
                    options = dict(model_options or {})
                    previous = options.get("dtype", options.get("weight_dtype"))
                    options["dtype"] = dtype
                    state["overrides"] += 1
                    state["last"].append({"target": str(dtype), "previous": str(previous)})
                    if len(state["last"]) > 16:
                        del state["last"][:-16]
                    return _original_load_diffusion(sd, model_options=options, *args, **kwargs)

                _load_diffusion_dtype_override._ggufusion_unet_dtype_override = True
                _comfy_sd.load_diffusion_model_state_dict = _load_diffusion_dtype_override

                def _restore():
                    _comfy_sd.load_diffusion_model_state_dict = _original_load_diffusion

                return _restore, state
            except Exception:
                state["fallbacks"]["install_exception"] = state["fallbacks"].get("install_exception", 0) + 1
                logging.exception("GGUFusion UNet dtype override install failed")
                return None, state

        def _install_resident_gguf_guard():
            state = {
                "schema": "ggufusion.resident_gguf_guard.v2",
                "enabled": os.environ.get("GGUFUSION_RESIDENT_GGUF_GUARD") == "1",
                "protected_unload_calls": 0,
                "protected_clone_detaches": 0,
                "allowed_unloads": 0,
                "clip_releases": 0,
                "clip_release_unloaded": 0,
                "clip_release_partial": 0,
                "clip_release_skipped": 0,
                "clip_oom_releases": 0,
                "clip_release_target_free_mib": float(os.environ.get("GGUFUSION_RESIDENT_CLIP_TARGET_FREE_MIB", "1536")),
                "clip_release_mode": os.environ.get("GGUFUSION_RESIDENT_CLIP_RELEASE_MODE", "oom-only"),
                "clip_release_max_models_per_call": max(
                    0, int(os.environ.get("GGUFUSION_RESIDENT_CLIP_RELEASE_MAX_MODELS_PER_CALL", "0") or "0")
                ),
                "clip_release_cooldown_ms": max(0, int(os.environ.get("GGUFUSION_RESIDENT_CLIP_RELEASE_COOLDOWN_MS", "0") or "0")),
                "max_protected_models": int(os.environ.get("GGUFUSION_RESIDENT_GGUF_MAX_PROTECTED_MODELS", "0") or "0"),
                "clip_release_calls_total": 0,
                "clip_release_calls_executed": 0,
                "clip_release_calls_skipped_cooldown": 0,
                "clip_release_calls_skipped_no_gguf_loaded": 0,
                "clip_release_calls_noop": 0,
                "clip_release_scanned_models_total": 0,
                "clip_release_actioned_models_total": 0,
                "clip_release_last_called_at_ms": 0,
                "clip_release_last_elapsed_ms": 0.0,
                "clip_release_last_reason": "",
                "clip_release_last_target_free": None,
                "clip_release_last_effective_free_before": None,
                "clip_release_last_effective_free_after": None,
                "clip_release_last_scanned_models": 0,
                "clip_release_last_actioned_models": 0,
                "clip_release_last_total_loaded_models": 0,
                "clip_release_last_loaded_model_classes": [],
                "protected_model_ids": [],
                "cap_unprotected_models": 0,
                "allowed_unloads_by_cap": 0,
                "protect_enabled": True,
                "fallbacks": {},
                "last": [],
            }
            if not state["enabled"]:
                return [], state, None
            restores = []
            _protected_model_ids = set()

            def _remember(kind, detail):
                entry = {"kind": kind}
                entry.update(detail)
                state["last"].append(entry)
                if len(state["last"]) > 64:
                    del state["last"][:-64]

            def _is_gguf_model(model):
                try:
                    if model is None:
                        return False
                    if type(model).__name__ == "GGUFModelPatcher":
                        return True
                    inner = getattr(model, "model", None)
                    if inner is not None and "LTXAV" in type(inner).__name__ and type(model).__name__.startswith("GGUF"):
                        return True
                except Exception:
                    return False
                return False

            def _as_model_list(models):
                if isinstance(models, (list, tuple)):
                    return list(models)
                return [models]

            def _unique_models(models):
                seen = set()
                unique = []
                for model in models:
                    ident = id(model)
                    if ident in seen:
                        continue
                    seen.add(ident)
                    unique.append(model)
                return unique

            def _select_protected_models(requested_models, current_loaded):
                cap = int(state.get("max_protected_models") or 0)
                requested_gguf = _unique_models([model for model in requested_models if _is_gguf_model(model)])
                existing_gguf = _unique_models(
                    [
                        getattr(loaded, "model", None)
                        for loaded in current_loaded
                        if _is_gguf_model(getattr(loaded, "model", None))
                    ]
                )
                if cap <= 0:
                    return _unique_models(requested_gguf + existing_gguf), []
                selected = requested_gguf[-cap:]
                remaining = max(0, cap - len(selected))
                if remaining:
                    selected = _unique_models(selected + list(reversed(existing_gguf))[:remaining])
                selected_ids = {id(model) for model in selected}
                unprotected = [model for model in existing_gguf if id(model) not in selected_ids]
                return selected, unprotected

            def _release_for_clip(force_full=False, exclude_models=None):
                _started = time.perf_counter()
                _call_ts_ms = int(time.time() * 1000)
                try:
                    import torch as _torch
                    import comfy.model_management as _model_management

                    def _loaded_size_bytes(model):
                        try:
                            size = model.loaded_size() if hasattr(model, "loaded_size") else None
                        except Exception:
                            return 0
                        return int(size or 0)

                    def _effective_free_bytes(device):
                        free_mem = 0
                        cuda_free_mem = None
                        try:
                            if device is not None and hasattr(_torch, "cuda"):
                                with _torch.cuda.device(device):
                                    cuda_free_mem = int(_torch.cuda.mem_get_info()[0])
                        except Exception:
                            cuda_free_mem = None
                        try:
                            free_mem = _model_management.get_free_memory(device) if device is not None else 0
                        except Exception:
                            free_mem = 0
                        effective_free = cuda_free_mem if cuda_free_mem is not None else int(free_mem)
                        return int(effective_free), int(free_mem), cuda_free_mem

                    released = 0
                    partial = 0
                    skipped = 0
                    scanned_models = 0
                    actioned_models = 0
                    effective_free_before = None
                    effective_free_after = None

                    state["clip_release_calls_total"] += 1
                    state["clip_release_last_reason"] = "clip_oom_retry" if force_full else "clip_miss"
                    cooldown_ms = max(0, int(state.get("clip_release_cooldown_ms") or 0))
                    last_called_at_ms = int(state.get("clip_release_last_called_at_ms") or 0)
                    release_mode = str(state.get("clip_release_mode", "oom-only"))
                    if not force_full and release_mode == "oom-only":
                        state["clip_release_calls_noop"] += 1
                        _remember(
                            "clip_release_skip_mode",
                            {
                                "mode": release_mode,
                                "reason": "clip_miss_oom_only",
                            },
                        )
                        return
                    if not force_full and cooldown_ms > 0 and last_called_at_ms > 0:
                        since_last_ms = _call_ts_ms - last_called_at_ms
                        if since_last_ms >= 0 and since_last_ms < cooldown_ms:
                            state["clip_release_calls_skipped_cooldown"] += 1
                            _remember(
                                "clip_release_cooldown_skip",
                                {
                                    "cooldown_ms": cooldown_ms,
                                    "since_last_ms": since_last_ms,
                                    "remaining_ms": cooldown_ms - since_last_ms,
                                },
                            )
                            return

                    current_loaded = list(getattr(_model_management, "current_loaded_models", []))
                    excluded_models = _unique_models(
                        [model for model in _as_model_list(exclude_models) if _is_gguf_model(model)]
                    )
                    excluded_model_ids = {id(model) for model in excluded_models}
                    loaded_model_classes = []
                    for loaded in current_loaded:
                        model = getattr(loaded, "model", None)
                        if model is None:
                            continue
                        model_name = type(model).__name__
                        inner = getattr(model, "model", None)
                        if inner is not None:
                            model_name = f"{model_name}->{type(inner).__name__}"
                        loaded_model_classes.append(model_name)
                    state["clip_release_last_total_loaded_models"] = len(current_loaded)
                    state["clip_release_last_loaded_model_classes"] = loaded_model_classes[:16]

                    gguf_loaded = [
                        loaded
                        for loaded in current_loaded
                        if _is_gguf_model(getattr(loaded, "model", None))
                        and id(getattr(loaded, "model", None)) not in excluded_model_ids
                    ]
                    if not gguf_loaded:
                        state["clip_release_calls_skipped_no_gguf_loaded"] += 1
                        state["clip_release_calls_noop"] += 1
                        state["clip_release_last_reason"] = "clip_miss_no_gguf_loaded"
                        state["clip_release_last_scanned_models"] = 0
                        state["clip_release_last_actioned_models"] = 0
                        state["clip_release_last_effective_free_before"] = None
                        state["clip_release_last_effective_free_after"] = None
                        _remember(
                            "clip_release_skip_no_gguf_loaded",
                            {
                                "reason": "no_gguf_loaded_at_release_point",
                                "loaded_model_classes": loaded_model_classes[:8],
                                "loaded_model_count": len(current_loaded),
                                "excluded_model_count": len(excluded_models),
                            },
                        )
                        return

                    state["protect_enabled"] = False
                    state["clip_releases"] += 1
                    state["clip_release_calls_executed"] += 1
                    state["clip_release_last_called_at_ms"] = _call_ts_ms
                    if force_full:
                        state["clip_oom_releases"] += 1
                    target_free = max(0, int(float(state.get("clip_release_target_free_mib", 1024)) * 1024 * 1024))
                    state["clip_release_last_target_free"] = target_free
                    max_models_per_call = max(0, int(state.get("clip_release_max_models_per_call") or 0))
                    if max_models_per_call > 0 and len(gguf_loaded) > max_models_per_call:
                        gguf_loaded = sorted(
                            gguf_loaded,
                            key=lambda loaded: _loaded_size_bytes(getattr(loaded, "model", None)),
                            reverse=True,
                        )[:max_models_per_call]
                        _remember(
                            "clip_release_model_cap",
                            {
                                "total_gguf_models": len([loaded for loaded in current_loaded if _is_gguf_model(getattr(loaded, "model", None))]),
                                "scanned_models": len(gguf_loaded),
                                "max_models_per_call": max_models_per_call,
                            },
                        )
                    scanned_models = len(gguf_loaded)
                    state["clip_release_scanned_models_total"] += scanned_models
                    observe_device = None
                    if gguf_loaded:
                        observe_device = getattr(gguf_loaded[0], "device", None) or getattr(getattr(gguf_loaded[0], "model", None), "load_device", None)
                        effective_free_before, _free_before, _cuda_before = _effective_free_bytes(observe_device)
                    for loaded in gguf_loaded:
                        model = getattr(loaded, "model", None)
                        before = _loaded_size_bytes(model)
                        if before and before > 0:
                            try:
                                device = getattr(loaded, "device", None) or getattr(model, "load_device", None)
                                effective_free, free_mem, cuda_free_mem = _effective_free_bytes(device)
                                if effective_free_before is None:
                                    effective_free_before = effective_free
                                if force_full or release_mode == "full":
                                    memory_to_free = 1e32
                                else:
                                    memory_to_free = max(0, target_free - effective_free)
                                if memory_to_free != 1e32 and before is not None and before <= memory_to_free:
                                    memory_to_free = max(0, before - (256 * 1024 * 1024))
                                if memory_to_free <= 0:
                                    skipped += 1
                                    _remember(
                                        "clip_release_skip",
                                        {
                                            "model_id": id(model),
                                            "loaded_size": before,
                                            "free_memory": int(free_mem),
                                            "cuda_free_memory": cuda_free_mem,
                                            "target_free": target_free,
                                        },
                                    )
                                    continue
                                actioned_models += 1
                                if loaded.model_unload(memory_to_free):
                                    try:
                                        _model_management.current_loaded_models.remove(loaded)
                                    except ValueError:
                                        pass
                                    released += 1
                                    kind = "clip_release_full_oom" if force_full else "clip_release_full"
                                else:
                                    partial += 1
                                    kind = "clip_release_partial"
                                _remember(
                                    kind,
                                    {
                                        "model_id": id(model),
                                        "loaded_size": before,
                                        "memory_to_free": int(memory_to_free),
                                        "free_memory_before": int(free_mem),
                                        "cuda_free_memory_before": cuda_free_mem,
                                        "loaded_size_after": model.loaded_size() if hasattr(model, "loaded_size") else None,
                                    },
                                )
                            except Exception as exc:
                                state["fallbacks"]["clip_release_unload_exception"] = state["fallbacks"].get("clip_release_unload_exception", 0) + 1
                                _remember("clip_release_error", {"model_id": id(model), "error": repr(exc)})
                    if observe_device is not None:
                        effective_free_after, _free_after, _cuda_after = _effective_free_bytes(observe_device)
                    state["clip_release_actioned_models_total"] += actioned_models
                    state["clip_release_last_scanned_models"] = scanned_models
                    state["clip_release_last_actioned_models"] = actioned_models
                    state["clip_release_last_effective_free_before"] = effective_free_before
                    state["clip_release_last_effective_free_after"] = effective_free_after
                    state["clip_release_unloaded"] += released
                    state["clip_release_partial"] += partial
                    state["clip_release_skipped"] += skipped
                    if actioned_models == 0:
                        state["clip_release_calls_noop"] += 1
                        _remember(
                            "clip_release_noop",
                            {
                                "reason": "no_actionable_model",
                                "scanned_models": scanned_models,
                                "released": released,
                                "partial": partial,
                                "skipped": skipped,
                                "effective_free_before": effective_free_before,
                                "effective_free_after": effective_free_after,
                                "target_free": target_free,
                            },
                        )
                    elif released == 0 and partial == 0:
                        state["clip_release_calls_noop"] += 1
                        _remember(
                            "clip_release_noop",
                            {
                                "reason": "no_effective_unload",
                                "scanned_models": scanned_models,
                                "actioned_models": actioned_models,
                                "released": released,
                                "partial": partial,
                                "skipped": skipped,
                                "effective_free_before": effective_free_before,
                                "effective_free_after": effective_free_after,
                                "target_free": target_free,
                            },
                        )
                    try:
                        _model_management.soft_empty_cache()
                    except Exception:
                        pass
                    try:
                        if hasattr(_torch, "cuda"):
                            _torch.cuda.empty_cache()
                    except Exception:
                        pass
                except Exception:
                    state["fallbacks"]["clip_release_exception"] = state["fallbacks"].get("clip_release_exception", 0) + 1
                    logging.exception("GGUFusion resident GGUF clip release failed")
                finally:
                    state["clip_release_last_elapsed_ms"] = (time.perf_counter() - _started) * 1000.0
                    state["protect_enabled"] = True

            try:
                import comfy.model_management as _model_management
                _loaded_cls = getattr(_model_management, "LoadedModel", None)
                _original_model_unload = getattr(_loaded_cls, "model_unload", None) if _loaded_cls is not None else None
                if _original_model_unload is not None and not getattr(_original_model_unload, "_ggufusion_resident_guarded", False):
                    @functools.wraps(_original_model_unload)
                    def _guarded_model_unload(self, memory_to_free=None, unpatch_weights=True):
                        try:
                            model = getattr(self, "model", None)
                            if state.get("protect_enabled", True) and _is_gguf_model(model):
                                if int(state.get("max_protected_models") or 0) > 0 and id(model) not in _protected_model_ids:
                                    state["allowed_unloads_by_cap"] += 1
                                    _remember(
                                        "model_unload_allowed_by_cap",
                                        {
                                            "model_id": id(model),
                                            "memory_to_free": memory_to_free if isinstance(memory_to_free, (int, float)) else repr(memory_to_free),
                                            "unpatch_weights": bool(unpatch_weights),
                                        },
                                    )
                                    return _original_model_unload(self, memory_to_free, unpatch_weights)
                                loaded_size = model.loaded_size() if hasattr(model, "loaded_size") else None
                                state["protected_unload_calls"] += 1
                                _remember(
                                    "model_unload_skip",
                                    {
                                        "model_id": id(model),
                                        "loaded_size": loaded_size,
                                        "memory_to_free": memory_to_free if isinstance(memory_to_free, (int, float)) else repr(memory_to_free),
                                        "unpatch_weights": bool(unpatch_weights),
                                    },
                                )
                                return False
                            state["allowed_unloads"] += 1
                        except Exception:
                            state["fallbacks"]["model_unload_exception"] = state["fallbacks"].get("model_unload_exception", 0) + 1
                        return _original_model_unload(self, memory_to_free, unpatch_weights)

                    _guarded_model_unload._ggufusion_resident_guarded = True
                    _loaded_cls.model_unload = _guarded_model_unload
                    restores.append(lambda: setattr(_loaded_cls, "model_unload", _original_model_unload))
            except Exception:
                state["fallbacks"]["model_unload_install_exception"] = state["fallbacks"].get("model_unload_install_exception", 0) + 1
                logging.exception("GGUFusion resident GGUF guard model_unload install failed")

            try:
                import comfy.model_management as _model_management
                _original_load_models_gpu = getattr(_model_management, "load_models_gpu", None)
                if _original_load_models_gpu is not None and not getattr(_original_load_models_gpu, "_ggufusion_resident_guarded", False):
                    @functools.wraps(_original_load_models_gpu)
                    def _guarded_load_models_gpu(models, memory_required=0, force_patch_weights=False, minimum_memory_required=None, force_full_load=False):
                        nonlocal _protected_model_ids
                        try:
                            current_loaded = getattr(_model_management, "current_loaded_models", [])
                            requested_models = _as_model_list(models)
                            protected_models, unprotected_models = _select_protected_models(requested_models, current_loaded)
                            _protected_model_ids = {id(model) for model in protected_models}
                            state["protected_model_ids"] = sorted(_protected_model_ids)
                            state["cap_unprotected_models"] += len(unprotected_models)
                            if protected_models:
                                existing = list(requested_models)
                                for protected in protected_models:
                                    if protected not in existing:
                                        existing.append(protected)
                                models = existing
                        except Exception:
                            state["fallbacks"]["keep_loaded_exception"] = state["fallbacks"].get("keep_loaded_exception", 0) + 1
                        return _original_load_models_gpu(models, memory_required, force_patch_weights, minimum_memory_required, force_full_load)

                    _guarded_load_models_gpu._ggufusion_resident_guarded = True
                    _model_management.load_models_gpu = _guarded_load_models_gpu
                    restores.append(lambda: setattr(_model_management, "load_models_gpu", _original_load_models_gpu))
            except Exception:
                state["fallbacks"]["load_models_gpu_install_exception"] = state["fallbacks"].get("load_models_gpu_install_exception", 0) + 1
                logging.exception("GGUFusion resident GGUF guard load_models_gpu install failed")

            controller = {
                "release_for_clip": _release_for_clip,
                "release_for_clip_oom": lambda **kwargs: _release_for_clip(force_full=True, **kwargs),
            }
            return restores, state, controller

        def _install_sampler_phase_timing():
            restores = []

            def _wrap_func(owner, attr, phase_name):
                original = getattr(owner, attr, None)
                if original is None or getattr(original, "_ggufusion_phase_timed", False):
                    return

                @functools.wraps(original)
                def _wrapped(*args, **kwargs):
                    _maybe_sync_cuda()
                    is_partially_load = attr == "partially_load"
                    is_load_models_gpu = attr == "load_models_gpu"
                    before_detail = _safe_model_detail(args[0]) if is_partially_load and args else None
                    result = None
                    started = time.perf_counter()
                    status = "ok"
                    try:
                        result = original(*args, **kwargs)
                        if is_partially_load and args:
                            _tag_gguf_layers_for_root(args[0], phase_name)
                        elif is_load_models_gpu and args:
                            models = args[0]
                            if isinstance(models, (list, tuple)):
                                for model in models:
                                    _tag_gguf_layers_for_root(model, phase_name)
                            else:
                                _tag_gguf_layers_for_root(models, phase_name)
                        return result
                    except Exception:
                        status = "exception"
                        raise
                    finally:
                        _maybe_sync_cuda()
                        elapsed_ms = (time.perf_counter() - started) * 1000.0
                        _record_sampler_phase(phase_name, elapsed_ms, status)
                        if is_partially_load and args:
                            _record_partially_load_event(
                                phase_name,
                                args[0],
                                args[1] if len(args) > 1 else kwargs.get("device_to"),
                                args[2] if len(args) > 2 else kwargs.get("extra_memory", 0),
                                kwargs.get("force_patch_weights", args[3] if len(args) > 3 else False),
                                elapsed_ms,
                                status,
                                result,
                                before_detail,
                            )

                _wrapped._ggufusion_phase_timed = True
                setattr(owner, attr, _wrapped)
                restores.append(lambda owner=owner, attr=attr, original=original: setattr(owner, attr, original))

            try:
                import comfy.sampler_helpers as _sampler_helpers
                import comfy.model_management as _model_management
                import comfy.model_patcher as _model_patcher

                _wrap_func(_sampler_helpers, "prepare_model_patcher", "sampler.prepare_model_patcher")
                _wrap_func(_sampler_helpers, "prepare_sampling", "sampler.prepare_sampling")
                _wrap_func(_sampler_helpers, "cleanup_models", "sampler.cleanup_models")
                _wrap_func(_model_management, "load_models_gpu", "model_management.load_models_gpu")

                _patcher_cls = getattr(_model_patcher, "ModelPatcher", None)
                if _patcher_cls is not None:
                    _wrap_func(_patcher_cls, "pre_run", "model_patcher.pre_run")
                    _wrap_func(_patcher_cls, "cleanup", "model_patcher.cleanup")
                    _wrap_func(_patcher_cls, "partially_load", "model_patcher.partially_load")
                _dynamic_cls = getattr(_model_patcher, "ModelPatcherDynamic", None)
                if _dynamic_cls is not None:
                    _wrap_func(_dynamic_cls, "partially_load", "model_patcher_dynamic.partially_load")
                    _wrap_func(_dynamic_cls, "load", "model_patcher_dynamic.load")
            except Exception:
                logging.exception("GGUFusion sampler phase timing hook install failed")

            return restores

        def _install_sampler_timing():
            try:
                import torch as _torch
                import comfy.samplers as _comfy_samplers
                from comfy_extras import nodes_custom_sampler as _sampler_nodes

                def _sync_cuda():
                    if not _timing["sync_cuda"]:
                        return
                    _cuda = getattr(_torch, "cuda", None)
                    _sync = getattr(_cuda, "synchronize", None)
                    if callable(_sync):
                        try:
                            _sync()
                        except Exception:
                            pass

                _sampler_cls = getattr(_sampler_nodes, "SamplerCustomAdvanced", None)
                if _sampler_cls is not None:
                    _original_execute_attr = getattr(_sampler_cls, "execute", None)
                    _original_execute = getattr(_original_execute_attr, "__func__", _original_execute_attr)
                else:
                    _original_execute = None

                if _original_execute is not None:
                    @functools.wraps(_original_execute)
                    def _timed_execute(cls, noise, guider, sampler, sigmas, latent_image):
                        _sync_cuda()
                        _started = time.perf_counter()
                        try:
                            return _original_execute(cls, noise, guider, sampler, sigmas, latent_image)
                        finally:
                            _sync_cuda()
                            _elapsed_ms = (time.perf_counter() - _started) * 1000.0
                            _timing["sampler_custom_advanced_calls"] += 1
                            _timing["sampler_custom_advanced_wall_ms"] += _elapsed_ms
                            _timing["sampler_custom_advanced_cuda_ms"] += _elapsed_ms
                            _timing["sampler_custom_advanced_last"] = {
                                "elapsed_ms": _elapsed_ms,
                                "sigmas": None if sigmas is None else int(getattr(sigmas, "shape", [0])[-1]),
                            }

                    _sampler_cls.execute = classmethod(_timed_execute)
                    _sampler_cls.sample = _sampler_cls.execute

                _guider_cls = getattr(_comfy_samplers, "CFGGuider", None)
                _original_sample = getattr(_guider_cls, "sample", None) if _guider_cls is not None else None
                if _original_sample is not None:
                    @functools.wraps(_original_sample)
                    def _timed_cfg_sample(self, noise, latent_image, sampler, sigmas, denoise_mask=None, callback=None, disable_pbar=False, seed=None):
                        _sync_cuda()
                        _started = time.perf_counter()
                        try:
                            return _original_sample(self, noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed)
                        finally:
                            _sync_cuda()
                            _elapsed_ms = (time.perf_counter() - _started) * 1000.0
                            _timing["cfg_guider_sample_calls"] += 1
                            _timing["cfg_guider_sample_wall_ms"] += _elapsed_ms
                            _timing["cfg_guider_sample_cuda_ms"] += _elapsed_ms
                            _timing["cfg_guider_sample_last"] = {
                                "elapsed_ms": _elapsed_ms,
                                "sigmas": None if sigmas is None else int(getattr(sigmas, "shape", [0])[-1]),
                            }

                    _guider_cls.sample = _timed_cfg_sample

                _original_inner_sample = getattr(_guider_cls, "inner_sample", None) if _guider_cls is not None else None
                if _original_inner_sample is not None:
                    @functools.wraps(_original_inner_sample)
                    def _timed_cfg_inner_sample(self, *args, **kwargs):
                        _sync_cuda()
                        _started = time.perf_counter()
                        try:
                            return _original_inner_sample(self, *args, **kwargs)
                        finally:
                            _sync_cuda()
                            _elapsed_ms = (time.perf_counter() - _started) * 1000.0
                            _sigmas = kwargs.get("sigmas")
                            if _sigmas is None and len(args) > 4:
                                _sigmas = args[4]
                            _timing["cfg_guider_inner_sample_calls"] += 1
                            _timing["cfg_guider_inner_sample_wall_ms"] += _elapsed_ms
                            _timing["cfg_guider_inner_sample_cuda_ms"] += _elapsed_ms
                            _timing["cfg_guider_inner_sample_last"] = {
                                "elapsed_ms": _elapsed_ms,
                                "sigmas": None if _sigmas is None else int(getattr(_sigmas, "shape", [0])[-1]),
                            }

                    _guider_cls.inner_sample = _timed_cfg_inner_sample
            except Exception:
                logging.exception("GGUFusion sampler timing hook install failed")

        _install_sampler_timing()
        _restores.extend(_install_sampler_phase_timing())
        _install_execution_node_timing()

        _state_path = os.environ.get("GGUFUSION_COMFY_HOOK_STATE")

        def _dump_hook_state(*_args):
            if not _state_path:
                return
            payload = {
                "pid": os.getpid(),
                "events": getattr(_rec, "events", []),
                "states": {
                    name: state.to_json() if hasattr(state, "to_json") else repr(state)
                    for name, state in _states.items()
                },
                "timing": dict(_timing),
                "node_timing": _node_timing,
            }
            os.makedirs(os.path.dirname(_state_path), exist_ok=True)
            with open(_state_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)

        atexit.register(_dump_hook_state)
        signal.signal(signal.SIGTERM, lambda signum, frame: (_dump_hook_state(), sys.exit(0)))

    if os.environ.get("GGUFUSION_COMFY_TIMING") == "1" or os.environ.get("GGUFUSION_COMFY_HOOKS") == "1":
        _states["aimdo_multi_device_init"] = _JsonState(_install_aimdo_multi_device_init())

    if os.environ.get("GGUFUSION_COMFY_HOOKS") == "1":
        _workspace = os.environ.get("GGUFUSION_WORKSPACE", "/tmp/ggufusion-workspace")
        for _path in (os.path.join(_workspace, "src"), os.path.join(_workspace, "scripts")):
            if _path not in sys.path:
                sys.path.insert(0, _path)
        _comfy_root = os.getcwd()
        _utils_dir = os.path.join(_comfy_root, "utils")
        _utils_init = os.path.join(_utils_dir, "__init__.py")
        if os.path.isfile(_utils_init):
            _utils_spec = importlib.util.spec_from_file_location(
                "utils",
                _utils_init,
                submodule_search_locations=[_utils_dir],
            )
            if _utils_spec is not None and _utils_spec.loader is not None:
                _utils_module = importlib.util.module_from_spec(_utils_spec)
                sys.modules["utils"] = _utils_module
                _utils_spec.loader.exec_module(_utils_module)
        _existing_utils = sys.modules.get("utils")
        if _existing_utils is not None and not hasattr(_existing_utils, "__path__"):
            sys.modules.pop("utils", None)
        import ltx_sulphur_comfy_sampler_probe as _ggf

        _rec = _ggf.DiagnosticRecorder(enabled=True, sync_cuda=False, include_memory=False)

        _clip_restore, _clip_state = _install_clip_text_encode_cache()
        if _clip_restore is not None:
            _restores.append(_clip_restore)
        _states["clip_text_encode_cache"] = _JsonState(_clip_state)
        _unet_restore, _unet_state = _install_unet_loader_cache()
        if _unet_restore is not None:
            _restores.append(_unet_restore)
        _states["unet_loader_cache"] = _JsonState(_unet_state)
        _text_device_restore, _text_device_state = _install_ltxav_text_encoder_device_override()
        if _text_device_restore is not None:
            _restores.append(_text_device_restore)
        _states["ltxav_text_encoder_device_override"] = _JsonState(_text_device_state)
        _vae_device_restore, _vae_device_state = _install_vae_device_override()
        if _vae_device_restore is not None:
            _restores.append(_vae_device_restore)
        _states["vae_device_override"] = _JsonState(_vae_device_state)
        _unet_dtype_restore, _unet_dtype_state = _install_unet_dtype_override()
        if _unet_dtype_restore is not None:
            _restores.append(_unet_dtype_restore)
        _states["unet_dtype_override"] = _JsonState(_unet_dtype_state)
        _resident_restores, _resident_state, _resident_guard_controller = _install_resident_gguf_guard()
        _restores.extend(_resident_restores)
        _states["resident_gguf_guard"] = _JsonState(_resident_state)
        _maybe_install_pending_gguf_hooks(
            "initial",
            allow_direct_linear_cold_build=_allow_direct_linear_cold_build_default,
        )

    if (
        os.environ.get("GGUFUSION_GGUF_DEQUANT_PROFILE") == "1"
        or os.environ.get("GGUFUSION_GGUF_LINEAR_PROFILE") == "1"
        or os.environ.get("GGUFUSION_GGUF_MATERIALIZATION_PROFILE") == "1"
        or os.environ.get("GGUFUSION_GGUF_LOAD_DEFERRED_SYNC") == "1"
        or os.environ.get("GGUFUSION_GGUF_ASYNC_WEIGHT_TRANSFER") == "1"
        or os.environ.get("GGUFUSION_PATCHED_LORA_BYPASS_LINEAR") == "1"
    ):
        import ltx_sulphur_comfy_sampler_probe as _ggf_profile
        if _rec is None:
            _rec = _ggf_profile.DiagnosticRecorder(enabled=True, sync_cuda=False, include_memory=False)
        _maybe_install_pending_gguf_hooks(
            "profile_initial",
            allow_direct_linear_cold_build=_allow_direct_linear_cold_build_default,
        )

    if "_states" in locals():
        logging.warning("GGUFusion Comfy hooks installed: %s", sorted(_states))
except Exception:
    try:
        logging.exception("GGUFusion Comfy hook install failed")
    except Exception:
        pass
