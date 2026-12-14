from __future__ import annotations

import inspect


class FakeParameter:
    def __init__(self, count: int, element_size_bytes: int = 2, device: str = "cuda:0", dtype: str = "float16") -> None:
        self._count = count
        self._element_size_bytes = element_size_bytes
        self.device = device
        self.dtype = dtype

    def numel(self) -> int:
        return self._count

    def element_size(self) -> int:
        return self._element_size_bytes

    def to(self, device: str) -> "FakeParameter":
        self.device = device
        return self


class FakeTensor:
    def __init__(self, shape: list[int], dtype: str = "float16", device: str = "cuda:0") -> None:
        self.shape = shape
        self.dtype = dtype
        self.device = device

    def element_size(self) -> int:
        return 2 if self.dtype == "float16" else 4

    def to(self, device: str) -> "FakeTensor":
        return FakeTensor(self.shape, dtype=self.dtype, device=device)


class CountingFakeTensor(FakeTensor):
    def __init__(self, shape: list[int], dtype: str = "float16", device: str = "cuda:0") -> None:
        super().__init__(shape, dtype=dtype, device=device)
        self.to_calls: list[str] = []
        self.to_non_blocking_calls: list[bool] = []

    def to(self, device: str, non_blocking: bool = False) -> "CountingFakeTensor":
        self.to_calls.append(device)
        self.to_non_blocking_calls.append(bool(non_blocking))
        return CountingFakeTensor(self.shape, dtype=self.dtype, device=device)


class FakeHookHandle:
    def __init__(self, hooks: list, hook) -> None:
        self._hooks = hooks
        self._hook = hook

    def remove(self) -> None:
        if self._hook in self._hooks:
            self._hooks.remove(self._hook)


class FakeModule:
    def __init__(self, name: str = "", parameters: list[FakeParameter] | None = None) -> None:
        self.name = name
        self._parameters = {f"p{index}": parameter for index, parameter in enumerate(parameters or [])}
        self._modules: dict[str, FakeModule] = {}
        self._forward_hooks = []
        self._forward_pre_hooks = []

    def add_module(self, name: str, module: "FakeModule") -> None:
        self._modules[name] = module

    def children(self):
        return iter(self._modules.values())

    def parameters(self, recurse: bool = True):
        values = list(self._parameters.values())
        if recurse:
            for child in self._modules.values():
                values.extend(child.parameters(recurse=True))
        return iter(values)

    def named_modules(self, prefix: str = ""):
        yield prefix, self
        for name, child in self._modules.items():
            child_prefix = name if not prefix else f"{prefix}.{name}"
            yield from child.named_modules(child_prefix)

    def register_forward_hook(self, hook):
        self._forward_hooks.append(hook)
        return FakeHookHandle(self._forward_hooks, hook)

    def register_forward_pre_hook(self, hook):
        self._forward_pre_hooks.append(hook)
        return FakeHookHandle(self._forward_pre_hooks, hook)

    def to(self, device: str) -> "FakeModule":
        for parameter in self._parameters.values():
            to = getattr(parameter, "to", None)
            if callable(to):
                to(device)
        for child in self._modules.values():
            child.to(device)
        return self

    def __call__(self, value):
        args = (value,)
        for hook in list(self._forward_pre_hooks):
            replacement = hook(self, args)
            if replacement is not None:
                args = replacement if isinstance(replacement, tuple) else (replacement,)
        value = args[0]
        output = self.forward(value)
        for hook in list(self._forward_hooks):
            hook(self, (value,), output)
        return output

    def forward(self, value):
        return value


class FakeKwargsModule(FakeModule):
    def register_forward_pre_hook(self, hook, with_kwargs: bool = False):
        self._forward_pre_hooks.append((hook, with_kwargs))
        return FakeHookHandle(self._forward_pre_hooks, (hook, with_kwargs))

    def __call__(self, value, **kwargs):
        args = (value,)
        for hook, with_kwargs in list(self._forward_pre_hooks):
            if with_kwargs:
                replacement = hook(self, args, kwargs)
                if replacement is not None:
                    args, kwargs = replacement
            else:
                replacement = hook(self, args)
                if replacement is not None:
                    args = replacement if isinstance(replacement, tuple) else (replacement,)
        output = self.forward(args[0], **kwargs)
        for hook in list(self._forward_hooks):
            hook(self, args, output)
        return output


class FakeFilteredCallKwargsModule(FakeKwargsModule):
    def __call__(self, value, **kwargs):
        args = (value,)
        for hook, with_kwargs in list(self._forward_pre_hooks):
            if with_kwargs:
                replacement = hook(self, args, kwargs)
                if replacement is not None:
                    args, kwargs = replacement
            else:
                replacement = hook(self, args)
                if replacement is not None:
                    args = replacement if isinstance(replacement, tuple) else (replacement,)
        signature = inspect.signature(self.forward)
        supports_var_kwargs = any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        )
        if not supports_var_kwargs:
            supported = {
                name
                for name, parameter in signature.parameters.items()
                if parameter.kind in {inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY}
            }
            kwargs = {key: value for key, value in kwargs.items() if key in supported}
        output = self.forward(args[0], **kwargs)
        for hook in list(self._forward_hooks):
            hook(self, args, output)
        return output


class FakeDenoiser(FakeModule):
    pass


class FakeBlock(FakeModule):
    def forward(self, value):
        return FakeTensor(value.shape, dtype=value.dtype, device=value.device)


class FakeKwargsBlock(FakeKwargsModule):
    def forward(self, value, conditioning=None, **_kwargs):
        if conditioning is not None:
            device = conditioning.device
        else:
            device = value.device
        return FakeTensor(value.shape, dtype=value.dtype, device=device)


class FakeFilteredCallStrictKwargsBlock(FakeFilteredCallKwargsModule):
    def forward(self, value, conditioning=None):
        if conditioning is not None:
            device = conditioning.device
        else:
            device = value.device
        return FakeTensor(value.shape, dtype=value.dtype, device=device)


def make_fake_ltx_model() -> FakeDenoiser:
    model = FakeDenoiser()
    blocks = FakeModule()
    for index in range(4):
        block = FakeBlock(parameters=[FakeParameter(1024 * (index + 1), 2)])
        block.add_module("attn", FakeModule(parameters=[FakeParameter(512, 2)]))
        blocks.add_module(str(index), block)
    model.add_module("transformer_blocks", blocks)
    model.add_module("final_norm", FakeModule(parameters=[FakeParameter(128, 2)]))
    return model


def _ordered_block_modules(model: FakeDenoiser) -> list[FakeModule]:
    blocks = model._modules["transformer_blocks"]
    return [blocks._modules[str(index)] for index in sorted(int(key) for key in blocks._modules)]


def fake_forward(model: FakeDenoiser | None = None):
    model = model or make_fake_ltx_model()
    value = FakeTensor([1, 16, 64])
    for block in _ordered_block_modules(model):
        value = block(value)
    return value


def make_fake_ltx_model_with_forward() -> FakeDenoiser:
    model = make_fake_ltx_model()

    def forward():
        return fake_forward(model)

    model.forward = forward
    return model


def make_fake_kwargs_ltx_model_with_forward() -> FakeDenoiser:
    model = FakeDenoiser()
    blocks = FakeModule()
    for index in range(4):
        block = FakeKwargsBlock(parameters=[FakeParameter(1024 * (index + 1), 2)])
        blocks.add_module(str(index), block)
    model.add_module("transformer_blocks", blocks)

    def forward():
        value = FakeTensor([1, 16, 64])
        conditioning = FakeTensor([1, 8, 64])
        for block in _ordered_block_modules(model):
            value = block(value, conditioning=conditioning)
            conditioning = FakeTensor(conditioning.shape, dtype=conditioning.dtype, device=value.device)
        return value

    model.forward = forward
    return model


def make_fake_reused_kwargs_ltx_model_with_forward() -> FakeDenoiser:
    model = FakeDenoiser()
    blocks = FakeModule()
    for index in range(4):
        block = FakeKwargsBlock(parameters=[FakeParameter(1024 * (index + 1), 2)])
        blocks.add_module(str(index), block)
    model.add_module("transformer_blocks", blocks)
    conditioning = CountingFakeTensor([1, 8, 64])
    model.reused_conditioning = conditioning

    def forward():
        value = FakeTensor([1, 16, 64])
        for block in _ordered_block_modules(model):
            value = block(value, conditioning=conditioning)
        return value

    model.forward = forward
    return model


def make_fake_selective_kwargs_ltx_model_with_forward() -> FakeDenoiser:
    model = FakeDenoiser()
    blocks = FakeModule()
    for index in range(4):
        block = FakeKwargsBlock(parameters=[FakeParameter(1024 * (index + 1), 2)])
        block.ggufusion_transfer_kwargs = {"conditioning"}
        blocks.add_module(str(index), block)
    model.add_module("transformer_blocks", blocks)

    shared_extra = CountingFakeTensor([1, 64, 64])
    model.shared_extra = shared_extra

    def forward():
        value = FakeTensor([1, 16, 64])
        conditioning = CountingFakeTensor([1, 8, 64])
        model.conditioning = conditioning
        for block in _ordered_block_modules(model):
            value = block(value, conditioning=conditioning, extra=shared_extra)
        return value

    model.forward = forward
    return model


def make_fake_filtered_call_strict_kwargs_ltx_model_with_forward() -> FakeDenoiser:
    model = FakeDenoiser()
    blocks = FakeModule()
    for index in range(4):
        block = FakeFilteredCallStrictKwargsBlock(parameters=[FakeParameter(1024 * (index + 1), 2)])
        blocks.add_module(str(index), block)
    model.add_module("transformer_blocks", blocks)
    shared_extra = CountingFakeTensor([1, 64, 64])
    model.shared_extra = shared_extra
    conditioning = CountingFakeTensor([1, 8, 64])
    model.conditioning = conditioning

    def forward():
        value = FakeTensor([1, 16, 64])
        for block in _ordered_block_modules(model):
            value = block(value, conditioning=conditioning, extra=shared_extra)
        return value

    model.forward = forward
    return model
