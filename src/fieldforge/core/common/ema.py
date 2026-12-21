import torch


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.decay = decay
        self._model = None
        self.shadow = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.detach().clone()

    def update(self, model: torch.nn.Module) -> None:
        # foreach batches what was a per-parameter mul_/add_ loop (~hundreds of
        # kernel launches/step) into two calls. Bit-identical to the loop: same
        # per-element ops, no reordering — verified with torch.equal.
        if self._model is not model:
            # Training updates parameters in place. Bind once after warm
            # start / resume to avoid walking the module tree every step.
            self._shadows = []
            self._params = []
            for name, param in model.named_parameters():
                if name in self.shadow:
                    self._shadows.append(self.shadow[name])
                    self._params.append(param)
            self._model = model
        if self._shadows:
            with torch.no_grad():
                torch._foreach_mul_(self._shadows, self.decay)
                torch._foreach_add_(self._shadows, self._params, alpha=1.0 - self.decay)

    def apply(self, model: torch.nn.Module) -> dict[str, torch.Tensor]:
        backup = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow:
                    backup[name] = param.detach().clone()
                    param.copy_(self.shadow[name])
        return backup

    def restore(self, model: torch.nn.Module, backup: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in backup:
                    param.copy_(backup[name])

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.shadow.items()}

    def load_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        self._model = None
        self._shadows = []
        self._params = []
        self.shadow = {k: v.clone() for k, v in state_dict.items()}
