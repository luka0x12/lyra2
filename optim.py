# lyra2/optim.py - Muon for matrices, AdamW for everything else
"""Muon (Jordan 2024) stores matrix momentum in bf16 on CUDA. We keep
the parameters and accumulated gradients in fp32 across microbatches.

Conv kernels are shape (d, 1, k), not a matmul, so they go to AdamW with
the norm gains and gates.
"""
import torch


def _ns5(G, steps=5, fast_fp16=False):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float() if fast_fp16 or not G.is_cuda else G.bfloat16()
    flip = X.size(0) > X.size(1)
    if flip:
        X = X.T
    X = X / (X.norm() + 1e-7)
    if fast_fp16:
        X = X.half()
    for _ in range(steps):
        A = X @ X.T
        if fast_fp16:
            B = torch.addmm(A, A, A, beta=b, alpha=c)
            X = torch.addmm(X, B, X, beta=a)
        else:
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    return X.T if flip else X


_ns5c = torch.compile(_ns5)


def split_params(model):
    muon, adam = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (muon if p.ndim == 2 else adam).append(p)
    return muon, adam


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, wd=0.1, nesterov=True, embedding=None, fast_fp16=False):
        super().__init__(list(params), dict(lr=lr, momentum=momentum, wd=wd, nesterov=nesterov))
        self.embedding = embedding
        self.fast_fp16 = fast_fp16

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        # PyTorch restores floating optimizer state in the parameter dtype.
        for p, state in self.state.items():
            if p.is_cuda and 'buf' in state:
                state['buf'] = state['buf'].bfloat16()

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            beta, lr, wd = g["momentum"], g["lr"], g["wd"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.bfloat16() if p.is_cuda else p.grad
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(grad)
                buf = st["buf"]
                buf.lerp_(grad, 1 - beta)
                upd = grad.lerp(buf, beta) if g["nesterov"] else buf
                if wd:
                    p.mul_(1 - lr * wd)
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                # The embedding Gram matrix reduces over 32768 tokens. Keep
                # its fp32 accumulation even in fast mode.
                fast = self.fast_fp16 and p is not self.embedding
                upd = _ns5c(upd, fast_fp16=fast) if upd.is_cuda else _ns5(upd)
                p.add_(upd, alpha=-lr * scale)


class Hybrid:
    """Two optimizers, one step. Muon lr and AdamW lr are independent because
    the update magnitudes are not comparable across the two rules."""

    def __init__(self, model, muon_lr=0.02, adam_lr=3e-4, wd=0.1, fast_fp16=False):
        m, a = split_params(model)
        self.muon = Muon(m, lr=muon_lr, wd=wd, embedding=model.wte.weight, fast_fp16=fast_fp16)
        self.adam = torch.optim.AdamW(
            a, lr=adam_lr, weight_decay=0.0, betas=(0.9, 0.95),
            fused=torch.cuda.is_available())
        self.n_muon = sum(p.numel() for p in m)
        self.n_adam = sum(p.numel() for p in a)

    def set_lr(self, muon_lr, adam_lr):
        for g in self.muon.param_groups:
            g["lr"] = muon_lr
        for g in self.adam.param_groups:
            g["lr"] = adam_lr

    def step(self):
        self.muon.step()
        self.adam.step()

    def zero_grad(self):
        self.muon.zero_grad(set_to_none=True)
        self.adam.zero_grad(set_to_none=True)

    def state_dict(self):
        return {"muon": self.muon.state_dict(), "adam": self.adam.state_dict()}

    def load_state_dict(self, sd):
        self.muon.load_state_dict(sd["muon"])
        self.adam.load_state_dict(sd["adam"])
