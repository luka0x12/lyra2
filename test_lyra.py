# test_lyra.py - correctness checks for SPAN attention, KV cache, masked loss
"""Run: python test_lyra.py  (uses CUDA when present, tiny configs, seconds).

Numeric checks run under autocast bf16 on CUDA because model.forward emits
bf16 there; tolerances are bf16-scale, not fp32-scale.
"""
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from model import Attention, Lyra2, Lyra2Config
from optim import Hybrid, _ns5
from train import chunked_lm_loss, save_checkpoint

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = dict(device_type=DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda")


def tiny(**kw):
    cfg = Lyra2Config(vocab_size=128, block_size=64, n_layer=6, n_conv=2,
                      n_embd=64, head_dim=32, n_kv_head=1, mlp_hidden=128,
                      window=16, ckpt_stride=1, **kw)
    return Lyra2(cfg).to(DEV).eval()


def test_default_shape():
    with torch.device("meta"):
        m = Lyra2(Lyra2Config())
    assert m.num_params() == 452_951_856 and m.cfg.block_size == 8192
    assert all(p.requires_grad for p in m.parameters())
    print("ok 452,951,856 trainable parameters, 8192 context")


def dense_window_reference(attn, x):
    """Attention with an explicit T-by-T causal+window mask."""
    B, T, _ = x.shape
    q = attn.qn(attn._shape(attn.q(x), B, T, attn.nh))
    k = attn.kn(attn._shape(attn.k(x), B, T, attn.nkv))
    v = attn._shape(attn.v(x), B, T, attn.nkv)
    q, k = attn.rot(q), attn.rot(k)
    g = attn.nh // attn.nkv
    k, v = k.repeat_interleave(g, 1), v.repeat_interleave(g, 1)
    i = torch.arange(T, device=x.device)
    allow = i[:, None] >= i[None, :]
    if attn.window:
        allow &= (i[:, None] - i[None, :]) < attn.window
    y = F.scaled_dot_product_attention(q.float(), k.float(), v.float(),
                                       attn_mask=allow)
    return attn.o(y.transpose(1, 2).reshape(B, T, attn.nh * attn.dh).to(x.dtype))


def test_window_matches_dense():
    torch.manual_seed(0)
    cfg = Lyra2Config(vocab_size=128, block_size=64, n_embd=64, head_dim=32,
                      n_kv_head=1, window=16)
    x = torch.randn(2, 64, 64, device=DEV)
    with torch.autocast(**AMP), torch.no_grad():
        xb = x.to(torch.bfloat16) if DEV.type == "cuda" else x
        for glob in (False, True):
            attn = Attention(cfg, global_attn=glob).to(DEV).eval()
            got = attn(xb)
            want = dense_window_reference(attn, xb)
            err = (got.float() - want.float()).abs().max().item()
            assert err < 0.05, f"window attn (global={glob}) max err {err}"
    print("ok window attention matches dense reference")


def test_kv_cache_matches_full():
    torch.manual_seed(0)
    m = tiny()
    idx = torch.randint(5, 128, (1, 64), device=DEV)
    with torch.autocast(**AMP), torch.no_grad():
        full = m(idx)
        cache = m.init_cache()
        h = m(idx[:, :32], cache)   # multi-token prefill crosses the window
        outs = [h[:, -1]]
        pos = [31]
        for t in range(32, 48):
            h = m(idx[:, t:t + 1], cache)
            outs.append(h[:, -1])
            pos.append(t)
        # a later chat turn: prefill 16 tokens onto the non-empty cache
        h = m(idx[:, 48:64], cache)
        outs.extend(h[:, j] for j in range(16))
        pos.extend(range(48, 64))
        cached = torch.stack(outs, 1)
        err = (cached.float() - full[:, pos].float()).abs().max().item()
        assert err < 0.05, f"KV cache max err {err}"
        assert cache["offset"] == 64
    print("ok KV cache (conv state + windowed/global attention, second turn) matches full")


def test_masked_loss():
    torch.manual_seed(0)
    h = torch.randn(1, 8, 64, device=DEV, requires_grad=True)
    wte = torch.randn(128, 64, device=DEV, requires_grad=True)
    t = torch.randint(0, 128, (1, 8), device=DEV)
    t[:, :5] = -100
    x = h.bfloat16() if DEV.type == "cuda" else h
    masked = chunked_lm_loss(x, wte, t, chunk=3)
    logits = (x @ wte.to(x.dtype).T)[0].float()
    want = F.cross_entropy(logits[5:], t[0, 5:])
    torch.testing.assert_close(masked, want)
    # Check both sides of the tied head, including accumulation scaling
    # and the final short chunk. bf16 rounds before the fp32 reduction.
    got = torch.autograd.grad(masked / 4, (h, wte))
    ref = torch.autograd.grad(want / 4, (h, wte))
    for g, r in zip(got, ref):
        assert (g - r).norm() < 0.01 * r.norm()
    assert not got[0][:, :5].count_nonzero()
    assert chunked_lm_loss(x, wte, torch.full_like(t, -100), 3).item() == 0
    print("ok chunked head loss and both gradients match dense reference")


def test_train_step_and_checkpoint_recompute():
    torch.manual_seed(0)
    m = tiny()
    m.train()
    opt = Hybrid(m)
    idx = torch.randint(5, 128, (2, 64), device=DEV)
    with torch.autocast(**AMP):
        h = m(idx)
        loss = chunked_lm_loss(h, m.wte.weight, idx.roll(-1, 1), chunk=32)
    loss.backward()
    assert all(p.grad is not None for p in m.parameters())
    assert torch.isfinite(loss)
    opt.step()
    restored = Hybrid(m)
    restored.load_state_dict(opt.state_dict())
    for param, state in restored.muon.state.items():
        assert state['buf'].dtype == (torch.bfloat16 if param.is_cuda else param.dtype)
        assert torch.equal(state['buf'], opt.muon.state[param]['buf'])
    print("ok checkpointed backward, optimizer update and momentum reload")


def test_recompute_gradients():
    torch.manual_seed(7)
    model = tiny().train()
    if DEV.type == 'cuda':
        model.compile_blocks()
    tokens = torch.randint(5, 128, (2, 64), device=DEV)
    upstream = torch.randn(2, 64, 64, device=DEV)

    def gradients():
        with torch.autocast(**AMP):
            output = model(tokens)
        return torch.autograd.grad(output, tuple(model.parameters()), upstream)

    model.cfg.ckpt_stride = 0
    expected = gradients()
    model.cfg.ckpt_stride = 1
    # Compilation changes the order of bf16 reductions. Compare relative L2
    # per tensor, grouping scalar gates to avoid division by a near-zero gate.
    actual = gradients()
    pairs = [(g, r) for g, r in zip(actual, expected) if g.ndim]
    pairs.append(tuple(torch.stack([g for g in grads if not g.ndim]) for grads in (actual, expected)))
    for got, want in pairs:
        assert (got - want).norm() <= 2 * torch.finfo(torch.bfloat16).eps * want.norm()
    print("ok selective checkpoint gradients agree with uncheckpointed stack within bf16 tolerance")


def test_ns5_orthogonalizes():
    torch.manual_seed(0)
    G = torch.randn(64, 32, device=DEV)
    X = _ns5(G)
    s = torch.linalg.svdvals(X.float())
    # NS5 approximates the orthogonal factor; singular values land near 1
    assert 0.6 < s.min().item() and s.max().item() < 1.4, (s.min(), s.max())
    if DEV.type == 'cuda':
        previous = torch.backends.cuda.matmul.allow_fp16_accumulation
        try:
            torch.backends.cuda.matmul.allow_fp16_accumulation = True
            # A small momentum buffer must be normalized before any fp16 cast.
            fast = _ns5((G * 1e-10).bfloat16(), fast_fp16=True)
            ref = _ns5((G * 1e-10).bfloat16().float().cpu()).to(DEV)
            assert (fast - ref).norm() < 0.02 * ref.norm()
        finally:
            torch.backends.cuda.matmul.allow_fp16_accumulation = previous
    print("ok NS5 singular values near 1")


def test_failed_save_preserves_checkpoint():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / 'last.pt'
        save_checkpoint({'step': 8}, path)
        with patch('torch.save', side_effect=OSError('disk full')):
            try:
                save_checkpoint({'step': 9}, path)
            except OSError:
                pass
            else:
                raise AssertionError('failed save must propagate')
        assert list(Path(d).iterdir()) == [path]
        assert torch.load(path, weights_only=True)['step'] == 8
    print('ok failed write preserves the previous checkpoint')


def test_sft_mask_alignment():
    p = Path("data/lyra2/sft_train.bin")
    if not p.exists():
        print("skip sft mask test (run sft_data.py first)")
        return
    n = 200_000
    ids = np.memmap(p, dtype=np.int32, mode="r")[:n]
    mask = np.memmap("data/lyra2/sft_train.mask", dtype=np.uint8, mode="r")[:n]
    state = 0  # 0 = user side, 1 = assistant side
    for i, tid in enumerate(ids):
        # the mask labels this token itself; markers that open a span are
        # still prompt, and eos closes the supervised span inclusive
        assert mask[i] == state, f"mask/state disagree at {i} (id {tid})"
        if tid == 3 or tid == 2:
            state = 0
        elif tid == 4:
            state = 1
    print("ok SFT mask labels exactly the assistant spans")

if __name__ == "__main__":
    test_default_shape()
    test_window_matches_dense()
    test_kv_cache_matches_full()
    test_masked_loss()
    test_train_step_and_checkpoint_recompute()
    test_recompute_gradients()
    test_ns5_orthogonalizes()
    test_failed_save_preserves_checkpoint()
    test_sft_mask_alignment()
    print("all tests passed")