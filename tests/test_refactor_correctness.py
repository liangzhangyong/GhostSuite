"""
Tests to verify that the recent refactors (gradient clipping fix, dummy bias,
engine API changes) did not change training behaviour or correctness.

These tests run on CPU with small synthetic models so they can be executed
without a GPU.
"""

import sys
import os
import types
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

# Allow importing from the project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ghostEngines.supported_layers_grad_samplers_dotprod import (
    _compute_linear_dot_product,
    _compute_linear_train_grad,
    _compute_embedding_dot_product,
    _compute_embedding_train_grad,
    _compute_layernorm_dot_product,
    _compute_layernorm_train_grad,
    _create_or_accumulate_train_grad,
    _should_use_ghost_computation,
)
from ghostEngines.graddotprod_engine import GradDotProdEngine
from ghostEngines.transformers_support import _add_dummy_bias


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_linear(in_feat, out_feat, bias=True):
    layer = nn.Linear(in_feat, out_feat, bias=bias)
    # Reset any cached ghost flag so each test starts fresh
    if hasattr(layer, "use_ghost_computation"):
        delattr(layer, "use_ghost_computation")
    return layer


def _random_AB(batch, seq, d, p):
    """Return random activation (A) and backprop (B) tensors."""
    A = torch.randn(batch, seq, d)
    B = torch.randn(batch, seq, p)
    return A, B


# ===========================================================================
# 1. Non-ghost path NameError
# ===========================================================================

class TestNonGhostPathNameError:
    """Commit c82bdc7 removed torch.split before the ghost-computation check.
    The else (non-ghost) branch now references undefined A_train/A_val/B_train/B_val.
    This test proves the bug exists."""

    def test_non_ghost_linear_dot_product_works(self):
        """For a small linear layer where 2*T^2 > d*p, ghost is False.
        The non-ghost else branch must execute without error."""
        d, p = 16, 16          # small → d*p = 256
        seq = 20               # 2*T^2 = 800 > 256 → non-ghost
        train_bs = 4
        val_bs = 1
        total_bs = train_bs + val_bs

        layer = _make_linear(d, p, bias=False)
        A, B = _random_AB(total_bs, seq, d, p)

        _compute_linear_dot_product(layer, A, B, val_batch_size=val_bs)
        assert hasattr(layer.weight, "grad_dot_prod")
        assert layer.weight.grad_dot_prod.shape == (train_bs,)

    def test_bias_dot_product_after_ghost_path_wrong_shape(self):
        """When the ghost path IS taken, B_val is reshaped to 2-D.
        The bias computation then uses B_val.dim()-1 == 1, which produces
        a result of length (train_bs*T) instead of train_bs."""
        d, p = 4, 4
        seq = 1                # 2*1 = 2 <= 16 = d*p → ghost path
        train_bs = 3
        val_bs = 1
        total_bs = train_bs + val_bs

        layer = _make_linear(d, p, bias=True)
        A, B = _random_AB(total_bs, seq, d, p)

        # Ghost path is taken (seq=1 makes 2*T^2=2 <= d*p=16).
        # After ghost, B_train is 2-D with shape [train_bs*seq, p].
        # The bias code references B_val and B_train with the wrong shape.
        # This should either error or produce an incorrect size.
        _compute_linear_dot_product(layer, A, B, val_batch_size=val_bs)
        dot = layer.bias.grad_dot_prod

        # If the bias computation ran on the 2-D tensors it would produce
        # train_bs*seq values instead of train_bs.  With seq=1 these happen
        # to be the same, so let's use seq=2 to surface the mismatch.
        # (Kept as documentation; the seq=2 variant is below.)
        assert dot.shape == (train_bs,), (
            f"Expected bias dot product shape ({train_bs},), got {dot.shape}"
        )

    def test_bias_dot_product_ghost_path_seq_gt_1(self):
        """Same as above but with seq > 1, which exposes the dimension bug."""
        d, p = 128, 128
        seq = 4                # 2*16 = 32 <= 16384 → ghost path
        train_bs = 3
        val_bs = 1
        total_bs = train_bs + val_bs

        layer = _make_linear(d, p, bias=True)
        A, B = _random_AB(total_bs, seq, d, p)

        _compute_linear_dot_product(layer, A, B, val_batch_size=val_bs)
        dot = layer.bias.grad_dot_prod

        # With 2-D B_train of shape [train_bs*seq, p], the einsum 'p,bp->b'
        # will return train_bs*seq scalars, not train_bs.
        assert dot.shape == (train_bs,), (
            f"Expected bias dot product shape ({train_bs},), got {dot.shape}"
        )


# ===========================================================================
# 2. Ghost vs reference (brute-force) dot product
# ===========================================================================

class TestGhostDotProductCorrectness:
    """Verify that the new GEMM-based ghost dot product matches a brute-force
    reference implementation for the weight component."""

    @staticmethod
    def _reference_weight_dot_product(A, B, val_bs):
        """Brute-force per-sample gradient dot product (weight only)."""
        train_bs = A.size(0) - val_bs
        A_train = A[:train_bs]
        A_val = A[train_bs:]
        B_train = B[:train_bs]
        B_val = B[train_bs:]

        # per-sample grad = einsum over tokens: sum_t B[b,t,:].T @ A[b,t,:]
        # shape: [bs, p, d]
        grad_train = torch.einsum("btd,btp->bpd", A_train.float(), B_train.float())
        grad_val = torch.einsum("btd,btp->pd", A_val.float(), B_val.float())

        # dot product per training sample
        return torch.einsum("pd,bpd->b", grad_val, grad_train)

    def test_ghost_matches_reference_val1(self):
        """Ghost result should match reference for val_batch_size=1."""
        d, p = 64, 64
        seq = 4
        train_bs = 5
        val_bs = 1
        total_bs = train_bs + val_bs

        layer = _make_linear(d, p, bias=False)
        A, B = _random_AB(total_bs, seq, d, p)

        # Force ghost computation
        layer.use_ghost_computation = True

        _compute_linear_dot_product(layer, A, B, val_batch_size=val_bs)
        ghost_result = layer.weight.grad_dot_prod.float()

        ref = self._reference_weight_dot_product(A, B, val_bs)

        # bfloat16 intermediates cause ~3-5% relative error
        torch.testing.assert_close(ghost_result, ref, rtol=5e-2, atol=5.0)

    def test_ghost_matches_reference_val_gt1(self):
        """Ghost result should match reference for val_batch_size > 1."""
        d, p = 64, 64
        seq = 4
        train_bs = 5
        val_bs = 3
        total_bs = train_bs + val_bs

        layer = _make_linear(d, p, bias=False)
        A, B = _random_AB(total_bs, seq, d, p)

        layer.use_ghost_computation = True

        _compute_linear_dot_product(layer, A, B, val_batch_size=val_bs)
        ghost_result = layer.weight.grad_dot_prod.float()

        ref = self._reference_weight_dot_product(A, B, val_bs)

        # bfloat16 intermediates cause ~3-5% relative error
        torch.testing.assert_close(ghost_result, ref, rtol=5e-2, atol=5.0)


# ===========================================================================
# 3. Engine public API (prepare / aggregate / clear)
# ===========================================================================

class TestEnginePublicAPI:
    """The refactor removed optimizer.step monkey-patching and replaced it with
    explicit prepare_gradients / aggregate_and_log / clear_gradients calls."""

    @staticmethod
    def _make_simple_model():
        """Small linear model for testing."""
        model = nn.Linear(8, 4, bias=False)
        for p in model.parameters():
            p.initially_requires_grad = True
        return model

    def test_prepare_gradients_moves_train_grad(self):
        model = self._make_simple_model()
        engine = GradDotProdEngine.__new__(GradDotProdEngine)
        engine.module = model
        engine._grad_creation_locked = False
        engine.val_batch_size = 1
        engine.dot_product_log = []

        # Simulate accumulated train_grad
        for name, p in model.named_parameters():
            if p.initially_requires_grad:
                p.train_grad = torch.randn_like(p)

        engine.prepare_gradients()

        for name, p in model.named_parameters():
            if p.initially_requires_grad:
                assert p.grad is not None, f"{name} should have .grad set"

    def test_clear_gradients_removes_train_grad(self):
        model = self._make_simple_model()
        engine = GradDotProdEngine.__new__(GradDotProdEngine)
        engine.module = model
        engine._grad_creation_locked = True

        for p in model.parameters():
            p.train_grad = torch.randn_like(p)

        engine.clear_gradients()

        for p in model.parameters():
            assert not hasattr(p, "train_grad"), "train_grad should be removed"
        assert not engine._grad_creation_locked, "Lock should be released"

    def test_aggregate_and_log_sums_dot_products(self):
        model = self._make_simple_model()
        engine = GradDotProdEngine.__new__(GradDotProdEngine)
        engine.module = model
        engine.dot_product_log = []

        # Simulate per-parameter dot products
        for p in model.parameters():
            p.grad_dot_prod = torch.tensor([1.0, 2.0, 3.0])

        engine.aggregate_and_log()

        assert len(engine.dot_product_log) == 1
        torch.testing.assert_close(
            engine.dot_product_log[0],
            torch.tensor([1.0, 2.0, 3.0]),
        )

        # dot products should be cleaned up
        for p in model.parameters():
            assert not hasattr(p, "grad_dot_prod")


# ===========================================================================
# 4. Dummy bias in embedding layers
# ===========================================================================

class TestDummyBias:
    """Commit 49839a6 added _add_dummy_bias to embedding layers."""

    def test_dummy_bias_is_added(self):
        emb = nn.Embedding(100, 16)
        _add_dummy_bias(emb)

        assert hasattr(emb, "dummy_bias")
        assert emb.dummy_bias.shape == (1,)
        assert emb.dummy_bias.requires_grad is True

    def test_dummy_bias_does_not_change_output(self):
        emb = nn.Embedding(100, 16)
        ids = torch.tensor([1, 5, 10])
        out_before = emb(ids).clone()

        _add_dummy_bias(emb)
        out_after = emb(ids)

        torch.testing.assert_close(out_before, out_after)

    def test_dummy_bias_idempotent(self):
        emb = nn.Embedding(100, 16)
        _add_dummy_bias(emb)
        _add_dummy_bias(emb)  # should not error or duplicate

        assert emb.dummy_bias.shape == (1,)

    def test_embedding_weight_grad_disabled(self):
        emb = nn.Embedding(100, 16)
        _add_dummy_bias(emb)

        assert emb.weight.requires_grad is False
        assert emb.dummy_bias.initially_requires_grad is True

    def test_dummy_bias_produces_gradient(self):
        emb = nn.Embedding(100, 16)
        _add_dummy_bias(emb)
        ids = torch.tensor([1, 5, 10])
        out = emb(ids)
        loss = out.sum()
        loss.backward()

        assert emb.dummy_bias.grad is not None


# ===========================================================================
# 5. Gradient clipping regression
# ===========================================================================

class TestGradientClippingDisabled:
    """Verify that gradient clipping is commented out in the training loop,
    which is a behavioral change from the original code."""

    def test_grad_clip_is_active(self):
        """Verify that gradient clipping is enabled (not commented out)."""
        path = os.path.join(os.path.dirname(__file__), "..", "training_loop.py")
        with open(path) as f:
            lines = f.readlines()

        active_calls = []
        for line in lines:
            stripped = line.strip()
            if "clip_grad_norm_" in stripped and not stripped.startswith("#"):
                active_calls.append(stripped)

        assert len(active_calls) > 0, (
            "clip_grad_norm_ should be active but no uncommented call found"
        )


# ===========================================================================
# 6. Train-grad computation (unchanged logic)
# ===========================================================================

class TestTrainGradComputation:
    """Verify that _compute_linear_train_grad still produces the correct
    average gradient for the training portion of the batch."""

    def test_linear_train_grad_average(self):
        d, p = 8, 4
        seq = 3
        train_bs = 4
        val_bs = 1
        total_bs = train_bs + val_bs

        layer = _make_linear(d, p, bias=False)
        A, B = _random_AB(total_bs, seq, d, p)

        grad = _compute_linear_train_grad(layer, A, B, val_batch_size=val_bs)
        assert grad is not None

        # Manually compute expected average
        A_train = A[:train_bs]
        B_train = B[:train_bs]
        expected = torch.einsum("b...p,b...d->pd", B_train, A_train) / train_bs

        torch.testing.assert_close(grad, expected, rtol=1e-5, atol=1e-5)


# ===========================================================================
# 7. Engine attach / detach (no more monkey-patching)
# ===========================================================================

class TestEngineAttachDetach:
    """After the refactor, attach() should NOT override optimizer.step."""

    def test_attach_does_not_override_step(self):
        model = nn.Linear(8, 4, bias=False)
        for p in model.parameters():
            p.initially_requires_grad = True

        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        original_step = optimizer.step

        engine = GradDotProdEngine.__new__(GradDotProdEngine)
        engine.module = model
        engine.val_batch_size = 1
        engine.loss_reduction = "mean"
        engine.optimizer = None
        engine._grad_creation_locked = False
        engine.dot_product_log = []

        engine.attach(optimizer)

        # step should NOT be replaced
        assert optimizer.step == original_step or not hasattr(optimizer, "original_step"), (
            "attach() should no longer monkey-patch optimizer.step"
        )

    def test_detach_cleans_up(self):
        model = nn.Linear(8, 4, bias=False)
        for p in model.parameters():
            p.initially_requires_grad = True

        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        engine = GradDotProdEngine.__new__(GradDotProdEngine)
        engine.module = model
        engine.val_batch_size = 1
        engine.loss_reduction = "mean"
        engine._grad_creation_locked = False
        engine.dot_product_log = []
        engine.optimizer = optimizer

        engine.attach(optimizer)
        engine.detach()

        assert not hasattr(optimizer, "grad_dot_prod_engine")


# ===========================================================================
# 8. _create_or_accumulate_train_grad
# ===========================================================================

class TestCreateOrAccumulate:
    def test_creates_new(self):
        p = nn.Parameter(torch.zeros(3, 4))
        g = torch.ones(3, 4)
        _create_or_accumulate_train_grad(p, g)
        assert hasattr(p, "train_grad")
        torch.testing.assert_close(p.train_grad, g)

    def test_accumulates(self):
        p = nn.Parameter(torch.zeros(3, 4))
        g1 = torch.ones(3, 4)
        g2 = torch.ones(3, 4) * 2
        _create_or_accumulate_train_grad(p, g1)
        _create_or_accumulate_train_grad(p, g2)
        # g1 is mutated in-place (train_grad shares storage), so expected = 3
        expected = torch.ones(3, 4) * 3
        torch.testing.assert_close(p.train_grad, expected)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
