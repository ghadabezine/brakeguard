"""The BrakeGuard architecture itself, built from scratch (no trained weights)."""
import numpy as np
import pytest
import torch

B, WINDOW, N_FEAT, N_CLASSES, VOCAB = 8, 64, 17, 6, 307


@pytest.fixture
def make(demo):
    def _make(kind="brakeguard", vocab=VOCAB):
        torch.manual_seed(0)
        return demo["SeqModel"](kind, N_FEAT, N_CLASSES, vocab=vocab)
    return _make


def batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, WINDOW, N_FEAT, generator=g), torch.randint(1, VOCAB, (B, WINDOW), generator=g)


def test_output_shapes(make):
    logits, alpha, frame_logits = make().eval()(*batch())
    assert logits.shape == (B, N_CLASSES)
    assert alpha.shape == (B, WINDOW)
    assert frame_logits.shape == (B, WINDOW)


def test_attention_is_a_distribution_over_frames(make):
    _, alpha, _ = make().eval()(*batch())
    assert (alpha >= 0).all()
    assert torch.allclose(alpha.sum(1), torch.ones(B), atol=1e-5)


def test_parameter_count_matches_the_report(make):
    n = sum(p.numel() for p in make().parameters())
    n_no_id = sum(p.numel() for p in make(vocab=0).parameters())
    assert 115_000 <= n <= 125_000        # report: about 120 K parameters
    assert 105_000 <= n_no_id <= 115_000  # report: about 110 K without the CAN-ID embedding (E4, E6)


def test_same_seed_gives_the_same_model(make):
    a, b = make(), make()
    assert all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))


def test_joint_loss_decreases_when_training_on_one_batch(make):
    # Sanity check of the training objective: CE on the window class + 0.5 x BCE on the frame labels.
    model = make().train()
    x, ids = batch()
    y = torch.arange(B) % N_CLASSES
    fy = (torch.rand(B, WINDOW, generator=torch.Generator().manual_seed(1)) < 0.3).float() * (y > 0)[:, None]
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)

    def loss():
        logits, _, fl = model(x, ids)
        return (torch.nn.functional.cross_entropy(logits, y)
                + 0.5 * torch.nn.functional.binary_cross_entropy_with_logits(fl, fy))

    first = loss().item()
    for _ in range(60):
        opt.zero_grad()
        l = loss()
        l.backward()
        opt.step()
    assert l.item() < 0.5 * first


@pytest.mark.parametrize("kind", ["cnn", "bilstm", "cnn_bilstm", "transformer", "brakeguard_noaux"])
def test_comparison_models_share_the_interface(make, kind):
    logits, _, _ = make(kind).eval()(*batch())
    assert logits.shape == (B, N_CLASSES)
