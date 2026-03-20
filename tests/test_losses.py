import torch

from lopt.losses import dice_loss, get_loss_fn, local_ncc_loss, mse_loss, soft_dice_score, ssd_loss


def test_mse_and_ssd_match() -> None:
    fixed = torch.tensor([[[[0.0, 1.0], [1.0, 0.0]]]])
    moved = torch.tensor([[[[0.0, 0.0], [1.0, 1.0]]]])
    torch.testing.assert_close(mse_loss(fixed, moved), ssd_loss(fixed, moved))


def test_local_ncc_prefers_identical_images() -> None:
    fixed = torch.rand(1, 1, 16, 16)
    identical = fixed.clone()
    shifted = torch.roll(fixed, shifts=2, dims=-1)

    identical_loss = local_ncc_loss(fixed, identical, window_size=5)
    shifted_loss = local_ncc_loss(fixed, shifted, window_size=5)

    assert identical_loss < shifted_loss


def test_soft_dice_score_and_loss() -> None:
    fixed = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]])
    moved_same = fixed.clone()
    moved_diff = 1.0 - fixed

    same_score = soft_dice_score(fixed, moved_same)
    diff_score = soft_dice_score(fixed, moved_diff)

    assert same_score > diff_score
    torch.testing.assert_close(dice_loss(fixed, moved_same), torch.tensor(0.0), atol=1e-4, rtol=1e-4)


def test_get_loss_fn_resolves_supported_losses() -> None:
    fixed = torch.rand(1, 1, 8, 8)
    moved = torch.rand(1, 1, 8, 8)

    for name in ("ssd", "mse", "ncc", "dice"):
        loss_fn = get_loss_fn(name)
        loss = loss_fn(fixed, moved)
        assert torch.is_tensor(loss)
        assert loss.ndim == 0
