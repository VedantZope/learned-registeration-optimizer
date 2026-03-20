def test_scaffold_imports() -> None:
    import torch
    from lopt.models.update_net import UpdateNet
    from lopt.transforms import compose_displacements, identity_grid, integrate_velocity, warp_tensor

    model = UpdateNet(in_channels=4)
    assert model is not None
    assert torch is not None
    assert compose_displacements is not None
    assert identity_grid is not None
    assert integrate_velocity is not None
    assert warp_tensor is not None


def test_integrate_velocity_accepts_non_negative_steps() -> None:
    import torch
    from lopt.transforms.velocity import integrate_velocity

    velocity = torch.zeros(1, 4, 4, 4, 3)
    out = integrate_velocity(velocity, steps=0)
    assert out.shape == velocity.shape


def test_registration_state_holds_scale() -> None:
    import torch
    from lopt.registration.state import RegistrationState

    state = RegistrationState(
        fixed=torch.zeros(1, 1, 4, 4, 4),
        moved=torch.zeros(1, 1, 4, 4, 4),
        gradient=torch.zeros(1, 3, 4, 4, 4),
        previous_update=None,
        transform=torch.zeros(1, 3, 4, 4, 4),
        scale=4,
        iteration=0,
    )
    assert state.scale == 4


def test_zero_velocity_integrates_to_zero_displacement() -> None:
    import torch

    from lopt.transforms.velocity import integrate_velocity

    velocity = torch.zeros(1, 8, 8, 2)
    displacement = integrate_velocity(velocity, steps=4)
    torch.testing.assert_close(displacement, velocity)


def test_identity_composition_preserves_displacement() -> None:
    import torch

    from lopt.transforms.grid import compose_displacements

    warp = torch.zeros(1, 8, 8, 2)
    warp[..., 0] = 0.1
    identity = torch.zeros_like(warp)
    torch.testing.assert_close(compose_displacements(warp, identity), warp)
    torch.testing.assert_close(compose_displacements(identity, warp), warp)


def test_warp_tensor_with_zero_displacement_is_identity() -> None:
    import torch

    from lopt.transforms.grid import warp_tensor

    image = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
    displacement = torch.zeros(1, 4, 4, 2)
    warped = warp_tensor(image, displacement)
    torch.testing.assert_close(warped, image)


def test_small_constant_velocity_stays_close_after_integration() -> None:
    import torch

    from lopt.transforms.velocity import integrate_velocity

    velocity = torch.zeros(1, 8, 8, 2)
    velocity[..., 0] = 0.02
    displacement = integrate_velocity(velocity, steps=4)
    torch.testing.assert_close(displacement, velocity, atol=5e-3, rtol=5e-3)


def test_identity_composition_preserves_displacement_3d() -> None:
    import torch

    from lopt.transforms.grid import compose_displacements

    warp = torch.zeros(1, 4, 4, 4, 3)
    warp[..., 2] = -0.05
    identity = torch.zeros_like(warp)
    torch.testing.assert_close(compose_displacements(warp, identity), warp)
    torch.testing.assert_close(compose_displacements(identity, warp), warp)


def test_zero_displacement_warp_is_identity_3d() -> None:
    import torch

    from lopt.transforms.grid import warp_tensor

    image = torch.arange(64, dtype=torch.float32).reshape(1, 1, 4, 4, 4)
    displacement = torch.zeros(1, 4, 4, 4, 3)
    warped = warp_tensor(image, displacement)
    torch.testing.assert_close(warped, image)


def test_recursive_composition_matches_self_composition_base_cases() -> None:
    import torch

    from lopt.registration import compose_update_recursive
    from lopt.transforms import compose_displacements

    update = torch.zeros(1, 8, 8, 2)
    update[..., 0] = 0.02

    once = compose_update_recursive(update, 1)
    twice = compose_update_recursive(update, 2)

    torch.testing.assert_close(once, update)
    torch.testing.assert_close(twice, compose_displacements(update, update))
