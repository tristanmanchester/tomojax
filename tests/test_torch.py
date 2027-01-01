import jax
import jax.dlpack
import numpy as np
import pytest

import tomojax as tj

torch = pytest.importorskip("torch")
Projector = pytest.importorskip("tomojax.torch").Projector

pytestmark = pytest.mark.gpu


def geometry(kind):
    grid = tj.Grid(3, 4, 2, 0.8, 1.1, 1.3)
    detector = tj.Detector(5, 3, 0.9, 1.2, (0.2, -0.1))
    if kind == "axial":
        grid = tj.Grid(3, 4, 4, 0.8, 1.1, 1.3)
        detector = tj.Detector(5, 4, 0.9, 1.3, (0.2, 0))
    angles = [7.0, 41.0, 93.0]
    if kind in {"slice", "fan"}:
        grid = tj.Grid(3, 4, 1, 0.8, 1.1, 1.3)
        detector = tj.Detector(5, 1, 0.9, 1.3)
    if kind in {"cone", "fan"}:
        return tj.ConeGeometry(grid, detector, angles, tj.ConeBeam(15.0, 25.0))
    if kind == "lamino":
        return tj.LaminographyGeometry(grid, detector, angles, tilt=25)
    return tj.ParallelGeometry(grid, detector, angles)


@pytest.mark.parametrize("kind", ["parallel", "cone", "lamino", "axial", "slice"])
@pytest.mark.filterwarnings("ignore:Input #0 requires gradient and is not a double precision")
def test_matched_autograd(kind, monkeypatch):
    if kind == "axial":
        monkeypatch.setenv("TOMOJAX_CUDA_KERNELS", "1")
    geom = geometry(kind)
    operator = Projector(geom)
    torch.manual_seed(3)
    x = torch.rand(operator.volume_shape, device="cuda", requires_grad=True)
    y = torch.rand(operator.projection_shape, device="cuda", requires_grad=True)
    if kind == "slice":
        x, y = x.squeeze(0), y.squeeze(1)
    projected, transposed = operator(x), operator.adjoint(y)
    expected = tj.project(geom, jax.dlpack.from_dlpack(x.detach(), copy=False))
    np.testing.assert_allclose(projected.detach().cpu(), np.asarray(expected), rtol=2e-6, atol=2e-6)
    torch.testing.assert_close((projected * y).sum(), (x * transposed).sum(), rtol=2e-6, atol=2e-6)
    # CUDA projectors use float32: choose perturbations above FP32 rounding.
    for function, value in [(operator, x), (operator.adjoint, y)]:
        assert torch.autograd.gradcheck(function, (value,), eps=1e-2, atol=2e-4, rtol=2e-3)
    gradient = torch.autograd.grad(projected.square().sum() / 2, x, create_graph=True)[0]
    hessian_ones = torch.autograd.grad(gradient.sum(), x)[0]
    torch.testing.assert_close(hessian_ones, operator.adjoint(operator(torch.ones_like(x))))


def test_dlpack_shares_storage_and_respects_torch_stream(monkeypatch):
    incoming, outgoing = [], []
    from_torch, from_jax = jax.dlpack.from_dlpack, torch.utils.dlpack.from_dlpack

    def import_tensor(value, **kwargs):
        array = from_torch(value, **kwargs)
        incoming.append((value.data_ptr(), array.unsafe_buffer_pointer()))
        return array

    def export_array(array):
        value = from_jax(array)
        outgoing.append((array.unsafe_buffer_pointer(), value.data_ptr()))
        return value

    monkeypatch.setattr(jax.dlpack, "from_dlpack", import_tensor)
    monkeypatch.setattr(torch.utils.dlpack, "from_dlpack", export_array)
    operator = Projector(geometry("cone"))
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.ones(operator.volume_shape, device="cuda", requires_grad=True)
        y = operator(x * 2)
        y.sum().backward()  # backward's expanded gradient must be materialized
        actual = y * 3
    stream.synchronize()
    expected = operator(torch.full_like(x, 2)) * 3
    torch.testing.assert_close(actual, expected)
    assert incoming and outgoing
    assert all(a == b for a, b in incoming + outgoing)
    with pytest.raises(ValueError, match="contiguous"):
        operator(torch.zeros(3, 4, 2, device="cuda").permute(2, 1, 0))
    with pytest.raises(ValueError, match="float32"):
        operator(x.double())


@pytest.mark.parametrize("kind", ["slice", "fan", "lamino", "cone"])
def test_deepinv_batch_matches_projector_and_autograd(kind):
    dinv = pytest.importorskip("deepinv")
    torch.manual_seed(7)
    operator = Projector(geometry(kind))
    physics = operator.as_deepinv(noise_model=dinv.physics.GaussianNoise(sigma=0.01))
    assert isinstance(physics, dinv.physics.LinearPhysics)
    single = kind in {"slice", "fan"}
    shape = operator.volume_shape[1:] if single else operator.volume_shape
    x = torch.randn(2, 3, *shape, device="cuda", requires_grad=True)
    y = physics.A(x)
    expected = torch.stack([operator(a) for a in x.flatten(0, 1)]).unflatten(0, (2, 3))
    if not single:
        expected = expected.transpose(-3, -2)
    torch.testing.assert_close(y, expected)
    assert not torch.equal(physics(x), y)
    # A packed sinogram may have a non-aligned stride between channels.
    probe = torch.randn(y.shape, device="cuda", requires_grad=True)
    back = physics.A_adjoint(probe)
    torch.testing.assert_close(back, torch.autograd.grad(y, x, probe)[0])
    torch.testing.assert_close(torch.autograd.grad(back, probe, x)[0], y)
    torch.testing.assert_close(physics.A(x[:1, :1].expand(2, 3, *shape)), y[:1, :1].expand_as(y))
    assert physics.adjointness_test(x, num_samples=4) < 1e-5
    assert physics.adjointness_test(num_samples=4, device="cuda") < 1e-5


def test_deepinv_single_fan_beam_accepts_strided_sinogram():
    pytest.importorskip("deepinv")
    operator = Projector(geometry("fan"))
    physics = operator.as_deepinv()
    x = torch.rand(1, 1, 4, 3, device="cuda")
    y = operator(x[0, 0])
    torch.testing.assert_close(physics(x)[0, 0], y)
    expected = operator.adjoint(y)
    # Taking every other view from a sinogram leaves a noncontiguous input.
    strided = y.repeat_interleave(2, dim=0)[::2]
    torch.testing.assert_close(physics.A_adjoint(strided[None, None])[0, 0], expected)
    torch.testing.assert_close(physics.A_adjoint_A(x)[0, 0], expected)
    with pytest.raises(ValueError, match="batch and channel"):
        physics.A(x[0])


@pytest.mark.parametrize("kind", ["parallel", "cone", "lamino", "slice", "fan"])
def test_pose_gradients_match_scan_and_reference(kind):
    torch.manual_seed(23)
    geom = geometry(kind)
    op = Projector(geom)
    q = torch.tensor(
        [
            [1.1, -0.5, 0.6, 0.13, -0.19, 0.11],
            [0.7, 0.8, -1.2, -0.17, 0.07, -0.1],
            [-1.4, -0.4, 0.3, 0.2, 0.23, -0.15],
        ],
        device="cuda",
        requires_grad=True,
    )
    scan = tj.Scan(np.zeros(op.projection_shape, np.float32), geom)
    fixed = Projector(scan.with_poses(q.detach().cpu().numpy()).geometry)
    single = kind in {"slice", "fan"}
    x = torch.randn(op.volume_shape, device="cuda", requires_grad=True)
    y = torch.randn(op.projection_shape, device="cuda", requires_grad=True)
    if single:
        x, y = x[0], y[:, 0]
    ax, aty = op(x, poses=q), op.adjoint(y, poses=q)
    torch.testing.assert_close(ax, fixed(x), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(aty, fixed.adjoint(y), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close((ax * y).sum(), (x * aty).sum(), rtol=1e-5, atol=1e-5)
    dx, dq = torch.autograd.grad(ax, (x, q), y)
    dy, da = torch.autograd.grad(aty, (y, q), x)
    torch.testing.assert_close(dx, aty)
    torch.testing.assert_close(dy, ax)
    torch.testing.assert_close(dq, da)
    # Differentiate the independent Euler formula and the JAX ray model.
    # Small changes to distant source coordinates lose precision in FP32
    # finite differences of cone projections.
    import jax.numpy as jnp

    from tests._pose_reference import pose_update
    from tomojax.core import cone
    from tomojax.forward import project_joseph
    from tomojax.geometry import stack_view_poses

    nominal = stack_view_poses(geom, len(q))
    volume = jnp.asarray(x.detach().cpu().numpy()).reshape(op.volume_shape)
    probe = jnp.asarray(y.detach().cpu().numpy()).reshape(op.projection_shape)

    def loss(params):
        params = params.at[:, :3].set(jnp.deg2rad(params[:, :3]))
        matrices = jax.vmap(pose_update)(nominal, params)
        grid, det = geom.grid, geom.detector
        if kind in {"cone", "fan"}:
            coeff = cone.cone_coefficients(matrices, grid, det, geom.beam)
            result = cone.cone_project(volume, coeff, grid, det, backend="jax")
        else:
            result = project_joseph(volume, matrices, grid, det)
        return jnp.sum(probe * result)

    with jax.default_matmul_precision("highest"):
        reference = jax.jit(jax.grad(loss))(jnp.asarray(q.detach().cpu().numpy()))
    np.testing.assert_allclose(dq.cpu().numpy(), np.asarray(reference), atol=5e-5, rtol=1e-4)


def test_unaligned_contiguous_views_are_rejected_before_dlpack():
    op = Projector(geometry("slice"))
    x = torch.ones(13, device="cuda")[1:].view(4, 3)
    y = torch.ones(16, device="cuda")[1:].view(3, 5)
    poses = torch.zeros(19, device="cuda")[1:].view(3, 6)
    for apply, values in ((op, x), (op.adjoint, y)):
        with pytest.raises(ValueError, match="16-byte"):
            apply(values)
        with pytest.raises(ValueError, match="16-byte"):
            apply(values.clone(), poses=poses)


def test_pose_validation_and_version_checks():
    op = Projector(geometry("slice"))
    x = torch.ones(4, 3, device="cuda")
    q = torch.zeros(3, 6, device="cuda", requires_grad=True)
    with pytest.raises(ValueError, match="shape"):
        op(x, poses=q[:2])
    with pytest.raises(ValueError, match="shape"):
        op.adjoint(x, poses=q)
    with pytest.raises(ValueError, match="float32"):
        op(x, poses=q.double())
    z = op(x, poses=q)
    x.add_(1)
    with pytest.raises(RuntimeError, match="modified"):
        z.sum().backward()


def test_fixed_pose_table_backward_only_needs_the_table():
    op = Projector(geometry("slice"))
    q = torch.randn(3, 6, device="cuda")
    x = torch.randn(4, 3, device="cuda", requires_grad=True)
    y = op(x, poses=q)
    with torch.no_grad():
        x.zero_()
    probe = torch.randn_like(y)
    torch.testing.assert_close(torch.autograd.grad(y, x, probe)[0], op.adjoint(probe, poses=q))
    y = op(x, poses=q)
    q.add_(1)
    with pytest.raises(RuntimeError, match="modified"):
        y.sum().backward()


def test_deepinv_poses_share_gradients_across_batch_and_channels():
    pytest.importorskip("deepinv")
    torch.manual_seed(10)
    op = Projector(geometry("slice"))
    q = torch.randn(3, 6, device="cuda", requires_grad=True)
    x = torch.randn(2, 2, 4, 3, device="cuda")
    physics = op.as_deepinv(poses=q)
    loss = physics.A_adjoint_A(x).sum()
    expected = sum(op.adjoint(op(v, poses=q), poses=q).sum() for v in x.flatten(0, 1))
    torch.testing.assert_close(torch.autograd.grad(loss, q)[0], torch.autograd.grad(expected, q)[0])
    torch.testing.assert_close(physics.A(x, poses=None), op.as_deepinv().A(x))


def test_dynamic_poses_compose_on_a_rolled_scan():
    from dataclasses import replace

    geom = replace(geometry("parallel"), detector_roll=13.0)
    scan = tj.Scan(np.zeros((3, 3, 5), np.float32), geom)
    initial = np.zeros((3, 6), np.float32)
    initial[:, 3] = [-0.2, 0.1, 0.25]
    initial[:, 2] = [1.0, -0.5, 0.25]
    op = Projector(scan.with_poses(initial).geometry)
    q = torch.zeros(3, 6, device="cuda")
    x = torch.arange(24, device="cuda", dtype=torch.float32).reshape(op.volume_shape)
    for shift in (0.0, 0.3):
        q[:, 3] = shift
        fixed = Projector(scan.with_poses(initial + q.cpu().numpy()).geometry)
        torch.testing.assert_close(op(x, poses=q), fixed(x), atol=1e-4, rtol=2e-5)


def test_segmented_cone_pose_derivative_matches_perturbed_orbits():
    from dataclasses import replace

    from tomojax.geometry import ConeSegments

    base = geometry("cone")
    second = replace(base.beam, source_height=1.5, detector_roll=7.0)
    segments = (replace(base, angles=[11.0]), replace(base, angles=[24.0, 71.0], beam=second))
    op = Projector(ConeSegments(segments))
    torch.manual_seed(81)
    x = torch.randn(op.volume_shape, device="cuda")
    y = torch.randn(op.projection_shape, device="cuda")
    q = (0.1 * torch.randn(3, 6, device="cuda")).requires_grad_()
    direction = torch.tensor(
        [[3, -4, 1, 0.1, 0.2, 0.3], [1, 2, 3, -0.1, 0.2, -0.4], [2, -3, 5, 0.2, -0.3, -0.1]],
        device="cuda",
    )
    # Differentiate the transpose. Perturb each fixed orbit independently in the
    # forward direction, keeping the displacement below a thousandth of a voxel.
    gradient = torch.autograd.grad(op.adjoint(y, poses=q), q, x)[0]
    step = 0.002
    scores = []
    for sign in (-1, 1):
        table = (q.detach() + sign * step * direction).cpu().numpy()
        images = []
        for segment, poses in zip(segments, np.split(table, [1]), strict=True):
            scan = tj.Scan(np.zeros((len(poses), 3, 5), np.float32), segment)
            images.append(Projector(scan.with_poses(poses).geometry)(x))
        scores.append((torch.cat(images) * y).sum((1, 2)))
    difference = (scores[1] - scores[0]) / (2 * step)
    torch.testing.assert_close((gradient * direction).sum(1), difference, atol=0.005, rtol=0.001)
