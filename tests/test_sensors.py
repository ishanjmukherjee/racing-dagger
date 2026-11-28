import math

import numpy as np
import pytest
import torch

from racing_dagger.sensors import RayConfig, RaySensor, cast_rays
from racing_dagger.tracking import Tracker, TrackTensors
from racing_dagger.tracks import Track, TrackConfig, TrackSet, generate_split

F64 = torch.float64
RADIUS = 50.0
WIDTH = 8.0


def circle_track(radius=RADIUS, width=WIDTH, spacing=0.5) -> Track:
    """An exact counterclockwise circle, so ray distances have closed forms."""
    n = int(round(2 * math.pi * radius / spacing))
    theta = 2 * math.pi * np.arange(n) / n
    centerline = radius * np.stack([np.cos(theta), np.sin(theta)], axis=1)
    tangent = np.stack([-np.sin(theta), np.cos(theta)], axis=1)
    normal = -np.stack([np.cos(theta), np.sin(theta)], axis=1)
    return Track(
        control=centerline[::40],
        width=width,
        centerline=centerline,
        tangent=tangent,
        normal=normal,
        curvature=np.full(n, 1 / radius),
        length=2 * math.pi * radius,
    )


def tensors(tracks: list[Track]) -> TrackTensors:
    return TrackTensors.from_track_set(TrackSet(tracks, TrackConfig(), "train", 0), dtype=F64)


def annulus_distance(origin, direction, inner, outer):
    """First crossing of the ring between radii ``inner`` and ``outer`` from a point inside it.

    Returns the distance, the radius of the circle it crosses, and the inner
    circle's discriminant, which is near zero for rays that graze it.
    """
    b = np.sum(origin * direction, axis=-1)
    c_out = np.sum(origin**2, axis=-1) - outer**2
    t_out = -b + np.sqrt(b**2 - c_out)
    c_in = np.sum(origin**2, axis=-1) - inner**2
    disc_in = b**2 - c_in
    t_in = np.where(disc_in >= 0, -b - np.sqrt(np.maximum(disc_in, 0)), np.inf)
    t_in = np.where(t_in >= 0, t_in, np.inf)
    radius = np.where(t_in < t_out, inner, outer)
    return np.minimum(t_in, t_out), radius, disc_in


@pytest.fixture(scope="module")
def circle():
    t = tensors([circle_track()])
    return t, Tracker(t, 1.0), RaySensor(t)


@pytest.fixture(scope="module")
def real():
    t = tensors(generate_split("train", 6, 0, TrackConfig())[0].tracks)
    return t, Tracker(t, 1.0)


def read_at(tracker, sensor, track_id, s, lateral, offset):
    pos, heading = tracker.pose_at(track_id, s, lateral, offset)
    where = tracker.locate(track_id, pos, heading)
    return pos, heading, sensor.read(track_id, where.index, pos, heading)


def test_default_angles():
    angles = RayConfig().angles(dtype=F64)
    torch.testing.assert_close(angles, torch.linspace(-math.pi / 2, math.pi / 2, 9, dtype=F64))
    full = RayConfig(n_rays=4, fov=2 * math.pi).angles(dtype=F64)
    torch.testing.assert_close(full, torch.tensor([-math.pi, -math.pi / 2, 0, math.pi / 2], dtype=F64))
    assert RayConfig(n_rays=1).angles().tolist() == [0.0]


def test_cast_rays_on_a_single_segment():
    origin = torch.zeros(1, 2, dtype=F64)
    a = torch.tensor([[[2.0, -1.0]]], dtype=F64)
    b = torch.tensor([[[2.0, 1.0]]], dtype=F64)
    rays = [(2.0, 0.0), (2.0, 0.5), (2.0, 2.0), (-1.0, 0.0), (0.0, 1.0)]
    direction = torch.tensor([rays], dtype=F64)
    direction = direction / torch.linalg.norm(direction, dim=-1, keepdim=True)
    dist = cast_rays(origin, direction, a, b, max_range=10.0)
    # Straight on: 2 m. Toward (2, 0.5): sqrt(4.25) m. Toward (2, 2), past the
    # segment's end, away from it, or parallel to it: no hit, so max range.
    expected = torch.tensor([[2.0, math.sqrt(4.25), 10.0, 10.0, 10.0]], dtype=F64)
    torch.testing.assert_close(dist, expected)


def test_perpendicular_rays_read_distance_to_each_edge(circle):
    tracks, tracker, sensor = circle
    lateral = torch.tensor([-3.0, -1.0, 0.0, 1.5, 3.5], dtype=F64)
    track_id = torch.zeros(5, dtype=torch.long)
    s = torch.linspace(0, 200, 5, dtype=F64)
    _, _, dist = read_at(tracker, sensor, track_id, s, lateral, 0.0)
    # Rays at -90 and +90 degrees point radially, at the right and left edges.
    torch.testing.assert_close(dist[:, 0], WIDTH / 2 + lateral, rtol=0, atol=1e-9)
    torch.testing.assert_close(dist[:, -1], WIDTH / 2 - lateral, rtol=0, atol=1e-9)


def test_matches_exact_ring_geometry(circle):
    tracks, tracker, sensor = circle
    gen = torch.Generator().manual_seed(0)
    n = 300
    track_id = torch.zeros(n, dtype=torch.long)
    s = torch.rand(n, generator=gen, dtype=F64) * tracks.length[0]
    lateral = (torch.rand(n, generator=gen, dtype=F64) - 0.5) * 7.0
    offset = (torch.rand(n, generator=gen, dtype=F64) - 0.5) * 1.6
    pos, heading, dist = read_at(tracker, sensor, track_id, s, lateral, offset)

    angle = (heading[:, None] + sensor.angles[None, :]).numpy()
    direction = np.stack([np.cos(angle), np.sin(angle)], axis=-1)
    origin = np.broadcast_to(pos.numpy()[:, None, :], direction.shape)
    exact, radius, disc_in = annulus_distance(origin, direction, RADIUS - WIDTH / 2, RADIUS + WIDTH / 2)

    # The edges are polygons inscribed in the circles, so they sit inside each
    # circle by at most a sagitta, under 1 mm. Along a ray that meets the
    # circle at a shallow angle, that gap stretches by 1 / sin(angle). Rays
    # that barely graze the inner circle may slip past its polygon entirely.
    n = tracks.n_points[0].item()
    sagitta = radius * (1 - math.cos(math.pi / n))
    hit = origin + exact[..., None] * direction
    sin_incidence = np.abs(np.sum(direction * hit, axis=-1)) / radius
    tolerance = np.where(exact < 30.0, 1.05 * sagitta / np.maximum(sin_incidence, 1e-3), 1e-9) + 1e-6
    grazing = np.abs(disc_in) < 0.5
    error = np.abs(dist.numpy() - np.minimum(exact, 30.0))
    assert np.all(error[~grazing] <= tolerance[~grazing])
    assert np.median(error[~grazing]) < 1e-3
    assert (~grazing).mean() > 0.95


def test_rays_saturate_at_max_range(circle):
    tracks, tracker, _ = circle
    sensor = RaySensor(tracks, RayConfig(max_range=5.0))
    track_id = torch.zeros(1, dtype=torch.long)
    _, _, dist = read_at(tracker, sensor, track_id, torch.zeros(1, dtype=F64), 0.0, 0.0)
    # Straight ahead from the centerline the outer edge is about 20 m away;
    # the side edges are 4 m away, within range.
    assert dist[0, 4].item() == 5.0
    assert dist[0, 0].item() == pytest.approx(WIDTH / 2) and dist[0, -1].item() == pytest.approx(WIDTH / 2)


def test_window_search_matches_full_search(real):
    tracks, tracker = real
    sensor = RaySensor(tracks)
    full = RaySensor(tracks, extra_points=tracks.max_points)
    gen = torch.Generator().manual_seed(1)
    n = 120
    track_id = torch.randint(0, tracks.n_tracks, (n,), generator=gen)
    s = torch.rand(n, generator=gen, dtype=F64) * tracks.length[track_id]
    lateral = (torch.rand(n, generator=gen, dtype=F64) - 0.5) * 7.0
    offset = (torch.rand(n, generator=gen, dtype=F64) - 0.5) * 2.0
    pos, heading = tracker.pose_at(track_id, s, lateral, offset)
    index = tracker.locate(track_id, pos, heading).index
    torch.testing.assert_close(
        sensor.read(track_id, index, pos, heading), full.read(track_id, index, pos, heading), rtol=0, atol=0
    )


def test_window_size_with_committed_track_config(real):
    tracks, _ = real
    sensor = RaySensor(tracks)
    kappa = tracks.curvature.abs().amax().item()
    needed = 30.0 / (1 - kappa * WIDTH / 2) / tracks.ds.min().item()
    assert needed <= sensor.window <= needed + 4


def test_readings_are_positive_and_bounded_on_real_tracks(real):
    tracks, tracker = real
    sensor = RaySensor(tracks)
    track_id = torch.arange(tracks.n_tracks).repeat_interleave(50)
    s = torch.linspace(0, 1, 50, dtype=F64).repeat(tracks.n_tracks) * tracks.length[track_id]
    _, _, dist = read_at(tracker, sensor, track_id, s, 0.0, 0.0)
    assert dist.min() > 0 and dist.max() <= 30.0
    # From the centerline, the rays at -90 and +90 degrees hit the edges at
    # about half the width; curvature shifts them by a few centimeters.
    torch.testing.assert_close(dist[:, 0], torch.full_like(dist[:, 0], WIDTH / 2), rtol=0, atol=0.2)
    torch.testing.assert_close(dist[:, -1], torch.full_like(dist[:, -1], WIDTH / 2), rtol=0, atol=0.2)


def test_batch_rows_are_independent(real):
    tracks, tracker = real
    sensor = RaySensor(tracks)
    n = tracks.n_tracks
    track_id = torch.arange(n)
    s = 0.37 * tracks.length
    pos, heading = tracker.pose_at(track_id, s, 1.0, 0.3)
    index = tracker.locate(track_id, pos, heading).index
    batch = sensor.read(track_id, index, pos, heading)
    for i in range(n):
        one = sensor.read(track_id[i : i + 1], index[i : i + 1], pos[i : i + 1], heading[i : i + 1])
        torch.testing.assert_close(one[0], batch[i], rtol=0, atol=0)


def test_float32_matches_float64():
    track_list = generate_split("train", 3, 0, TrackConfig())[0].tracks
    set_ = TrackSet(track_list, TrackConfig(), "train", 0)
    out = []
    for dtype in (torch.float32, F64):
        t = TrackTensors.from_track_set(set_, dtype=dtype)
        tracker, sensor = Tracker(t, 1.0), RaySensor(t)
        track_id = torch.arange(3).repeat_interleave(20)
        s = torch.linspace(0, 1, 20, dtype=dtype).repeat(3) * t.length[track_id]
        out.append(read_at(tracker, sensor, track_id, s, 1.5, 0.2)[2])
    assert out[0].dtype == torch.float32
    assert (out[0].double() - out[1]).abs().max() < 1e-3


def test_config_validation():
    with pytest.raises(ValueError):
        RayConfig(n_rays=0)
    with pytest.raises(ValueError):
        RayConfig(fov=7.0)
    with pytest.raises(ValueError):
        RayConfig(max_range=0.0)


@pytest.mark.parametrize("dtype", [torch.float32, F64])
def test_ray_through_a_shared_vertex_does_not_leak(dtype):
    """A ray aimed exactly at the joint between two segments still hits the edge."""
    # Two segments meeting at an awkward far-from-origin vertex, so rounding
    # in u is not exactly zero.
    v = torch.tensor([317.3, -211.9], dtype=dtype)
    a = torch.stack([v + torch.tensor([-0.31, 0.39], dtype=dtype), v])[None]
    b = torch.stack([v, v + torch.tensor([0.29, 0.41], dtype=dtype)])[None]
    origins = v + torch.randn(64, 2, generator=torch.Generator().manual_seed(0), dtype=dtype) * 3 - torch.tensor([0.0, 5.0], dtype=dtype)
    to_vertex = v - origins
    dist_true = torch.linalg.norm(to_vertex, dim=-1)
    direction = (to_vertex / dist_true[:, None])[:, None, :]
    dist = cast_rays(origins, direction, a.expand(64, -1, -1), b.expand(64, -1, -1), max_range=100.0)
    torch.testing.assert_close(dist[:, 0], dist_true, rtol=0, atol=1e-3 if dtype == torch.float32 else 1e-9)
