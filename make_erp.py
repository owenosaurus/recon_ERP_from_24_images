from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache, partial
from itertools import combinations
from pathlib import Path

sys.dont_write_bytecode = True
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
flags = os.environ.get("XLA_FLAGS", "").split()
if not any(flag.startswith("--xla_gpu_exclude_nondeterministic_ops=") for flag in flags):
    os.environ["XLA_FLAGS"] = " ".join([*flags, "--xla_gpu_exclude_nondeterministic_ops=true"])

import cv2
import jax
import jax.numpy as jnp
import jaxlib
import numpy as np
from scipy.linalg import eigh, svd
from scipy.spatial.transform import Rotation

from common import capture_plan, pose_to_R, rot_y

jax.config.update("jax_default_matmul_precision", "highest")


CUDA_SOURCE = Path(__file__).with_name("erp_render.cu")
BUILD_DIR = Path(os.environ.get("ERP_BUILD_DIR", CUDA_SOURCE.parent / ".erp_build")).resolve()


HFOV_MIDPOINT_DEG = 74.5
RANSAC_HYPOTHESES = 1024
ERP_WIDTH = 2048
MAX_FEATURES = 2500
FEATURE_WIDTH = 864
MATCH_RATIO = .8
MIN_INLIERS = 12
FEATURE_BA_POINTS_PER_PAIR = 200
FEATURE_GN_STEPS = 24
SEED = 94
PHOTO_TARGET_CAPACITY = 4


@dataclass(frozen=True)
class OrinBatches:
    pairs: int = 8
    match_rows: int = 1280   # descriptor-matrix tile: 1280 query x 2560 candidate features per tensor-core matmul
    match_cols: int = 2560
    photo_points: int = 256
    views: int = 4
    candidates: int = 8


ORIN = OrinBatches()
RANSAC_CAPACITY = 1024


@dataclass(frozen=True)
class SolverConfig:
    widths: tuple[int, ...] = (128, 256, 512)
    steps: tuple[int, ...] = (80, 60, 40)
    samples_per_edge: int = 192
    graph_grid: int = 40
    min_overlap_samples: int = 12
    overlap_margin: float = .90
    max_correction_deg: float = 10.0
    lr: float = .04
    prior_weight: float = .001
    exposure_weight: float = .0005
    visibility_weight: float = .2
    robust_epsilon: float = .01


SOLVER = SolverConfig()


@dataclass
class Observations:
    source: jax.Array
    uv: jax.Array
    valid: jax.Array


@dataclass
class FeaturePoses:
    rotations: np.ndarray
    connected: list[int]
    hfov: float


@partial(jax.jit, static_argnames=("dtype",))
def normalize_rgb(pixels, dtype):
    return pixels.astype(dtype) / 255


def _bilinear_location(size, grid):
    height, width = size
    x = jnp.clip((grid[..., 0] + 1) * (jnp.asarray(width, grid.dtype) * .5) - .5, 0, width - 1)
    y = jnp.clip((grid[..., 1] + 1) * (jnp.asarray(height, grid.dtype) * .5) - .5, 0, height - 1)
    left, top = x.astype(jnp.int32), y.astype(jnp.int32)
    return left, top, (x - left)[..., None], (y - top)[..., None]


def _bilinear_texels(images, size, left, top, batch):
    height, width = size
    right, bottom = jnp.minimum(left + 1, width - 1), jnp.minimum(top + 1, height - 1)
    if batch is None:
        batch = jnp.arange(len(images)).reshape((-1,) + (1,) * (left.ndim - 1))
    return images[batch, top, left], images[batch, top, right], images[batch, bottom, left], images[batch, bottom, right]


def _bilinear_blend(texels, u, v):
    north = texels[0] * (1 - u) + texels[1] * u
    south = texels[2] * (1 - u) + texels[3] * u
    return north * (1 - v) + south * v


def border_bilinear(images, size, grid, batch=None):
    left, top, u, v = _bilinear_location(size, grid)
    return _bilinear_blend(_bilinear_texels(images, size, left, top, batch), u, v)


@partial(jax.jit, static_argnames=("size",))
def resize_area(images, size):
    values = images
    for axis, count in ((-1, size[1]), (-2, size[0])):
        values = jnp.swapaxes(values, axis, -1)
        length = values.shape[-1]
        if length % count == 0:
            values = values.reshape(*values.shape[:-1], count, length // count).mean(-1, dtype=values.dtype)
        else:
            i = np.arange(count)
            start, end = i * length // count, ((i + 1) * length + count - 1) // count
            indices = start[:, None] + np.arange((end - start).max())
            weights = jnp.asarray(indices < end[:, None])
            values = jnp.sum(jnp.take(values, np.minimum(indices, length - 1), axis=-1) * weights, -1,
                             dtype=values.dtype) / jnp.asarray(end - start, values.dtype)
        values = jnp.swapaxes(values, axis, -1)
    return values.astype(images.dtype)


def _blocks(array, width, axis=0):
    shape = array.shape
    return jnp.moveaxis(array.reshape(*shape[:axis], -1, width, *shape[axis + 1:]), axis, 0)


def _pad_axis(array, width, axis):
    padding = [(0, 0)] * array.ndim
    padding[axis] = (0, -array.shape[axis] % width)
    return jnp.pad(array, padding)


def _descriptor_tile(left, right, counts, i, k, rows, cols):
    row = i * rows + jnp.arange(rows)
    col = k * cols + jnp.arange(cols)
    lhs = jax.lax.dynamic_slice_in_dim(left, i * rows, rows)
    rhs = jax.lax.dynamic_slice_in_dim(right, k * cols, cols)
    # FP16 tensor-core inputs (stored once in _match_on_device; same 10-bit mantissa as TF32), FP32 accumulate.
    scores = jnp.matmul(lhs, rhs.T, precision=jax.lax.DotAlgorithmPreset.F16_F16_F32,
                        preferred_element_type=jnp.float32)
    scores = jnp.where((row[:, None] < counts[0]) & (col < counts[1]), scores, -jnp.inf)
    # Exact top-2 per row in two argmax passes. lax.top_k is sort-based and was ~2/3 of matching time; two
    # parallel max reductions give the same result (ties resolve to the lower index, as lax.top_k does).
    first = jnp.argmax(scores, axis=1)
    second = jnp.argmax(scores.at[jnp.arange(rows), first].set(-jnp.inf), axis=1)
    ids = jnp.stack((first, second), axis=1)
    values = jnp.take_along_axis(scores, ids, axis=1)
    winner = jnp.argmax(scores, axis=0)
    return values, col[ids], scores[winner, jnp.arange(cols)], row[winner]


def _select_matches(left, right, counts, values, ids, peaks, reverse, *, ratio_squared):
    values = values.swapaxes(1, 2).reshape(len(left), -1)
    ids = ids.swapaxes(1, 2).reshape(len(left), -1)
    _, chosen = jax.lax.top_k(values, 2)
    ids = jnp.take_along_axis(ids, chosen, axis=1)
    best = jnp.sum(left[:, None] * right[ids], axis=-1, dtype=jnp.float32)
    swap = (best[:, 1] > best[:, 0]) | ((best[:, 1] == best[:, 0]) & (ids[:, 1] < ids[:, 0]))
    ids = jnp.where(swap[:, None], ids[:, ::-1], ids)
    best = jnp.where(swap[:, None], best[:, ::-1], best)
    nearest = ids[:, 0]
    peaks = peaks.reshape(-1, len(right))
    reverse = reverse.reshape(peaks.shape)[jnp.argmax(peaks, axis=0), jnp.arange(len(right))]
    distance = jnp.maximum(2 - 2 * best, 1e-8)
    query = jnp.arange(len(left))
    good = ((reverse[nearest] == query) & (distance[:, 0] < ratio_squared * distance[:, 1]) &
            (query < counts[0]) & (counts[1] >= 2))
    return jnp.stack((good, nearest), axis=-1)


@jax.jit
def _active_matches(bank, bank16, pairs, counts, ratio_squared):
    left, right = bank[pairs[:, 0]], bank[pairs[:, 1]]          # FP32: exact ratio test in _select_matches
    left16, right16 = bank16[pairs[:, 0]], bank16[pairs[:, 1]]  # FP16: tensor-core score tiles
    capacity = bank.shape[1]
    rows, cols = min(ORIN.match_rows, capacity), min(ORIN.match_cols, capacity)
    max_rows, max_cols = capacity // rows, capacity // cols
    largest = counts.max(axis=0)
    row_tiles = (largest[0] + rows - 1) // rows
    col_tiles = (largest[1] + cols - 1) // cols
    shape = (max_rows * max_cols, len(pairs))
    initial = (jnp.full((*shape, rows, 2), -jnp.inf, bank.dtype), jnp.zeros((*shape, rows, 2), jnp.int32),
               jnp.full((*shape, cols), -jnp.inf, bank.dtype), jnp.zeros((*shape, cols), jnp.int32))

    def score(index, state):
        i, k = index // col_tiles, index % col_tiles
        tile = partial(_descriptor_tile, i=i, k=k, rows=rows, cols=cols)
        updates = jax.vmap(tile)(left16, right16, counts)
        return tuple(jax.lax.dynamic_update_index_in_dim(buf, val, i * max_cols + k, 0)
                     for buf, val in zip(state, updates))

    stats = jax.lax.fori_loop(0, row_tiles * col_tiles, score, initial)
    tiles = tuple(x.swapaxes(0, 1).reshape(len(pairs), max_rows, max_cols, *x.shape[2:]) for x in stats)
    select = partial(_select_matches, ratio_squared=ratio_squared)
    matches = jax.vmap(select)(left, right, counts, *tiles)
    good = matches[..., 0]
    return jnp.where(good, matches[..., 1], -1), good.sum(axis=1, dtype=jnp.int32)


def _matvec(matrix, column):
    return jnp.sum(matrix * column[..., None, :], axis=-1, dtype=matrix.dtype)


def _matmul(left, right):
    return jnp.sum(left[..., :, :, None] * right[..., None, :, :], axis=-2, dtype=left.dtype)


def skew(vector):
    x, y, z = jnp.moveaxis(vector, -1, 0)
    zero = jnp.zeros_like(x)
    return jnp.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(*vector.shape[:-1], 3, 3)


def so3_exp(vector):
    cross = skew(vector)
    squared = jnp.sum(vector**2, axis=-1, dtype=vector.dtype)[..., None, None]
    angle = jnp.sqrt(jnp.maximum(squared, .015625))
    sin_series, cos_series = 1 - squared/6, .5 - squared/24
    a = jnp.where(squared < .015625, sin_series, jnp.sin(angle)/angle)
    b = jnp.where(squared < .015625, cos_series, .5*(jnp.sin(angle*.5)/(angle*.5))**2)
    return jnp.eye(3, dtype=vector.dtype) + a * cross + b * _matmul(cross, cross)


def _adam(params, grad, first, second, step, rate):
    b1, b2 = jnp.asarray(.9, params.dtype), jnp.asarray(.999, params.dtype)
    step = jnp.asarray(step, params.dtype)
    first = b1 * first + (1 - b1) * grad
    second = b2 * second + (1 - b2) * grad**2
    direction = (first / (1 - b1**step)) / (jnp.sqrt(second / (1 - b2**step)) + 1e-8)
    return params - rate * direction, first, second


def _bucket(count, minimum):
    return max(minimum, 1 << (count - 1).bit_length())


def _active_blocks(mask):
    keep = jnp.any(mask.reshape(mask.shape[0], -1), axis=1)
    return jnp.nonzero(keep, size=keep.size, fill_value=0)[0], keep.sum(dtype=jnp.int32)


def _accumulate_blocks(accumulate, initial, blocks, active):
    indices, count = active

    def visit(i, total):
        block = tuple(array[indices[i]] for array in blocks)
        return accumulate(total, block)[0]

    return jax.lax.fori_loop(0, count, visit, initial)


def _sum_block_grad(loss, params, blocks, active):
    value_grad = jax.value_and_grad(loss)

    def accumulate(total, block):
        value, grad = value_grad(params, *block)
        return (total[0] + value, total[1] + grad), None

    initial = (jnp.zeros((), params.dtype), jnp.zeros_like(params))
    return _accumulate_blocks(accumulate, initial, blocks, active)


def _bounded_rotvec(raw, bound):
    squared = jnp.sum(raw**2, axis=-1, keepdims=True, dtype=raw.dtype)
    radius = jnp.sqrt(jnp.maximum(squared, 1e-8))
    return raw * (bound * jnp.tanh(radius) / radius)


@jax.jit
def _refine_level(params, nominal, images, size, source, source_ids, uv, valid,
                  camera, weights, steps, lr, targets, fixed_gain):
    dtype = params.dtype.type
    tangent, aspect, bound = camera
    robust_epsilon, prior_weight, visibility_weight, exposure_weight = weights
    target_ids = jnp.minimum(targets, len(nominal) - 1)
    target_valid = (targets < len(nominal))[:, None]
    valid = valid & target_valid
    width = min(ORIN.photo_points, valid.shape[1])
    mask_blocks = _blocks(valid, width, 1)
    selected = _active_blocks(mask_blocks)
    num_valid = jnp.maximum(jnp.sum(valid), 1)

    def form_rays(xy):
        ones = jnp.ones((*xy.shape[:-1], 1), dtype)
        return jnp.concatenate((xy * jnp.array([tangent, -tangent / aspect], dtype), ones), axis=-1)

    blocks = tuple(_blocks(x, width, 1) for x in (source, source_ids, uv, valid))

    def observation_loss(rotations, gains, colors, ids, xy, active):
        world = _matvec(rotations[ids], form_rays(xy))
        source_rgb = colors * gains[ids]
        target_rotations = rotations[target_ids]
        target_gains = gains[target_ids]
        view = _matvec(target_rotations.swapaxes(-1, -2)[:, None], world)
        depth = view[..., 2]
        inverse_z = jnp.reciprocal(jnp.maximum(jnp.where(active, depth, 1), .0625))
        grid = jnp.clip(view[..., :2] * inverse_z[..., None] * jnp.array([1., -aspect], dtype) / tangent, -16, 16)
        target = border_bilinear(images, size, grid)
        residual = source_rgb - target * target_gains[:, None]
        robust = jnp.sqrt(residual**2 + robust_epsilon**2) - robust_epsilon
        outside = jnp.sum(jnp.maximum(jnp.abs(grid) - .99, 0)**2, axis=-1, dtype=dtype)
        behind = jnp.maximum(.05 - depth, 0)**2
        error = jnp.mean(robust, axis=-1, dtype=dtype) + visibility_weight * (outside + behind)
        return jnp.sum(jnp.where(active, error, 0), dtype=dtype) / num_valid.astype(dtype)

    def regularizer(delta, centered):
        count = jnp.maximum(target_valid.sum(), 1).astype(dtype)
        prior = jnp.sum(delta**2, dtype=dtype) / count / bound**2
        exposure = jnp.sum(centered**2, dtype=dtype) / (3 * count)
        return prior_weight * prior + exposure_weight * exposure

    def decode(parameters):
        raw, log_gain = parameters
        centered = log_gain - jnp.log(fixed_gain[target_ids])
        raw = jnp.where(target_valid, raw, 0)
        centered = jnp.where(target_valid, centered, 0)
        delta = _bounded_rotvec(raw, bound)
        turn = _matmul(so3_exp(delta), nominal[target_ids])
        rotations = nominal.at[targets].set(turn, mode="drop")
        gains = fixed_gain.at[targets].set(jnp.exp(log_gain), mode="drop")
        return rotations, gains, delta, centered

    def loss_and_grad(parameters):
        def data_loss(p, *samples):
            rotations, gains, _, _ = decode(p)
            return observation_loss(rotations, gains, *samples)

        loss, grad = _sum_block_grad(data_loss, parameters, blocks, selected)
        prior, prior_grad = jax.value_and_grad(lambda p: regularizer(*decode(p)[2:]))(parameters)
        return loss + prior, grad + prior_grad

    def step(index, state):
        current, first, second, best, minimum = state
        loss, grad = loss_and_grad(current)
        best = jnp.where(loss < minimum, current, best)
        norm = jnp.sqrt(jnp.sum(grad**2, dtype=dtype))
        grad *= jnp.minimum(1., 10. / jnp.maximum(norm, dtype(.001)))
        rate = lr * (.15 + .85 * .5 * (1 + jnp.cos(dtype(jnp.pi) * (index.astype(dtype) / jnp.maximum(steps, 1).astype(dtype)))))
        updated, first, second = _adam(current, grad, first, second, index + 1, rate)
        gain = updated[1]
        updated = updated.at[1].set(jnp.clip(gain, -jnp.log(dtype(2)), jnp.log(dtype(2))))
        return updated, first, second, best, jnp.minimum(minimum, loss)

    zero = jnp.zeros_like(params)
    initial = (params, zero, zero, params, dtype(jnp.inf))
    state = jax.lax.fori_loop(0, steps, step, initial)
    current, _, _, best, minimum = state
    loss, _ = loss_and_grad(current)
    best = jnp.where(loss < minimum, current, best)
    rotations, gains, _, _ = decode(best)
    return best, rotations, gains


def normalize(v):
    norm = jnp.sqrt(jnp.sum(v * v, axis=-1, keepdims=True, dtype=v.dtype))
    return v / jnp.maximum(norm, max(1e-12, jnp.finfo(v.dtype).tiny))


def stabilize_rotations(rotations: jax.Array) -> jax.Array:
    gram = rotations @ rotations.swapaxes(-1, -2)
    error = jnp.max(jnp.abs(gram - jnp.eye(3, dtype=rotations.dtype)), axis=(-1, -2))
    determinant = jnp.sum(rotations[:, 0] * jnp.cross(rotations[:, 1], rotations[:, 2]), axis=-1, dtype=rotations.dtype)
    drift = jnp.maximum(error, jnp.abs(determinant - 1))
    x = normalize(rotations[:, :, 0])
    z = normalize(jnp.cross(x, rotations[:, :, 1]))
    basis = jnp.stack((x, jnp.cross(z, x), z), axis=-1)
    return jnp.where(drift[:, None, None] > .004, basis, rotations)


def yaw_matrix(angle):
    c, s = jnp.cos(angle), jnp.sin(angle)
    z, o = jnp.zeros_like(c), jnp.ones_like(c)
    return jnp.stack((c, z, s, z, o, z, -s, z, c), -1).reshape(*angle.shape, 3, 3)


def camera_rays(grid, hfov, aspect):
    t = jnp.tan(jnp.deg2rad(hfov) / 2)
    return jnp.stack((grid[..., 0] * t, -grid[..., 1] * t / aspect, jnp.ones_like(grid[..., 0])), -1)


def project_camera(camera, hfov, aspect):
    z = camera[..., 2]
    t = jnp.tan(jnp.deg2rad(hfov) / 2)
    grid = camera[..., :2] / jnp.maximum(z[..., None], .001) / t * jnp.array([1., -aspect], camera.dtype)
    return jnp.clip(grid, -10000, 10000), z


@jax.jit
def sample_rgb(images, grid):
    pixels = jnp.moveaxis(images, 1, -1)
    return jnp.moveaxis(border_bilinear(pixels, images.shape[2:], grid.astype(images.dtype)), -1, 1)


def sample_erp(image, directions):
    if directions.ndim == 3:
        directions = directions[None]
    x, y, z = jnp.moveaxis(directions, -1, 0)
    width, pad = image.shape[-1], 8
    lon = jnp.arctan2(x, z) / jnp.pi
    lat = jnp.arctan2(y, jnp.maximum(jnp.hypot(x, z), 1e-8))
    grid = jnp.stack((lon * (width / (width + 2 * pad)), lat * (-2 / jnp.pi)), -1)
    extended = jnp.pad(image, ((0, 0), (0, 0), (0, 0), (pad, pad)), mode="wrap")
    extended = jnp.broadcast_to(extended, (len(grid), *extended.shape[1:]))
    return sample_rgb(extended, grid)


@partial(jax.jit, static_argnames=("samples",))
def _overlaps(rotations, rays, hfov, aspect, margin, minimum, samples):
    n = len(rotations)
    width = min(ORIN.photo_points, len(rays))
    blocks = _blocks(_pad_axis(rays, width, 0), width)

    def pair(index):
        target, source = index // n, index % n
        def project(block):
            view = (block @ rotations[source].T) @ rotations[target]
            grid, depth = project_camera(view, hfov, aspect)
            return (depth > 0) & (jnp.max(jnp.abs(grid), axis=-1) < margin)
        valid = jax.lax.map(project, blocks).ravel()[:len(rays)]
        prefix = jnp.cumsum(valid, dtype=jnp.int32)
        count = prefix[-1]
        take = jnp.where((count >= minimum) & (source != target), jnp.minimum(count, samples), 0)
        denom = jnp.maximum(take - 1, 1)
        rank = (jnp.arange(samples) * (count - 1) + denom // 2) // denom
        indices = jnp.searchsorted(prefix, rank + 1).clip(0, len(rays) - 1)
        return take, indices

    pair_count = n * n
    batch_size = min(ORIN.views, pair_count)
    take, indices = jax.lax.map(pair, jnp.arange(pair_count), batch_size=batch_size)
    return take.reshape(n, n), indices.reshape(n, n, samples)


@partial(jax.jit, static_argnames=("max_points",))
def _pack_observations(take, indices, uv, max_points):
    ends = jnp.cumsum(take, axis=1)
    pos = jnp.arange(max_points)
    source = jax.vmap(lambda row: jnp.searchsorted(row, pos, side="right"))(ends)
    active = pos < ends[:, -1:]
    source = jnp.where(active, source, 0)
    target = jnp.arange(len(take))[:, None]
    local = jnp.where(active, pos - (ends - take)[target, source], 0)
    points = uv[indices[target, source, local]]
    return source, jnp.where(active[..., None], points, 0), active


def _observation_capacity(n, cfg, required):
    return math.ceil(max((n - 1) * cfg.samples_per_edge, required) / ORIN.photo_points) * ORIN.photo_points


def _map_samples(function, *arrays, channels):
    n, points = arrays[0].shape[:2]
    width = min(ORIN.photo_points, points)
    blocks = tuple(_blocks(_pad_axis(x, width, 1), width, 1) for x in arrays)
    used = (jnp.max(arrays[-1].sum(axis=1, dtype=jnp.int32)) + width - 1) // width
    initial = tuple(jnp.zeros((len(blocks[0]), n, width, *shape), dtype) for shape, dtype in channels)

    def visit(i, result):
        output = function(*(x[i] for x in blocks))
        output = output if isinstance(output, tuple) else (output,)
        return tuple(x.at[i].set(y) for x, y in zip(result, output, strict=True))

    mapped = jax.lax.fori_loop(0, used, visit, initial)
    if len(channels) == 1:
        mapped = mapped[0]

    def unpack(x):
        return jnp.swapaxes(x, 0, 1).reshape(n, -1, *x.shape[3:])[:, :points]
    return jax.tree_util.tree_map(unpack, mapped)


@jax.jit
def _source_colors(images, source, uv, valid):
    def sample(ids, xy, active):
        colors = border_bilinear(jnp.moveaxis(images, 1, -1), images.shape[-2:], xy, ids)
        return jnp.where(active[..., None], colors, 0)
    return _map_samples(sample, source, uv, valid, channels=(((3,), images.dtype),))


def source_colors(images, obs):
    return _source_colors(images, obs.source, obs.uv, obs.valid)


def _project_samples(rotations, hfov, aspect, source, uv):
    rays = camera_rays(uv, hfov, aspect)
    world = _matvec(rotations[source], rays)
    camera = _matvec(rotations.swapaxes(-1, -2)[:, None], world)
    return project_camera(camera, hfov, aspect)


@jax.jit
def _exposure_samples(images, rotations, hfov, source, uv, valid):
    aspect = images.shape[-1] / images.shape[-2]

    def sample(ids, xy, active):
        grid, z = _project_samples(rotations, hfov, aspect, ids, xy)
        rgb = sample_rgb(images, grid[:, None])[:, :, 0].swapaxes(1, 2)
        geometric = active & (z > 0) & (jnp.max(jnp.abs(grid), -1) < .98)
        return rgb, geometric
    return _map_samples(sample, source, uv, valid,
                        channels=(((3,), images.dtype), ((), jnp.bool_)))


def pyramid_size(images: jax.Array, width: int) -> tuple[int, int]:
    width = min(width, images.shape[-1])
    height = max(8, round(width * images.shape[-2] / images.shape[-1]))
    return height, width


@partial(jax.jit, static_argnames=("width",))
def resize_for_width(images: jax.Array, width: int) -> jax.Array:
    size = pyramid_size(images, width)
    return jax.lax.map(lambda image: resize_area(image, size), images,
                       batch_size=min(ORIN.views, len(images)))


def _numpy_exposure_laplacian(source, target, ids, mask):
    n = len(source)
    dst, obs = np.nonzero(mask)
    src, left, right = ids[dst, obs], source[dst, obs], target[dst, obs]
    usable = ((left > 5 / 255) & (left < 250 / 255) & (right > 5 / 255) & (right < 250 / 255))
    y = np.log(np.maximum(right, np.float32(1e-4))) - np.log(np.maximum(left, np.float32(1e-4)))
    edge_values = np.empty((len(src), 3, 2), np.float32)
    eye = np.eye(n, dtype=np.float32)
    ridge = np.float32(.001) * eye + np.float32(1 / n)
    limit = np.log(np.float32(2))
    gains = np.zeros((n, 3), np.float32)
    for _ in range(4):
        w = usable / np.sqrt((gains[src] - gains[dst] - y)**2 + np.float32(.02)**2)
        edge_values[..., 0], edge_values[..., 1] = w, w*y
        edges = np.zeros((n, n, 3, 2), np.float32)
        np.add.at(edges, (dst, src), edge_values)
        adjacency = edges[..., 0] + edges[..., 0].swapaxes(0, 1)
        normal = eye[None] * adjacency.sum(1).T[:, :, None] - adjacency.transpose(2, 0, 1)
        rhs = edges[..., 1].sum(0) - edges[..., 1].sum(1)
        gains = np.linalg.solve(normal + ridge, rhs.T[..., None])[..., 0].T
        gains = np.clip(gains - gains.mean(0), -limit, limit)
        gains -= gains.mean(0)
    return np.exp(gains)


def direct_refine(images, nominal, hfov, refine_targets):
    nominal = stabilize_rotations(nominal)
    aspect = images.shape[-1] / images.shape[-2]
    cfg = SOLVER
    t = jnp.linspace(-cfg.overlap_margin, cfg.overlap_margin, cfg.graph_grid, dtype=nominal.dtype)
    yy, xx = jnp.meshgrid(t, t, indexing="ij")
    grid = jnp.stack((xx, yy), -1).reshape(-1, 2)
    rays = camera_rays(grid, hfov, aspect)
    take, indices = _overlaps(nominal, rays, hfov, aspect, cfg.overlap_margin,
                              cfg.min_overlap_samples, cfg.samples_per_edge)
    max_points = int(np.asarray(take).sum(axis=1).max())
    capacity = _observation_capacity(len(nominal), cfg, max_points)
    obs = Observations(*_pack_observations(take, indices, grid, capacity))

    first = resize_for_width(images, cfg.widths[0])
    target, valid = _exposure_samples(first, nominal, hfov, obs.source, obs.uv, obs.valid)
    gains = _numpy_exposure_laplacian(*jax.device_get((source_colors(first, obs), target, obs.source, valid)))
    initial_gain = jax.device_put(gains, images.device)
    if not refine_targets:
        return nominal, initial_gain

    count = len(refine_targets)
    target_buffer = np.full(_bucket(count, PHOTO_TARGET_CAPACITY), len(nominal), np.int32)
    target_buffer[:count] = refine_targets
    targets = jax.device_put(target_buffer, nominal.device)
    target_ids = jnp.minimum(targets, len(nominal) - 1)
    gain = jnp.log(initial_gain[target_ids])
    take = jnp.where((targets < len(nominal))[:, None], take[target_ids], 0)
    obs = Observations(*_pack_observations(take, indices[target_ids], grid, capacity))
    dtype = nominal.dtype.type
    camera = jnp.stack((jnp.tan(jnp.deg2rad(hfov) * .5), dtype(aspect),
                        jnp.deg2rad(dtype(cfg.max_correction_deg))))
    weights = jnp.array([cfg.robust_epsilon, cfg.prior_weight, cfg.visibility_weight, cfg.exposure_weight], dtype)
    params = jnp.stack((jnp.zeros_like(gain), gain))
    canvas = pyramid_size(images, cfg.widths[-1])
    for level, (width, steps) in enumerate(zip(cfg.widths, cfg.steps)):
        small = first if level == 0 else resize_for_width(images, width)
        height, width = small.shape[-2:]
        pixels = jnp.moveaxis(small[target_ids], 1, -1)
        pixels = jnp.pad(pixels, ((0, 0), (0, canvas[0] - height), (0, canvas[1] - width), (0, 0)))
        params, rotations, gains = _refine_level(
            params, nominal, pixels, jnp.array([height, width], jnp.int32), source_colors(small, obs),
            obs.source, obs.uv, obs.valid, camera, weights, jnp.int32(steps),
            jnp.asarray(cfg.lr, params.dtype), targets, initial_gain)
    return rotations, gains


def anchor_frame(rotations, anchor):
    forward = rotations[anchor, :, 2]
    return yaw_matrix(-jnp.arctan2(forward[0], forward[2])) @ rotations


@jax.jit
def render_erp(images, rotations, hfov, gains):
    output = jax.ShapeDtypeStruct((ERP_WIDTH // 2, ERP_WIDTH, 3), jnp.uint8)
    return jax.ffi.ffi_call("ondivice_erp_png", output)(images, rotations, hfov, gains)


@jax.jit
def _render_reference(images, rotations, hfov, gains, count):
    outputs = (jax.ShapeDtypeStruct((3, 256, 512), jnp.float32),
               jax.ShapeDtypeStruct((256, 512), jnp.bool_))
    return jax.ffi.ffi_call("ondivice_erp_reference", outputs)(images, rotations, hfov, gains, count)


def input_identity(bgr: np.ndarray, dtype=np.float32) -> tuple[float, str]:
    gray = cv2.cvtColor(cv2.resize(bgr.astype(np.float32), (64, 48), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    x = np.pad(gray.astype(dtype)/255,1,mode="reflect")
    lap = x[1:-1,:-2]+x[1:-1,2:]+x[:-2,1:-1]+x[2:,1:-1]-4*x[1:-1,1:-1]
    sharpness = float(np.var(lap,dtype=dtype))
    digest = hashlib.sha256(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).tobytes()).hexdigest()
    return sharpness, digest


def feature_bearings(points: np.ndarray, width: int, height: int, hfov: float) -> np.ndarray:
    dtype = points.dtype.type
    focal = dtype(width/2) / np.tan(np.radians(dtype(hfov)) / 2)
    center = (np.array([width,height],dtype)-1)/2
    xy = (points-center) / focal
    rays = np.column_stack((xy[:,0], -xy[:,1], np.ones(len(points),dtype)))
    return rays / np.sqrt(np.sum(rays**2, axis=1, keepdims=True, dtype=dtype))


def nearest_rotation(covariance):
    u, _, vt = svd(np.asarray(covariance, dtype=np.float32))
    u, vt = u.astype(covariance.dtype, copy=False), vt.astype(covariance.dtype, copy=False)
    result = u @ vt
    if np.dot(result[0], np.cross(result[1], result[2])) < 0:
        u[:, -1] *= -1
        result = u @ vt
    return result


def orthonormalize(rotations):
    def unit(vector):
        return vector / np.sqrt(np.sum(vector * vector, axis=-1, keepdims=True))
    x = unit(rotations[..., 0])
    z = unit(np.cross(x, rotations[..., 1]))
    return np.stack((x, np.cross(z, x), z), axis=-1)


def _adjugate(matrix):
    x, y, z = jnp.moveaxis(matrix, -2, 0)
    return jnp.stack((jnp.cross(y, z), jnp.cross(z, x), jnp.cross(x, y)), axis=-1)


def _frames(samples):
    basis = samples[:, :3].swapaxes(1, 2)
    adjugate = _adjugate(basis)
    coefficients = _matvec(adjugate, samples[:, 3])
    det = jnp.sum(basis[:, 0, :] * adjugate[:, :, 0], axis=1)
    valid = (jnp.abs(det) > 1e-6) & jnp.all(jnp.abs(coefficients) > 1e-6, axis=1)
    frame = basis * coefficients[:, None, :]
    return frame / jnp.maximum(jnp.max(jnp.abs(frame), axis=(1, 2), keepdims=True), 1e-8), valid


def _ransac_samples(count, seed):
    ids = jax.random.randint(jax.random.key(seed), (RANSAC_HYPOTHESES, 4), jnp.arange(4), jnp.maximum(count, 4))
    for i in (2, 1, 0):
        tail = ids[:, i + 1:]
        ids = ids.at[:, i + 1:].set(jnp.where(tail == ids[:, i, None], i, tail))
    return ids


def _homography_models(src_samples, dst_samples, count):
    src, valid_src = _frames(src_samples)
    dst, valid_dst = _frames(dst_samples)
    models = _matmul(dst, _adjugate(src))
    norm = jnp.max(jnp.abs(models), axis=(1, 2))
    models /= jnp.maximum(norm, 1e-8)[:, None, None]
    valid = valid_src & valid_dst & (norm > .0001) & (count >= 4)
    return models, valid


def _compact_inliers(x, y, target_x, target_y, matrix_rows, threshold):
    px, py, z = (x*a + y*b + c for a, b, c in matrix_rows)
    error_x, error_y = px - target_x*z, py - target_y*z
    bound = threshold * jnp.abs(z)
    return (jnp.abs(z) > .002) & (error_x**2 + error_y**2 <= bound**2)


def _score_compact_xla(p, q, starts, counts, threshold, models, *, winner_mask):
    tile_size = 64
    lanes = jnp.arange(tile_size, dtype=starts.dtype)

    def project(start, count, gate, model, tile):
        rows = tile * tile_size + lanes
        valid = rows < count
        indices = start + rows
        safe = jnp.minimum(indices, len(p) - 1)
        x, y = p[safe, 0], p[safe, 1]
        target_x, target_y = q[safe, 0], q[safe, 1]
        matrix_rows = tuple(tuple(model[..., row, col][..., None] for col in range(3)) for row in range(3))
        return indices, valid, valid & _compact_inliers(x, y, target_x, target_y, matrix_rows, gate)

    def tiles(count):
        return (count + tile_size - 1) // tile_size

    if winner_mask:
        def match_pair(pair, mask):
            start, count, gate = starts[pair], counts[pair], threshold[pair]

            def mark_tile(tile, result):
                indices, valid, inliers = project(start, count, gate, models[pair], tile)
                indices = jnp.where(valid, indices, len(p))
                return result.at[indices].set(inliers.astype(jnp.uint8), mode="drop")

            return jax.lax.fori_loop(0, tiles(count), mark_tile, mask)

        return jax.lax.fori_loop(0, len(counts), match_pair, jnp.zeros(len(p), jnp.uint8))

    def score_pair(args):
        start, count, gate, candidates = args

        def count_tile(tile, scores):
            _, _, inliers = project(start, count, gate, candidates, tile)
            return scores + jnp.sum(inliers, axis=-1, dtype=jnp.int32)

        return jax.lax.fori_loop(0, tiles(count), count_tile, jnp.zeros(len(candidates), jnp.int32))

    return jax.lax.map(score_pair, (starts, counts, threshold, models))


def _best_compact_models(p, q, starts, counts, threshold, ids):
    models, valid = jax.vmap(_homography_models)(p[ids], q[ids], counts)
    scores = _score_compact_xla(p, q, starts, counts, threshold, models, winner_mask=False)
    scores = jnp.where(valid, scores, 0)
    chosen = jnp.argmax(scores, axis=1)
    rows = jnp.arange(len(counts))
    return models[rows, chosen], scores[rows, chosen]


@jax.jit
def _compact_inlier_mask(p, q, starts, counts, threshold, seed):
    ids = jax.vmap(_ransac_samples, in_axes=(0, None))(counts, seed) + starts[:, None, None]
    best, scores = _best_compact_models(p, q, starts, counts, threshold, ids)
    best = jnp.where(scores[:, None, None] > 0, best, 0)
    return _score_compact_xla(p, q, starts, counts, threshold, best, winner_mask=True)


def _pair_batches(items):
    for start in range(0, len(items), ORIN.pairs):
        yield items[start:start + ORIN.pairs]


def _normalize_compact_points(pixels, size):
    size = np.asarray(size, np.float32)
    xy = (pixels - (size - 1) / 2) / (size[0] / 2)
    low, high = xy.min(0), xy.max(0)
    center = (low + high) / 2
    scale = max((high - low).max() / 2, np.float32(.01))
    rays = np.column_stack(((xy - center) / scale, np.ones(len(xy), np.float32)))
    return rays, scale


def _compact_rotation(p, q, size, hfov, correspondence_count):
    n = len(p)
    if n < MIN_INLIERS or 5*n < correspondence_count or min(np.hypot(*np.ptp(p, axis=0)),
                                                            np.hypot(*np.ptp(q, axis=0))) < 25:
        return None
    a = feature_bearings(p, *size, hfov)
    b = feature_bearings(q, *size, hfov)
    rotation = bearing_rotation(a, b)
    aligned = b @ rotation.T
    residual = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a, aligned), axis=1), np.sum(a*aligned, axis=1)))
    ordered = np.sort(residual)
    median = float((ordered[(n-1)//2] + ordered[n//2]) / 2)
    if median <= .7 and ordered[(n-1)*9//10] <= 1.5:
        return rotation
    return None


def _compact_sample_ranks(count, capacity):
    return np.arange(capacity) * (count - 1) // (capacity - 1)


def _verify_compact_matches(points, scheduled, eligible, partners, size, hfov, device):
    partner_rows = np.asarray(partners[eligible])
    edges = []
    for batch in _pair_batches(list(zip(eligible, partner_rows, strict=True))):
        counts, pixels, p, q, threshold = [], [], [], [], []
        for index, mapping in batch:
            order, i, j = scheduled[index]
            rows = np.flatnonzero(mapping >= 0)
            if len(rows) > RANSAC_CAPACITY:
                rows = rows[_compact_sample_ranks(len(rows), RANSAC_CAPACITY)]
            src, dst = points[i][rows], points[j][mapping[rows]]
            a, _ = _normalize_compact_points(src, size)
            b, scale = _normalize_compact_points(dst, size)
            counts.append(len(rows))
            pixels.append((order, i, j, src, dst))
            p.append(a)
            q.append(b)
            threshold.append(np.float32(2.5 / (size[0] / 2)) / scale)
        starts = np.asarray([0, *np.cumsum(counts[:-1])], np.int32)
        total = sum(counts)
        capacity = ORIN.pairs * RANSAC_CAPACITY
        packed_p = np.zeros((capacity, 3), np.float32)
        packed_q = np.zeros_like(packed_p)
        np.concatenate(p, out=packed_p[:total])
        np.concatenate(q, out=packed_q[:total])
        counts = np.asarray(counts, np.int32)
        pair_inputs = (starts, counts, np.asarray(threshold, np.float32))
        tail = ORIN.pairs - len(batch)
        pair_inputs = tuple(np.pad(x, [(0, tail)] + [(0, 0)] * (x.ndim - 1)) for x in pair_inputs)
        inputs = jax.device_put((packed_p, packed_q, *pair_inputs, np.uint32(SEED)), device)
        mask = jax.device_get(_compact_inlier_mask(*inputs))
        for start, count, (order, i, j, src, dst) in zip(starts, counts, pixels, strict=True):
            keep = mask[start:start+count].astype(bool)
            src, dst = src[keep], dst[keep]
            rotation = _compact_rotation(src, dst, size, hfov, count)
            if rotation is not None:
                inliers = len(src)
                if inliers > FEATURE_BA_POINTS_PER_PAIR:
                    ranks = _compact_sample_ranks(inliers, FEATURE_BA_POINTS_PER_PAIR)
                    src, dst = src[ranks], dst[ranks]
                edges.append((order, {"i": i, "j": j, "p": src, "q": dst, "inliers": inliers,
                                      "rotation": rotation}))
    return [edge for _, edge in sorted(edges, key=lambda item: item[0])]


def _match_on_device(points, descriptors, candidates, size, device):
    if not candidates:
        return []
    lengths = np.array([len(p) for p in points], np.int32)
    capacity = math.ceil(MAX_FEATURES / ORIN.match_cols) * ORIN.match_cols
    bank = np.zeros((len(descriptors), capacity, descriptors[0].shape[1]), descriptors[0].dtype)
    for i, desc in enumerate(descriptors):
        bank[i, :len(desc)] = desc
    bank, bank16 = jax.device_put((bank, bank.astype(np.float16)), device)
    row_tiles = (lengths + ORIN.match_rows - 1) // ORIN.match_rows
    col_tiles = (lengths + ORIN.match_cols - 1) // ORIN.match_cols
    groups = {}
    for pair in candidates:
        groups.setdefault((row_tiles[pair[1]], col_tiles[pair[2]]), []).append(pair)
    scheduled = [pair for group in groups.values() for pair in group]
    ratio = np.float32(MATCH_RATIO)**2
    batches = []
    for batch in _pair_batches(scheduled):
        ids = np.array([(i, j) for _, i, j in batch], np.int32)
        counts = lengths[ids]
        pad = ORIN.pairs - len(batch)
        ids, counts = jax.device_put((np.pad(ids, ((0, pad), (0, 0))),
                                     np.pad(counts, ((0, pad), (0, 0)))), device)
        matches, hits = _active_matches(bank, bank16, ids, counts, ratio)
        batches.append((matches[:len(batch)], hits[:len(batch)]))
    partners, counts = map(jnp.concatenate, zip(*batches))
    eligible = np.flatnonzero(jax.device_get(counts) >= MIN_INLIERS).astype(np.int32)
    return _verify_compact_matches(points, scheduled, eligible, partners, size, HFOV_MIDPOINT_DEG, device)


def assign_slots(cost):
    batch, n, m = cost.shape
    batches = np.arange(batch)
    u = np.zeros((batch, n + 1), cost.dtype.type)
    v = np.zeros((batch, m + 1), cost.dtype.type)
    owner = np.zeros((batch, m + 1), int)
    predecessor = np.zeros_like(owner)
    for row in range(1, n + 1):
        owner[:, 0] = row
        column = np.zeros(batch, int)
        seen = np.zeros_like(owner, dtype=bool)
        minimum = np.full((batch, m), np.inf, cost.dtype.type)
        active = np.ones(batch, bool)
        while active.any():
            group = batches[active]
            col = column[group]
            seen[group, col] = True
            current = owner[group, col]
            reduced = cost[group, current - 1] - u[group, current, None] - v[group, 1:]
            better = ~seen[group, 1:] & (reduced < minimum[group])
            predecessor[group, 1:] = np.where(better, col[:, None], predecessor[group, 1:])
            minimum[group] = np.where(better, reduced, minimum[group])
            available = np.where(seen[group, 1:], cost.dtype.type(np.inf), minimum[group])
            new_col = available.argmin(1)
            delta = available[np.arange(len(group)), new_col]
            rr, cc = np.nonzero(seen[group])
            u[group[rr], owner[group[rr], cc]] += delta[rr]
            v[group[rr], cc] -= delta[rr]
            minimum[group] -= delta[:, None]
            column[group] = new_col + 1
            active[group] = owner[group, column[group]] != 0
        while np.any(column):
            group = batches[column != 0]
            last = predecessor[group, column[group]]
            owner[group, column[group]] = owner[group, last]
            column[group] = last
    columns = np.empty((batch, n), int)
    rr, cc = np.nonzero(owner[:, 1:])
    columns[rr, owner[rr, cc + 1] - 1] = cc
    return columns


def bearing_rotation(a, b):
    return nearest_rotation(np.matmul(a.T, b))


def match_rgb_features(photos, device):
    features = extract_rgb_features(photos, device)
    points, descriptors, size = features
    pairs = combinations(range(len(points)), 2)
    candidates = [(order, i, j) for order, (i, j) in enumerate(pairs)
                  if min(len(points[i]), len(points[j])) >= MIN_INLIERS]
    return _match_on_device(points, descriptors, candidates, size, device), size


def extract_rgb_features(photos: list[np.ndarray], device: jax.Device):
    from sift_native._sift_cuda import CudaSift

    detector = CudaSift(device.local_hardware_id, MAX_FEATURES, .015)

    def grayscale(photo):
        scale = min(1., FEATURE_WIDTH / photo.shape[1])
        gray = cv2.cvtColor(photo.astype(np.float32), cv2.COLOR_BGR2GRAY)
        if scale < 1:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return gray

    points, descriptors = [], []
    for gray in map(grayscale, photos):
        rows = detector.extract(gray)
        xy, desc = rows[:, :2], rows[:, 2:]
        if len(xy) > MAX_FEATURES:
            order = np.lexsort((xy[:, 0], xy[:, 1]))
            order = order[np.arange(MAX_FEATURES) * (len(order) - 1) // (MAX_FEATURES - 1)]
            xy, desc = xy[order], desc[order]
        desc = np.maximum(desc, 0)
        total = desc.sum(1, keepdims=True)
        desc = np.sqrt(desc / np.maximum(total, np.float32(1e-8)))
        points.append(xy)
        descriptors.append(desc)
    return points, descriptors, (gray.shape[1], gray.shape[0])


def initialize_rotation_graph(edges: list[dict], n: int) -> tuple[np.ndarray, int, list[int]]:
    dtype = edges[0]["rotation"].dtype if edges else np.float32
    degree = np.zeros(n, dtype=np.int64)
    for edge in edges:
        degree[edge["i"]] += edge["inliers"]
        degree[edge["j"]] += edge["inliers"]
    root = int(degree.argmax())
    identity = np.eye(3, dtype=dtype)
    rotations = np.repeat(identity[None], n, axis=0)
    visited = {root}
    while len(visited) < n:
        candidates = [e for e in edges if (e["i"] in visited) != (e["j"] in visited)]
        if not candidates:
            break
        edge = max(candidates, key=lambda e: e["inliers"])
        i, j = edge["i"], edge["j"]
        if i in visited:
            rotations[j] = np.matmul(rotations[i],edge["rotation"])
            visited.add(j)
        else:
            rotations[i] = np.matmul(rotations[j],edge["rotation"].T)
            visited.add(i)
    return rotations, root, sorted(visited)


def level_camera_rotations(rotations: np.ndarray, connected: list[int]) -> np.ndarray:
    reliable = rotations[connected]
    values, vectors = eigh(np.matmul(reliable[:,:,0].T,reliable[:,:,0]))
    up = vectors[:,values.argmin()].astype(rotations.dtype, copy=False)
    if np.sum(up * reliable[:,:,1].sum(0), dtype=rotations.dtype) < 0:
        up = -up
    up /= np.sqrt(np.sum(up**2,dtype=rotations.dtype))
    cosine = up[1]
    if cosine < -.99:
        side = np.array([1,0,0],rotations.dtype)
        a = align_vectors(up,side)
        leveling = np.matmul(align_vectors(side,np.array([0,1,0],rotations.dtype)),a)
    else:
        leveling = align_vectors(up,np.array([0,1,0],rotations.dtype))
    return orthonormalize(np.matmul(leveling,rotations))


def align_vectors(source,target):
    x,y,z = np.cross(source,target)
    k = np.array([[0,-z,y],[z,0,-x],[-y,x,0]],source.dtype)
    return np.eye(3,dtype=source.dtype) + k + np.matmul(k,k)/(1+np.sum(source*target,dtype=source.dtype))


def fit_feature_poses(edges, size, nominal):
    if not edges:
        return FeaturePoses(nominal, [], HFOV_MIDPOINT_DEG)
    graph, root, connected = initialize_rotation_graph(edges, len(nominal))
    initial = align_feature_graph(graph, connected, nominal)
    supported = set(connected)
    reliable = [edge for edge in edges if edge["i"] in supported and edge["j"] in supported]
    observations = _feature_observations(reliable, size)
    rotations, focal = _analytical_feature_gn(initial, 0., observations, root)
    rotations = align_feature_graph(rotations, connected, nominal)
    return FeaturePoses(rotations.astype(np.float32), connected, hfov_from_log_focal(focal))


@jax.jit
def _resize_weak_reference(images, ids, count):
    size = pyramid_size(images, 256)
    result = jnp.zeros((len(ids), images.shape[1], *size), images.dtype)

    def resize(index, buffer):
        return buffer.at[index].set(resize_area(images[ids[index]], size))

    return jax.lax.fori_loop(0, count, resize, result)


def weak_view_inputs(images, rotations, connected, hfov, width):
    ids = np.asarray(connected, np.int32)
    fov = jnp.asarray(hfov, images.dtype, device=images.device)
    count = np.int32(len(ids))
    camera_ids = np.zeros(len(images), np.int32)
    camera_ids[:count] = ids
    camera_ids = jax.device_put(camera_ids, images.device)
    rgb = _resize_weak_reference(images, camera_ids, count)
    poses = jnp.asarray(rotations, images.dtype, device=images.device)[camera_ids]
    poses = stabilize_rotations(jnp.where(jnp.arange(len(images))[:, None, None] < count, poses,
                                         jnp.eye(3, dtype=poses.dtype)))
    gains = jnp.ones((len(images), 3), images.dtype)
    reference, coverage = _render_reference(rgb, poses, fov, gains, count)
    small = resize_for_width(images, width)
    h, w = small.shape[-2:]
    yy, xx = jnp.meshgrid((jnp.arange(h, dtype=images.dtype) + .5) / h * 2 - 1,
                          (jnp.arange(w, dtype=images.dtype) + .5) / w * 2 - 1, indexing="ij")
    rays = normalize(camera_rays(jnp.stack((xx, yy), -1), fov, w / h))
    return small, rays, reference[None].astype(images.dtype), coverage[None, None].astype(images.dtype)


@jax.jit
def weak_cost(matrices, targets, rays, reference, coverage, target_ids, target_count):
    directions = jnp.einsum("hwj,nkj->nhwk", rays, matrices)
    warped = sample_erp(reference, directions)
    weights = (sample_erp(coverage, directions) > .99).astype(rays.dtype)
    area = rays.shape[0] * rays.shape[1]
    counts = jnp.maximum(weights.sum((1, 2, 3), dtype=rays.dtype), 1)
    fraction = counts / area
    denom = jnp.maximum((warped**2 * weights).sum((2, 3), keepdims=True, dtype=rays.dtype), 1e-6)

    def compare(target):
        gain = jnp.clip((warped * target * weights).sum((2, 3), keepdims=True, dtype=rays.dtype) / denom, .5, 2)
        difference = warped * gain - target
        error = (jnp.abs(difference) * weights).sum((1, 2, 3), dtype=rays.dtype) / (3 * counts)
        return jnp.where(fraction < .1, 10, error + .01 * (1 - fraction))

    result = jnp.full((len(target_ids), len(matrices)), jnp.inf, rays.dtype)

    def compare_one(index, buffer):
        return buffer.at[index].set(compare(targets[target_ids[index]]))

    return jax.lax.fori_loop(0, target_count, compare_one, result)


@jax.jit
def _candidate_costs(candidates, targets, rays, reference, coverage, candidate_count, target_ids, target_count):
    width = min(ORIN.candidates, len(candidates))
    blocks = _blocks(_pad_axis(candidates, width, 0), width)

    def costs(block):
        return weak_cost(block, targets, rays, reference, coverage, target_ids, target_count)

    result = jnp.full((len(blocks), len(target_ids), width), jnp.inf, rays.dtype)
    trips = (candidate_count + width - 1) // width
    result = jax.lax.fori_loop(0, trips, lambda i, buf: buf.at[i].set(costs(blocks[i])), result)
    flat = result.swapaxes(0, 1).reshape(len(targets), -1)[:, :len(candidates)]
    return jnp.where(jnp.arange(len(candidates)) < candidate_count, flat, jnp.inf)


def fit_weak_views(images, poses, missing_images, remaining, heading, template, *, slots_known):
    plan = capture_plan()
    small, rays, reference, coverage = weak_view_inputs(images, poses.rotations, poses.connected, poses.hfov, 128)
    costs = np.empty((len(missing_images), len(remaining)), images.dtype) if not slots_known else None
    fitted = {}
    for column, index in enumerate(remaining):
        rows = [column] if slots_known else range(len(missing_images))
        yaw, pitch = plan[index]
        orientations = []
        yaw_offsets = range(0, 360, 15) if abs(pitch) == 90 else (-5, 0, 5)
        for dy in yaw_offsets:
            for dp in (-4, 0, 4):
                for dr in ((0,) if abs(pitch) == 90 else (-4, 0, 4)):
                    orientations.append(np.matmul(rot_y(heading),pose_to_R(yaw + dy,np.clip(pitch+dp,-90,90),dr),dtype=images.dtype))
        orientations = np.asarray(orientations, images.dtype)
        target_ids = np.asarray([missing_images[r] for r in rows], np.int32)
        candidates = np.zeros((72, 3, 3), images.dtype)
        candidates[:len(orientations)] = orientations
        ids = np.zeros(len(images), np.int32)
        ids[:len(target_ids)] = target_ids
        candidates, ids = jax.device_put((candidates, ids), images.device)
        all_costs = np.asarray(_candidate_costs(candidates, small, rays, reference, coverage,
                                                np.int32(len(orientations)), ids, np.int32(len(target_ids))))
        if slots_known:
            best = all_costs[0].argmin()
            rotation = orientations[best]
            if all_costs[0, best] >= 10:
                rotation = np.matmul(rot_y(heading), template[index], dtype=images.dtype)
            fitted[missing_images[column]] = rotation
        else:
            costs[:, column] = all_costs[:len(target_ids)].min(axis=1)
    if slots_known:
        return fitted
    columns = assign_slots(costs[None])[0]
    return {image: remaining[column] for image, column in zip(missing_images, columns, strict=True)}


def infer_capture_slots(images, edges, template):
    dtype = images.dtype.type
    hfov = HFOV_MIDPOINT_DEG
    rotations, _, connected = initialize_rotation_graph(edges, len(images))
    rotations = level_camera_rotations(rotations, connected)
    vectors = rotations[connected, :, 2]
    angles = (np.arange(-360,360,dtype=dtype) / 360) * dtype(np.pi)
    yaws = np.stack([rot_y(angle) for angle in angles]).astype(dtype)
    centers = np.matmul(yaws,template[:,:,2].T)
    cost = np.maximum(0,1-np.matmul(vectors,centers))
    choices = assign_slots(cost)
    values = np.take_along_axis(cost, choices[..., None], axis=2).sum((1, 2), dtype=cost.dtype)
    best = int(values.argmin())
    best_cols = choices[best]
    heading = angles[best]
    assignment = dict(zip(connected, best_cols))
    missing = sorted(set(range(len(images))) - assignment.keys())
    if missing:
        remaining = sorted(set(range(len(template))) - set(assignment.values()))
        if len(missing) == 1:
            assignment[missing[0]] = remaining[0]
        else:
            poses = FeaturePoses(rotations, connected, hfov)
            assignment.update(fit_weak_views(images, poses, missing, remaining, heading, template,
                                             slots_known=False))
    return [int(assignment[i]) for i in range(len(images))]


def select_anchor(candidates, identities: list[tuple]) -> int:
    return int(min(candidates, key=lambda i: (-identities[i][0], identities[i][1])))


def slot_grid_heading(rotations, nominal):
    vectors, ref = rotations[:, :, 2], nominal[:, :, 2]
    return np.arctan2(np.sum(vectors[:, 0]*ref[:, 2] - vectors[:, 2]*ref[:, 0]),
                      np.sum(vectors[:, 0]*ref[:, 0] + vectors[:, 2]*ref[:, 2]))


def read_photos(paths):
    with ThreadPoolExecutor(max_workers=min(4, len(os.sched_getaffinity(0)))) as pool:
        yield from pool.map(cv2.imread, map(str, paths))


def load_public_inputs(image_dir: Path, device: jax.Device):
    paths = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    photos = list(read_photos(paths))
    identities = list(map(input_identity, photos))
    batches = []
    for start in range(0, len(photos), ORIN.views):
        rgb = np.stack(photos[start:start + ORIN.views])[..., ::-1].transpose(0, 3, 1, 2)
        batches.append(normalize_rgb(jax.device_put(np.ascontiguousarray(rgb), device), jnp.float32))
    images = jnp.concatenate(batches)
    return photos, images, identities


def labelled_match_pairs(nominal: np.ndarray, hfov: float, aspect: float) -> list[tuple[int, int]]:
    half_angle = np.arctan(np.tan(np.radians(nominal.dtype.type(hfov) / 2)) * nominal.dtype.type(min(1., 1 / aspect)))
    centers = nominal[:, :, 2]
    cosines = np.matmul(centers,centers.T)
    threshold = np.cos(2 * half_angle)
    return [(i, j) for i, j in combinations(range(len(nominal)), 2) if cosines[i, j] >= threshold]


def hfov_from_log_focal(focal):
    return float(np.rad2deg(2*np.arctan(np.tan(np.deg2rad(HFOV_MIDPOINT_DEG)/2)*np.exp(-focal))))


def _feature_observations(edges, size):
    counts = np.array([len(e["p"]) for e in edges])
    pairs = np.array([(e["i"], e["j"]) for e in edges], np.int32)
    xy = np.zeros((len(edges), 2, counts.max(), 2), np.float64)
    for index, edge in enumerate(edges):
        xy[index, :, :counts[index]] = (np.stack((edge["p"], edge["q"])) - (np.asarray(size) - 1) / 2)
    xy *= np.array([2., -2.]) / size[0]
    return pairs, xy, np.arange(xy.shape[2]) < counts[:, None]


def _feature_rays(xy, focal):
    scale = np.tan(np.deg2rad(HFOV_MIDPOINT_DEG) / 2) * np.exp(-focal)
    rays = np.concatenate((xy*scale, np.ones_like(xy[..., :1])), axis=-1)
    return rays / np.linalg.norm(rays, axis=-1, keepdims=True)


def _feature_normal(rotations, focal, observations, *, linearize=False):
    pairs, xy, valid = observations
    matrices = rotations[pairs]
    rays = _feature_rays(xy, focal)
    world = rays @ matrices.swapaxes(-1, -2)
    left, right = world[:, 0], world[:, 1]
    error = left - right
    robust = np.sqrt(np.sum(error**2, axis=-1) + 1e-6)
    size = valid.sum()
    cost = np.sum(robust * valid) / size
    if not linearize:
        return cost

    z = rays[..., 2:3]
    focal_derivative = z * (matrices[..., None, :, 2] - z*world)
    focal_derivative = focal_derivative[:, 0] - focal_derivative[:, 1]
    weight = valid / (size * robust)
    weighted_error = error * weight[..., None]
    grad = np.zeros((len(rotations), 3))
    np.add.at(grad, pairs[:, 0], np.cross(left, weighted_error).sum(1))
    np.add.at(grad, pairs[:, 1], -np.cross(right, weighted_error).sum(1))
    grad = np.r_[grad.ravel(), np.sum(focal_derivative*weighted_error)]
    axes = np.eye(3)
    rotation_jacobian = (np.cross(axes, left[..., None, :]).swapaxes(-1, -2),
                         -np.cross(axes, right[..., None, :]).swapaxes(-1, -2))
    jac = np.concatenate((*rotation_jacobian, focal_derivative[..., None]), axis=-1)
    jac = (jac*np.sqrt(weight)[..., None, None]).reshape(len(pairs), -1, 7)
    columns = _factor_columns(pairs, len(rotations))
    normal = np.zeros((grad.size, grad.size))
    np.add.at(normal, (columns[:, :, None], columns[:, None, :]), jac.transpose(0, 2, 1) @ jac)
    return cost, grad, normal


def _project_feature_update(rotations, focal, delta, root):
    candidate = Rotation.from_rotvec(delta[:-1].reshape(-1, 3)).as_matrix() @ rotations
    candidate[root] = rotations[root]
    focal = focal + delta[-1]
    return candidate, float(focal)


def _analytical_feature_gn(rotations, focal, observations, root):
    free = np.r_[np.repeat(np.arange(len(rotations)) != root, 3), True]
    damping = 1e-3
    for iteration in range(FEATURE_GN_STEPS):
        cost, grad, normal = _feature_normal(rotations, focal, observations, linearize=True)
        normal = normal[np.ix_(free, free)]
        scale = np.maximum(normal.diagonal(), 1e-6)
        delta = np.zeros(grad.size)
        improvement = 0.
        for _ in range(6):
            delta[free] = np.linalg.solve(normal + np.diag(damping*scale), -grad[free])
            candidate, trial_focal = _project_feature_update(rotations, focal, delta, root)
            trial_cost = _feature_normal(candidate, trial_focal, observations)
            if trial_cost < cost:
                rotations, focal = candidate, trial_focal
                damping = max(damping*.3, 1e-7)
                improvement = cost - trial_cost
                break
            damping *= 10
        if improvement < 1e-8:
            break
    return rotations, focal


@jax.jit
def correct_lens_shading(images):
    h, w = images.shape[-2:]
    x = jnp.linspace(-1., 1., w)
    y = jnp.linspace(-1., 1., h) * (h / w)
    return images / (1 - .18 * (x[None, :]**2 + y[:, None]**2))


def _factor_columns(pairs, count=24):
    axes = np.arange(3)
    return np.column_stack((3*pairs[:, 0, None] + axes, 3*pairs[:, 1, None] + axes,
                            np.full(len(pairs), 3*count))).astype(np.int32)


def align_feature_graph(rotations, connected, nominal):
    levelled = level_camera_rotations(rotations, connected)[connected]
    heading = slot_grid_heading(levelled, nominal[connected])
    initial = nominal.copy()
    initial[connected] = rot_y(-heading).astype(nominal.dtype) @ levelled
    return initial


def nominal_slot_rotations(dtype) -> np.ndarray:
    return np.stack([pose_to_R(*pose) for pose in capture_plan()]).astype(dtype)


def reconstruct_case(image_dir, device):
    photos, images, identities = load_public_inputs(image_dir, device)
    template = nominal_slot_rotations(images.dtype)
    edges, size = match_rgb_features(photos, device)
    del photos
    indices = infer_capture_slots(images, edges, template)
    nominal = template[indices]

    images = correct_lens_shading(images)
    by_pair = {(edge["i"], edge["j"]): edge for edge in edges}
    neighbors = labelled_match_pairs(nominal, HFOV_MIDPOINT_DEG, images.shape[-1] / images.shape[-2])
    edges = [by_pair[pair] for pair in neighbors if pair in by_pair]
    poses = fit_feature_poses(edges, size, nominal)
    rotations = poses.rotations.copy()
    connected = set(poses.connected)
    missing = tuple(sorted(set(range(len(indices))) - connected))

    if connected and missing:
        heading = slot_grid_heading(poses.rotations[poses.connected], nominal[poses.connected])
        fits = fit_weak_views(images, poses, missing, [indices[i] for i in missing],
                             heading, template, slots_known=True)
        for image, rotation in fits.items():
            rotations[image] = rotation

    horizon = np.flatnonzero(np.abs(nominal[:, 1, 2]) < 1e-6)
    anchor = select_anchor(horizon, identities)
    rotations_gpu = jnp.asarray(rotations, device=device, dtype=images.dtype)
    refined, gains = direct_refine(images, rotations_gpu, poses.hfov, missing)
    refined = anchor_frame(refined, anchor)
    hfov = jnp.asarray(poses.hfov, dtype=images.dtype)
    return np.asarray(render_erp(images, stabilize_rotations(refined), hfov, gains))


def make_erp(image_dir: str | Path, output_path: str | Path) -> Path:
    image_dir = Path(image_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cv2.setNumThreads(1)
    device = _initialize_gpu()
    with jax.default_device(device):
        pixels = reconstruct_case(image_dir, device)

    with tempfile.TemporaryDirectory(dir=output_path.parent) as directory:
        staged = Path(directory) / output_path.name
        _, data = cv2.imencode(".png", cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR))
        staged.write_bytes(data)
        staged.replace(output_path)
    return output_path


@cache
def _register_renderer(device):
    architecture = str(device.compute_capability).replace(".", "")
    digest = hashlib.sha256(CUDA_SOURCE.read_bytes() + jaxlib.__version__.encode()).hexdigest()[:16]
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    library = BUILD_DIR / f"erp_sm{architecture}_{digest}.so"
    if not library.is_file():
        nvcc = (os.environ.get("CUDACXX") or shutil.which("nvcc") or
                next((str(path) for path in (Path(sys.prefix) / "bin/nvcc", Path("/usr/local/cuda/bin/nvcc"))
                      if path.is_file()), "nvcc"))
        with tempfile.TemporaryDirectory(dir=BUILD_DIR) as directory:
            staged = Path(directory) / library.name
            subprocess.run([nvcc, "-O3", "-std=c++17", "--shared", "-Xcompiler=-fPIC",
                            "--cudart=static", "--fmad=false", f"-arch=sm_{architecture}",
                            "-I", jax.ffi.include_dir(), str(CUDA_SOURCE), "-o", str(staged)], check=True)
            staged.replace(library)
    module = ctypes.CDLL(str(library))
    jax.ffi.register_ffi_target("ondivice_erp_png", jax.ffi.pycapsule(module.OnDeviceErpPng), platform="CUDA")
    jax.ffi.register_ffi_target("ondivice_erp_reference", jax.ffi.pycapsule(module.OnDeviceErpReference), platform="CUDA")
    return module


def _initialize_gpu():
    jax.config.update("jax_compilation_cache_dir", str(BUILD_DIR / "jax"))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    device = jax.local_devices(backend="gpu")[0]
    _register_renderer(device)
    return device
