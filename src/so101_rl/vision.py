"""Camera image observations for the VLM policy.

EGL contexts are bound to the thread that created them, while verl runs tool calls on
arbitrary `asyncio.to_thread` pool threads. So every observation frame in a process is
rendered on one dedicated thread that owns the `mujoco.Renderer`; callers hand it a state
snapshot (`SO101Env.snapshot`) rather than the live env.
"""

from __future__ import annotations

import asyncio
import functools
import threading
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np
from PIL import Image

from .sim.env import _RENDER_LOCK, SO101Env

# Qwen3-VL: 16 px patches with 2x2 merging -> (320/32) * (256/32) = 80 tokens per frame.
# 320*256 is also above the processor's 65536-pixel minimum, so no resizing happens.
OBS_WIDTH = 320
OBS_HEIGHT = 256
OBS_CAMERA = "obs"


class _RenderThread:
    def __init__(self):
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="so101-render")
        self._local = threading.local()  # only ever touched from the executor's thread

    def _render(self, model: mujoco.MjModel, qpos: np.ndarray, target_xy: np.ndarray) -> np.ndarray:
        cache = getattr(self._local, "cache", None)
        if cache is None or cache[0] is not model:
            if cache is not None:
                cache[2].close()
            cache = (model, mujoco.MjData(model), mujoco.Renderer(model, OBS_HEIGHT, OBS_WIDTH))
            self._local.cache = cache
        _, data, renderer = cache
        data.qpos[:] = qpos
        target_site = model.site("target").id
        # The model is shared with other envs (and with video rendering), so hold the lock
        # while the target site carries this episode's position.
        with _RENDER_LOCK:
            model.site_pos[target_site][:2] = target_xy
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=OBS_CAMERA)
            return renderer.render()

    async def render(self, env: SO101Env) -> Image.Image:
        qpos, target_xy = env.snapshot()
        loop = asyncio.get_running_loop()
        pixels = await loop.run_in_executor(self._executor, self._render, env.model, qpos, target_xy)
        return Image.fromarray(pixels)


@functools.cache
def _render_thread() -> _RenderThread:
    return _RenderThread()


async def observe(env: SO101Env) -> Image.Image:
    """Camera image of `env`'s current state, rendered on this process's render thread."""
    return await _render_thread().render(env)
