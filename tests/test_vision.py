import asyncio

import numpy as np

from so101_rl.prompts import initial_messages
from so101_rl.sim.env import SO101Env, build_model
from so101_rl.vision import OBS_HEIGHT, OBS_WIDTH, observe


def test_observe_from_worker_threads_and_concurrent_video():
    # Mirrors the VLM agent loop: skills run on pool threads, frames on the render thread,
    # while another episode renders its video on a pool thread.
    model = build_model()

    async def episode(seed):
        env = SO101Env("place", seed=seed, model=model)
        env.start_recording()
        first = await observe(env)
        await asyncio.to_thread(env.move_to, 20, 0, 6)
        after = await observe(env)
        video = await asyncio.to_thread(env.render_recording, 64, 48)
        return first, after, video

    async def main():
        return await asyncio.gather(*(episode(s) for s in range(4)))

    results = asyncio.run(main())
    for first, after, video in results:
        assert first.size == (OBS_WIDTH, OBS_HEIGHT)
        assert not np.array_equal(np.asarray(first), np.asarray(after))
        assert len(video) > 2
    # each episode's own cube/target layout shows up in its frames
    assert len({np.asarray(first).tobytes() for first, _, _ in results}) == 4


def test_vision_prompt_mentions_the_camera():
    env = SO101Env("lift", seed=0)
    assert "camera image" in initial_messages(env, vision=True)[0]["content"]
    assert "camera image" not in initial_messages(env)[0]["content"]
