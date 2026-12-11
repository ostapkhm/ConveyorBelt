"""HIL-SERL learner with one fix injected, without editing LeRobot: offline-buffer images in [0, 1].

The bug (LeRobot v0.7.0): make_dataset() always loads images as uint8 in [0, 255]
(return_uint8=True, datasets/factory.py), and ReplayBuffer.from_lerobot_dataset() copies them into
float32 storage without dividing by 255. Online transitions from the actor arrive in [0, 1] (the env
processor converts them). So the offline half of every batch (the demos) had images ~255x too bright
after ImageNet normalisation, and the checkpoint dump of the offline buffer crashed the learner
("image data type is float ... range is [0.0, 255.0]").

The fix: after from_lerobot_dataset() fills the buffer, divide its image entries by 255 if they are
above 1. The check makes it a no-op on resume (dataset_offline is reloaded in [0, 1]) and if LeRobot
fixes it upstream. Interventions added later during training already arrive in [0, 1].

Needs policy.concurrency.learner = "threads" (the default here): with "processes", spawned children
re-import LeRobot without this patch.

Run from the repo root, before the actor:
    uv run experiments/hil-serl/run_learner.py --config_path=experiments/hil-serl/configs/train_config.json
"""

import logging

from lerobot.rl import learner
from lerobot.rl.buffer import ReplayBuffer

_orig_from_lerobot_dataset = ReplayBuffer.from_lerobot_dataset.__func__


def _images_to_unit_range(buffer: ReplayBuffer) -> None:
    """Divide filled image entries by 255 if they are in [0, 255] (in place)."""
    stores = [buffer.states] if buffer.optimize_memory else [buffer.states, buffer.next_states]
    for store in stores:
        for key, tensor in store.items():
            if "image" not in key or buffer.size == 0:
                continue
            filled = tensor[: buffer.size]
            peak = float(filled.max())
            if peak > 1.0:
                filled.div_(255.0)
                logging.info(f"[run_learner] {key}: offline images rescaled from [0, {peak:.0f}] to [0, 1]")


def from_lerobot_dataset(cls, *args, **kwargs):
    buffer = _orig_from_lerobot_dataset(cls, *args, **kwargs)
    _images_to_unit_range(buffer)
    return buffer


ReplayBuffer.from_lerobot_dataset = classmethod(from_lerobot_dataset)

if __name__ == "__main__":
    learner.train_cli()
