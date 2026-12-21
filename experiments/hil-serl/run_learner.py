"""HIL-SERL learner with fixes injected (without editing LeRobot).

1. Replay-buffer images stored as uint8 (below).
2. Resume keeps --policy.trust_remote_code (handle_resume_logic() reloads the checkpoint's
   train_config.json without the CLI args, and saved configs never carry consent) and loads the
   policy weights (actor, gripper critic, shared encoder), which LeRobot's RL resume never did.
3. Demos pinned in the offline buffer (PIN_DEMOS): the buffer is circular, and interventions are
   appended to it, so once it is full the demos are overwritten first, within minutes. The paper's
   buffer never fills, so its demos only dilute. Pinning keeps that property in a small buffer
   (12k at home); with a buffer larger than the session (cloud) it never comes into play.


uint8 images: ReplayBuffer allocates every entry as float32, so each 3x128x128 camera frame takes
4 bytes per value. Stored as uint8 the buffers hold 4x more transitions in the same RAM (as in the
paper's code), and sampling copies 4x less to the GPU. Conversions:
- add(): float [0, 1] (online transitions) -> uint8; uint8 or float in [0, 255] (demos loaded from
  the dataset, LeRobot #5411) is stored as is, so this also replaces the old fix for that bug;
- sampling: uint8 -> float [0, 1] on the GPU, inside the DrQ augmentation (which needs floats) and
  again on the returned batch for buffers without DrQ;
- checkpoint dumps write uint8 frames (the image writer accepts them) and reload in [0, 1];
- loading a dataset into a buffer (demos, and both buffers on resume) streams transitions one at a
  time instead of building a list of all of them in float32 first (~21 GB for a 26k-frame dump,
  which made resuming run out of RAM).
Rounding changes a pixel by at most 0.5/255; the frames come from uint8 cameras anyway.

Needs policy.concurrency.learner = "threads" (the default here): with "processes", spawned children
re-import LeRobot without this patch.

Run from the repo root, before the actor:
    uv run experiments/hil-serl/run_learner.py --config_path=experiments/hil-serl/configs/train_config.json
"""

import logging
from pathlib import Path

import torch

from lerobot.rl import learner
from lerobot.rl.buffer import ReplayBuffer
from lerobot.utils.constants import (
    ACTION,
    CHECKPOINTS_DIR,
    DONE,
    LAST_CHECKPOINT_LINK,
    OBS_IMAGE,
    PRETRAINED_MODEL_DIR,
    REWARD,
)
from tqdm import tqdm

import extended_config  # noqa: F401  (registers "gym_manipulator_extended" and "so_leader_follower")


def _is_image(key: str) -> bool:
    return key.startswith(OBS_IMAGE)


def _to_uint8(t: torch.Tensor) -> torch.Tensor:
    """Image to uint8 [0, 255]: float [0, 1] is scaled, uint8 and float [0, 255] are kept."""
    if t.dtype == torch.uint8:
        return t
    t = t.float()
    if t.max() <= 1.0:
        t = t * 255.0
    return t.round().clamp(0, 255).to(torch.uint8)


def _to_unit_float(t: torch.Tensor) -> torch.Tensor:
    return t.float().div(255.0) if t.dtype == torch.uint8 else t


_orig_buffer_init = ReplayBuffer.__init__
_orig_initialize_storage = ReplayBuffer._initialize_storage
_orig_add = ReplayBuffer.add
_orig_sample = ReplayBuffer.sample


def _buffer_init(self, *args, **kwargs):
    _orig_buffer_init(self, *args, **kwargs)
    augment = self.image_augmentation_function
    self.image_augmentation_function = lambda images: augment(_to_unit_float(images))


def _initialize_storage(self, state, action, complementary_info=None):
    _orig_initialize_storage(self, state, action, complementary_info)
    for key, tensor in list(self.states.items()):  # float32 tensors from torch.empty: not yet touched
        if _is_image(key):
            self.states[key] = torch.empty(tensor.shape, dtype=torch.uint8, device=self.storage_device)
            if not self.optimize_memory:
                self.next_states[key] = torch.empty(tensor.shape, dtype=torch.uint8, device=self.storage_device)
    if self.optimize_memory:
        self.next_states = self.states


def _add(self, state, action, reward, next_state, done, truncated, complementary_info=None):
    state = {k: _to_uint8(v) if _is_image(k) else v for k, v in state.items()}
    next_state = {k: _to_uint8(v) if _is_image(k) else v for k, v in next_state.items()}
    return _orig_add(self, state, action, reward, next_state, done, truncated, complementary_info)


def _sample(self, batch_size):
    batch = _orig_sample(self, batch_size)
    for part in ("state", "next_state"):
        batch[part] = {k: _to_unit_float(v) for k, v in batch[part].items()}
    return batch


ReplayBuffer.__init__ = _buffer_init
ReplayBuffer._initialize_storage = _initialize_storage
ReplayBuffer.add = _add
ReplayBuffer.sample = _sample


def _iter_transitions(dataset, state_keys):
    """ReplayBuffer._lerobotdataset_to_transitions as a generator: same transitions, one at a time.

    Upstream builds a list of every transition first, each with float32 images for state and
    next_state (~0.8 MB): ~21 GB for a 26k-frame buffer dump, before the buffer is filled, so
    resuming ran out of RAM. Each frame is also loaded once here instead of twice.
    """
    if state_keys is None:
        raise ValueError("State keys must be provided when converting LeRobotDataset to Transitions.")
    num_frames = len(dataset)
    if num_frames == 0:
        return
    first = dataset[0]
    has_done_key = DONE in first
    comp_keys = [k for k in first if k.startswith("complementary_info.")]
    current = first
    for i in tqdm(range(num_frames)):
        nxt = dataset[i + 1] if i < num_frames - 1 else None
        same_episode = nxt is not None and nxt["episode_index"] == current["episode_index"]
        done = bool(current[DONE].item()) if has_done_key else not same_episode
        state = {k: current[k].unsqueeze(0) for k in state_keys}
        next_state = {k: nxt[k].unsqueeze(0) for k in state_keys} if (not done and same_episode) else state
        comp = None
        if comp_keys:
            comp = {}
            for key in comp_keys:
                val = current[key]
                comp[key[len("complementary_info.") :]] = val.unsqueeze(0) if isinstance(val, torch.Tensor) else val
        yield {
            "state": state,
            ACTION: current[ACTION].unsqueeze(0),
            "reward": float(current[REWARD].item()),
            "next_state": next_state,
            "done": done,
            "truncated": done,  # upstream TODO: truncation uses done
            "complementary_info": comp,
        }
        current = nxt


class _LazyTransitions:
    """Stands in for the transition list in ReplayBuffer.from_lerobot_dataset, which only uses
    `if transitions`, `transitions[0]` and `for t in transitions`."""

    def __init__(self, dataset, state_keys):
        self.dataset, self.state_keys = dataset, state_keys

    def __len__(self):
        return len(self.dataset)

    def __bool__(self):
        return len(self.dataset) > 0

    def __getitem__(self, i):
        if i != 0:
            raise IndexError("only the first transition is available without building the list")
        return next(_iter_transitions(self.dataset, self.state_keys))

    def __iter__(self):
        return _iter_transitions(self.dataset, self.state_keys)


ReplayBuffer._lerobotdataset_to_transitions = staticmethod(
    lambda dataset, state_keys=None: _LazyTransitions(dataset, state_keys)
)

_orig_handle_resume_logic = learner.handle_resume_logic


def handle_resume_logic(cfg):
    """Fix two resume gaps in LeRobot's RL learner.

    1. It reloads the checkpoint config without the CLI args, losing --policy.trust_remote_code.
    2. It never loads the policy weights: make_policy() only loads them from policy.pretrained_path,
       which is None for a run started from scratch, and load_training_state() restores only the
       algorithm state (critic heads, targets, temperature) and the optimizers. So every resume
       restarted the actor, the gripper critic and the shared encoder from random weights, while
       the restored critic heads got features from that random encoder (Q fell from ~0.6 to ~0.06).
       Pointing pretrained_path at the checkpoint's pretrained_model/ makes make_policy load them.
    """
    resumed = _orig_handle_resume_logic(cfg)
    resumed.policy.trust_remote_code = cfg.policy.trust_remote_code
    weights = Path(resumed.output_dir) / CHECKPOINTS_DIR / LAST_CHECKPOINT_LINK / PRETRAINED_MODEL_DIR
    if resumed.policy.pretrained_path is None and weights.is_dir():
        resumed.policy.pretrained_path = weights
        logging.info(f"[run_learner] resume: policy weights will be loaded from {weights}")
    return resumed


learner.handle_resume_logic = handle_resume_logic

PIN_DEMOS = False  # no-op while the offline buffer is larger than all data of the run

_orig_init_offline = learner.initialize_offline_replay_buffer


def pin_first_entries(buffer: ReplayBuffer, n: int) -> None:
    """Make the circular buffer wrap to index n instead of 0, so entries [0, n) are never overwritten.

    With optimize_memory, the transition in the last slot then reads slot 0 (a demo frame) as its
    next state instead of slot n: 1 transition per buffer, the same kind of boundary error the
    upstream buffer already has at its write position (LeRobot #5284).
    """
    orig_add = buffer.add

    def add(*args, **kwargs):
        orig_add(*args, **kwargs)
        if buffer.position == 0:  # just wrapped: skip over the pinned entries
            buffer.position = n

    buffer.add = add


def initialize_offline_replay_buffer(cfg, *args, **kwargs):
    """Pin the demos at the start of the offline buffer (fresh runs only).

    On resume the buffer is reloaded from the checkpoint's dataset_offline, saved oldest-first, so
    the demos are no longer at the front and are not pinned: a resumed run can overwrite them.
    """
    buffer = _orig_init_offline(cfg, *args, **kwargs)
    if PIN_DEMOS and not cfg.resume and 0 < buffer.size < buffer.capacity:
        pin_first_entries(buffer, buffer.size)
        logging.info(f"[run_learner] {buffer.size} demo transitions pinned in the offline buffer")
    return buffer


learner.initialize_offline_replay_buffer = initialize_offline_replay_buffer

if __name__ == "__main__":
    learner.train_cli()
