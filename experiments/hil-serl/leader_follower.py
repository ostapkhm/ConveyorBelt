# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Modified from LeRobot (https://github.com/huggingface/lerobot), commit f76a108b
# (https://github.com/huggingface/lerobot/commit/f76a108b, unmerged branch), for ConveyorBelt:
# terminal keys instead of pynput, follow ramp, configurable gains.

"""SO leader arm used as the intervention device, plus the terminal keys that control episodes.

SOLeaderFollower follows the follower arm with torque on while the policy acts, and goes limp
for the human to take over when the space key starts an intervention. Its settings are in
extended_config.SOLeaderFollowerConfig.
"""

import atexit
import os
import select
import sys
import termios
import threading
import tty
import time

from lerobot.teleoperators.so_leader import SOLeader
from lerobot.teleoperators.utils import TeleopEvents as E

ONE_SHOT = {"\x1b": E.FAILURE, "s": E.SUCCESS, "r": E.RERECORD_EPISODE}


class KeyboardEvents:
    """
    Terminal keys event handler (terminal must be focused): space = toggle intervention; 
    s = successful, r = rerecord, esc = failed episode.
    """

    def __init__(self):
        self.intervening = False
        self._pending = set()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._fd, self._old = None, None

    def start(self):
        self._fd = sys.stdin.fileno()
        if not os.isatty(self._fd):
            raise RuntimeError("stdin is not a terminal")
        self._old = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        atexit.register(self._restore) 
        self._thread.start()

    def _restore(self):
        if self._old is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old)
            self._old = None

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=1)
        self._restore()

    def _run(self):
        while not self._stop.is_set():
            ready, _, _ = select.select([self._fd], [], [], 0.1)
            if not ready:
                continue
            chunk = os.read(self._fd, 32).decode(errors="ignore")
            if chunk.startswith("\x1b") and len(chunk) > 1:
                continue
            for ch in chunk:
                self._on_press(ch.lower())

    def _on_press(self, ch):
        with self._lock:
            if ch == " ":
                self.intervening = not self.intervening
            elif ch in ONE_SHOT:
                self._pending.add(ONE_SHOT[ch])

    def get(self):
        with self._lock:
            p, self._pending = self._pending, set()

            return {
                E.IS_INTERVENTION:   self.intervening,
                E.SUCCESS:           E.SUCCESS in p,
                E.FAILURE:           E.FAILURE in p,
                E.RERECORD_EPISODE:  E.RERECORD_EPISODE in p,
                E.TERMINATE_EPISODE: bool(p),
            }

    def clear(self):
        """Drop pending one-shot keys (s / Esc / r)."""
        with self._lock:
            self._pending.clear()


class SOLeaderFollower(SOLeader):
    """
    Extended SOLeader that can be used both for leading (human control)
    and following (mimicking).

    There are two modes:
    1) Leading: Human controls the leader to provide follower's position (torque disabled)
    2) Following: Leader is mimicking the follower's position (torque enabled)
    """

    def __init__(self, config):
        super().__init__(config)
        
        self._intervening = False
        self.keyboard_events = KeyboardEvents()

        # Ramp for smooth initial motion when follower 
        # position is not equal to the leader one
        self._ramp_start = None
        self._ramp_t0 = None

    def _start_mimic(self) -> None:
        present = self.bus.sync_read("Present_Position")
        self.bus.sync_write("Goal_Position", present)
        self.bus.enable_torque()
        self._ramp_start, self._ramp_t0 = present, time.perf_counter()


    def connect(self, calibrate: bool = True) -> None:
        """Connect and configure for leader-follower mode."""
        super().connect(calibrate)
        
        # Configure for leader-follower mode with lower gains
        # Lower gains allow manual intervention without injury risk
        for motor in self.bus.motors:
            self.bus.write("P_Coefficient", motor, self.config.p_gain)
            self.bus.write("I_Coefficient", motor, self.config.i_gain)
            self.bus.write("D_Coefficient", motor, self.config.d_gain)

        self._start_mimic()

        # Start keyboard listener
        self.keyboard_events.start()
    
    def clear_events(self) -> None:
        """Drop s / Esc pressed after the previous episode ended (double press, press after timeout)."""
        self.keyboard_events.clear()

    @property
    def is_intervening(self) -> bool:
        return self._intervening

    def follow(self, follower_pos):
        alpha = min(1.0, (time.perf_counter() - self._ramp_t0) / self.config.ramp_s)
        goal = {
            f"{m}.pos": (1 - alpha) * self._ramp_start[m] + alpha * follower_pos[f"{m}.pos"]
            for m in self.bus.motors
        }
        self.send_feedback(goal)

    def start_episode(self) -> None:
        """New episode: hand control to the policy and glide the leader to the follower.

        The follower is moved home by reset_follower_position outside the pipeline,
        so without restarting the ramp the leader would snap to the home pose.
        """
        self.keyboard_events.intervening = False 
        self._intervening = False
        self.clear_events()
        self._start_mimic()
    
    def _set_mode(self, intervening: bool) -> None:
        if intervening == self._intervening:
            return
        self._intervening = intervening
        if intervening:
            self.bus.disable_torque()
        else:
            self._start_mimic()

    def get_teleop_events(self) -> dict:
        events = self.keyboard_events.get()
        self._set_mode(events[E.IS_INTERVENTION])
        return events

    def disconnect(self) -> None:
        self.keyboard_events.stop()
        super().disconnect()

    @property
    def action_features(self) -> dict:
        # Dataset spec of the action HIL-SERL records, not what get_action() returns (leader joints).
        return {"dtype": "float32", "shape": (5,),
                "names": ["delta_x", "delta_y", "delta_z", "delta_roll", "gripper"]}
