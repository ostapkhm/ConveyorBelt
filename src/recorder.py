import mujoco
from pathlib import Path
import imageio.v2 as imageio


class Recorder:
    def __init__(self, model, camera="back", fps=30, height=480, width=640):
        self.renderer = mujoco.Renderer(model, height, width)
        self.camera = camera
        self.fps = fps
        self.frames = []
        self.t0 = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.renderer.close()
        return False

    def capture(self, data):
        if self.t0 is None:
            self.t0 = data.time
        if len(self.frames) < (data.time - self.t0) * self.fps:
            self.renderer.update_scene(data, self.camera)
            self.frames.append(self.renderer.render())

    def save(self, path, fps=None):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        imageio.mimwrite(path, self.frames, fps=fps or self.fps)
        print(f"saved {path}  ({len(self.frames)} frames)")
