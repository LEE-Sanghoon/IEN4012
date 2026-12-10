import argparse
from pathlib import Path
from threading import Lock
import time

import mujoco
from mujoco.studio import app, launch_web, messages, plugin, sim, viewer_protocol
from mujoco.studio.dear_imgui import dear_imgui as imgui


def wheel_torques(up, down, left, right):
    forward = 0.25 * (int(up) - int(down))
    turn = 0.12 * (int(left) - int(right))
    return forward - turn, forward + turn


def imgui_key(name, fallback):
    # Support bindings exposing C-style constants or a scoped key enum.
    for prefix in ("Key_", "ImGuiKey_"):
        if hasattr(imgui, prefix + name):
            return getattr(imgui, prefix + name)
    for enum_name in ("Key", "ImGuiKey", "Key_"):
        enum = getattr(imgui, enum_name, None)
        if enum is not None and hasattr(enum, name):
            return getattr(enum, name)
    return fallback


class Keyboard(plugin.ViewerPlugin):
    def __init__(self):
        self.keys = tuple(imgui_key(name, code) for name, code in (
            ("UpArrow", 515), ("DownArrow", 516),
            ("LeftArrow", 513), ("RightArrow", 514),
        ))
        self.lock = Lock()
        self.latest = (0.0, (0.0, 0.0))

    @messages.handler
    def draw(self, _: messages.BuildGuiEvent) -> None:
        pressed = [imgui.IsKeyDown(key) for key in self.keys]
        with self.lock:
            self.latest = time.monotonic(), wheel_torques(*pressed)

    def read(self):
        with self.lock:
            updated, torques = self.latest
        return torques if time.monotonic() - updated < 0.25 else (0.0, 0.0)


class Playback(plugin.SimPlugin):
    def __init__(self):
        self.paused = False
        self.speed = 100.0

    @messages.handler
    def update(self, state: messages.StepControlSnapshot) -> None:
        self.paused = state.pause_state != sim.PauseState.UNPAUSED
        self.speed = state.speed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(__file__).resolve().parent / "../model" / "race_stadium.xml")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(args.model.resolve()))
    data = mujoco.MjData(model)
    
    mujoco.mj_forward(model, data)
    keyboard = Keyboard()
    playback = Playback()
    config = viewer_protocol.ViewerConfig(title="Race Robot", http_port=args.port)

    with launch_web.launch(config, plugins=[app.App(), keyboard, playback]) as viewer:
        active_model = None
        motors = None
        while viewer.is_running():
            start = time.monotonic()
            model, data = viewer.sync(model, data)
            if model is not active_model:
                active_model = model
                left = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "motor_left")
                right = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "motor_right")
                motors = (left, right) if min(left, right) >= 0 else None

            if motors is not None:
                data.ctrl[motors[0]], data.ctrl[motors[1]] = keyboard.read()

            steps = max(1, round((1 / 60) / model.opt.timestep))
            if not playback.paused:
                mujoco.mj_step(model, data, nstep=steps)
            period = steps * model.opt.timestep * 100 / max(playback.speed, 1.0)
            time.sleep(max(0.0, period - (time.monotonic() - start)))


if __name__ == "__main__":
    main()