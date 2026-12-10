import argparse
from dataclasses import dataclass
from math import hypot
from pathlib import Path
from threading import Lock
import time

import mujoco
from mujoco.studio import app, launch_web, messages, plugin, sim, viewer_protocol
from mujoco.studio.dear_imgui import dear_imgui as imgui


PENALTY_SECONDS = 5.0
CONTACT_RELEASE_SECONDS = 0.10
TIME_LIMIT = 120.0
FLOOR_NAME = "track_floor"
TIRES = ("wheel_left_tire", "wheel_right_tire")
INNER_LINE_RADIUS = 2.5
OUTER_LINE_RADIUS = 3.5
OFF_LINE_FRICTION_SCALE = 0.5


def load_race_model(path):
    spec = mujoco.MjSpec.from_file(str(path))
    # The stadium floor has priority over the tires in the original model.
    sliding, torsional, rolling = spec.geom(FLOOR_NAME).friction
    for tire in TIRES:
        spec.add_pair(
            name=f"{tire}_floor",
            geomname1=FLOOR_NAME,
            geomname2=tire,
            condim=3,
            friction=[sliding, sliding, torsional, rolling, rolling],
        )
    return spec.compile()


class WheelFriction:
    def __init__(self, model):
        self.contacts = []
        for tire in TIRES:
            geom_id = model.geom(tire).id
            pair_id = model.pair(f"{tire}_floor").id
            baseline = model.pair_friction[pair_id, :2].copy()
            self.contacts.append((geom_id, pair_id, baseline))

    def update(self, model, data):
        for geom_id, pair_id, baseline in self.contacts:
            x, y = data.geom_xpos[geom_id, :2]
            distance = hypot(max(abs(x) - 2.0, 0.0), y)
            outside_lines = distance < INNER_LINE_RADIUS or distance > OUTER_LINE_RADIUS
            scale = OFF_LINE_FRICTION_SCALE if outside_lines else 1.0
            model.pair_friction[pair_id, :2] = baseline * scale


@dataclass(frozen=True)
class Gate:
    name: str
    axis: int
    direction: int
    center: tuple
    half_width: float

    def crossing(self, before, after):
        a = self.direction * (before[self.axis] - self.center[self.axis])
        b = self.direction * (after[self.axis] - self.center[self.axis])
        if not a < 0 <= b:
            return None
        fraction = -a / (b - a)
        lateral = 1 - self.axis
        value = before[lateral] + fraction * (after[lateral] - before[lateral])
        return fraction if abs(value - self.center[lateral]) < self.half_width else None


class Lap:
    def __init__(self, model, data):
        self.wheel_friction = WheelFriction(model)
        self.reference = model.site("race_ref").id
        self.motors = (model.actuator("motor_left").id, model.actuator("motor_right").id)
        self.gates = []
        for name, axis, direction in (
            ("track_cp1", 1, 1), ("track_cp2", 0, -1),
            ("track_cp3", 1, -1), ("track_finish", 0, 1),
        ):
            site = model.site(name)
            self.gates.append(Gate(name, axis, direction, tuple(site.pos[:2]), site.size[1 - axis]))
        self.walls = {
            geom_id for geom_id in range(model.ngeom)
            if (model.geom(geom_id).name or "").startswith(("track_outer_", "track_infield"))
        }
        robot_root = model.body("race_robot").id
        self.robot_geoms = {
            geom_id for geom_id, body_id in enumerate(model.geom_bodyid)
            if model.body_rootid[body_id] == robot_root
        }
        if not self.walls or not self.robot_geoms:
            raise ValueError("The scene must contain stadium walls and robot collision geoms.")
        self.reset(data.time)

    def reset(self, now):
        self.last_time = now
        self.start_time = None
        self.last_contact = None
        self.hits = 0
        self.next_gate = 0
        self.done = False

    def contact_with_wall(self, data):
        for index in range(data.ncon):
            contact = data.contact[index]
            if contact.efc_address < 0 or contact.dist > 0:
                continue
            a, b = contact.geom1, contact.geom2
            if (a in self.walls and b in self.robot_geoms) or (b in self.walls and a in self.robot_geoms):
                return True
        return False

    def advance(self, before, after, t0, t1, wall_contact):
        self.last_time = t1
        if self.start_time is None or self.done:
            return

        if wall_contact:
            if self.last_contact is None or t0 - self.last_contact > CONTACT_RELEASE_SECONDS:
                self.hits += 1
                print(f"Wall contact #{self.hits}: +{PENALTY_SECONDS:.0f} s", flush=True)
            self.last_contact = t0

        gate = self.gates[self.next_gate]
        crossing = gate.crossing(before, after)
        if crossing is not None:
            elapsed = t0 + crossing * (t1 - t0) - self.start_time
            if elapsed <= TIME_LIMIT:
                self.next_gate += 1
                if self.next_gate == len(self.gates):
                    penalty = self.hits * PENALTY_SECONDS
                    print(
                        f"FINISH | lap {elapsed:.3f} s | wall hits {self.hits} | "
                        f"penalty +{penalty:.3f} s | total {elapsed + penalty:.3f} s",
                        flush=True,
                    )
                    self.done = True
                    return
                print(f"Passed {gate.name} at {elapsed:.3f} s", flush=True)

        x, y = after
        distance = hypot(max(abs(x) - 2.0, 0.0), y)
        if not 2.0 <= distance <= 4.0:
            print(f"DNF | off track at ({x:.3f}, {y:.3f}) m", flush=True)
            self.done = True
        elif t1 - self.start_time >= TIME_LIMIT:
            print("DNF | 120 s time limit", flush=True)
            self.done = True

    def step(self, model, data, torques):
        t0 = data.time
        if self.start_time is None and any(torques):
            self.start_time = t0
            print("START | simulation clock started", flush=True)
        before = tuple(data.site_xpos[self.reference, :2])
        self.wheel_friction.update(model, data)
        mujoco.mj_step(model, data)
        wall_contact = self.contact_with_wall(data)
        # Refresh site positions after integration for gate crossing interpolation.
        mujoco.mj_kinematics(model, data)
        after = tuple(data.site_xpos[self.reference, :2])
        self.advance(before, after, t0, data.time, wall_contact)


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

    model = load_race_model(args.model.resolve())
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    keyboard = Keyboard()
    playback = Playback()
    config = viewer_protocol.ViewerConfig(title="Race Stadium Time Attack", http_port=args.port)

    with launch_web.launch(config, plugins=[app.App(), keyboard, playback]) as viewer:
        active_model = None
        active_data = None
        lap = None
        while viewer.is_running():
            start = time.monotonic()
            model, data = viewer.sync(model, data)
            if model is not active_model or data is not active_data:
                active_model, active_data = model, data
                lap = Lap(model, data)
            elif data.time < lap.last_time - 1e-9:
                lap.reset(data.time)
                mujoco.mj_forward(model, data)
                print("RESET | ready for a new lap", flush=True)

            torques = keyboard.read()
            data.ctrl[lap.motors[0]], data.ctrl[lap.motors[1]] = torques
            steps = max(1, round((1 / 60) / model.opt.timestep))
            if not playback.paused:
                for _ in range(steps):
                    lap.step(model, data, torques)
            period = steps * model.opt.timestep * 100 / max(playback.speed, 1.0)
            time.sleep(max(0.0, period - (time.monotonic() - start)))


if __name__ == "__main__":
    main()