"""Render two recorded MuJoCo state traces side by side."""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from run_experiment import PUSH_END, PUSH_START, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--recording", type=Path, default=Path("results/replay.npz"))
    parser.add_argument("--output", type=Path, default=Path("results/panda_torque_control.mp4"))
    args = parser.parse_args()
    model, _, _ = load_model(args.model)
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [0.20, 0, 0.55]
    camera.distance = 1.65
    camera.azimuth = 125
    camera.elevation = -20
    title = ImageFont.load_default(size=23)
    label = ImageFont.load_default(size=17)
    methods = (("pd_gravity", "PD + gravity"), ("computed_torque", "Computed torque"))

    with (np.load(args.recording) as recording,
          mujoco.Renderer(model, height=432, width=640) as renderer,
          imageio.get_writer(args.output, fps=24, codec="libx264", pixelformat="yuv420p") as video):
        times = recording["time"]
        poses = {name: recording[name] for name, _ in methods}
        errors = {name: recording[f"{name}_error"] for name, _ in methods}
        for time in np.arange(0, times[-1], 0.5 / 24):
            index = min(int(np.searchsorted(times, time)), len(times) - 1)
            frame = Image.new("RGB", (1280, 544), "#0f2335")
            draw = ImageDraw.Draw(frame)
            draw.text((24, 12), "Panda joint torque control / external force test",
                      font=title, fill="white")
            hit = PUSH_START <= time < PUSH_END
            draw.text((24, 49), f"Simulated time {time:.2f} s  |  0.5x playback  |  "
                      + ("15 N lateral force active" if hit else "Nominal payload"),
                      font=label, fill="#ffba72" if hit else "#b9d5e6")
            for panel, (name, heading) in enumerate(methods):
                data.qpos[:] = poses[name][index]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera)
                frame.paste(Image.fromarray(renderer.render()), (panel * 640, 76))
                draw.text((panel * 640 + 24, 512),
                          f"{heading}   |   max joint error {np.rad2deg(errors[name][index]):.2f} deg",
                          font=label, fill="white")
            video.append_data(np.asarray(frame))


if __name__ == "__main__":
    main()
