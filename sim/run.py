"""Gang des Quadbot simulieren und anzeigen.

    python -m sim.run                       # Kriechgang, interaktives Fenster
    python -m sim.run --gait trot           # Trab
    python -m sim.run --heading 0           # auf ein Bein zu laufen
    python -m sim.run --distance 800        # 80 cm weit laufen
    python -m sim.run --video gang.mp4      # als Video speichern statt Fenster
    python -m sim.run --gif gang.gif        # als GIF (groß, nur für kurze Läufe)
"""
import argparse

import numpy as np

from .gait import Gait, GaitParams, stability_margin
from .kinematics import LIMIT, MODEL, Robot


def simulate(robot, gait, cycles, fps):
    n = int(cycles * gait.p.period * fps)
    frames, q = [], None
    for k in range(n):
        t = k / fps
        body_T, feet, swing = gait.state(t)
        q, err = robot.solve(body_T, feet, q)
        margin = stability_margin(body_T[[0, 2], 3], feet, swing)
        frames.append(dict(t=t, body=body_T, track=gait.nominal(t), feet=feet, swing=swing, q=q.copy(), err=err, margin=margin))
    return frames


def report(robot, frames):
    q = np.array([f["q"] for f in frames])            # (frames, legs, 3)
    err = np.array([f["err"] for f in frames])
    margin = np.array([f["margin"] for f in frames])
    print("\nGelenkwinkel über den Gang (Grad, 0 = CAD-Stellung):")
    for i, leg in enumerate(robot.legs):
        r = np.degrees(q[:, i, :])
        print(f"  {leg.key} ({leg.name:24s}) "
              + "  ".join(f"{n}: {r[:, j].min():+6.1f} … {r[:, j].max():+6.1f}"
                          for j, n in enumerate(("Hüfte", "Knie", "Fuß"))))
    over = np.abs(q) > LIMIT
    if over.any():
        print(f"  ⚠ Servobereich ±{np.degrees(LIMIT):.0f}° in {over.any(axis=(1, 2)).sum()} Frames überschritten")
    print(f"IK-Restfehler max: {err.max():.3f} mm" + ("  ⚠ Fuß nicht erreichbar" if err.max() > 0.5 else ""))
    finite = margin[np.isfinite(margin)]
    print(f"Stabilitätsreserve min: {finite.min():+.1f} mm "
          + ("(statisch stabil)" if finite.min() > 0 else "(Schwerpunkt verlässt Stützfläche – nur dynamisch stabil)"))


def show(robot, frames, out=None, fps=30, follow=True, heading=45.0):
    import pyvista as pv

    data = np.load(MODEL / "model.npz")

    def mesh(name):
        v, f, c = data[f"{name}_v"], data[f"{name}_f"], data[f"{name}_c"]
        m = pv.PolyData(v, np.hstack([np.full((len(f), 1), 3), f]).ravel())
        m.cell_data["rgb"] = c
        return m

    pl = pv.Plotter(off_screen=out is not None, window_size=(1280, 800))
    pl.set_background("#2b2f36", top="#4a515c")
    actors = {"body": pl.add_mesh(mesh("body"), scalars="rgb", rgb=True, smooth_shading=True)}
    for leg in robot.legs:
        for part in ("knie", "wade", "fuss"):
            name = f"{leg.key}_{part}"
            actors[name] = pl.add_mesh(mesh(name), scalars="rgb", rgb=True, smooth_shading=True)

    # Boden
    path = np.array([f["body"][:3, 3] for f in frames])
    c = path.mean(axis=0)
    span = np.ptp(path[:, [0, 2]], axis=0).max() + 600
    ground = pv.Plane(center=(c[0], robot.ground_y - 0.5, c[2]), direction=(0, 1, 0),
                      i_size=span, j_size=span, i_resolution=int(span // 50), j_resolution=int(span // 50))
    pl.add_mesh(ground, color="#3a3f47", show_edges=True, edge_color="#555b66")

    # Stützpolygon, Schwerpunkt, Fußspuren
    poly = pv.PolyData(np.zeros((5, 3)), lines=np.array([5, 0, 1, 2, 3, 4]))
    pl.add_mesh(poly, color="#4cc9f0", line_width=4)
    com = pv.Sphere(radius=5)
    com_actor = pl.add_mesh(com, color="#f72585")
    trails = [pv.PolyData(np.array([f["feet"][i] for f in frames])) for i in range(len(robot.legs))]
    for tr in trails:
        tr.lines = np.hstack([[len(tr.points)], np.arange(len(tr.points))])
        pl.add_mesh(tr, color="#ffd166", line_width=2, opacity=0.6)
    label = pl.add_text("", position="upper_left", font_size=11, color="white")

    def update(k):
        f = frames[k % len(frames)]
        for leg, q in zip(robot.legs, f["q"]):
            for part, T in zip(("knie", "wade", "fuss"), leg.link_transforms(q)):
                actors[f"{leg.key}_{part}"].user_matrix = f["body"] @ T
        actors["body"].user_matrix = f["body"]
        st = f["feet"][~f["swing"]].copy()
        st[:, 1] = robot.ground_y + 1
        cen = st.mean(axis=0)
        st = st[np.argsort(np.arctan2(st[:, 2] - cen[2], st[:, 0] - cen[0]))]
        pts = np.vstack([st, st[:1]])
        poly.points = np.vstack([pts, np.repeat(pts[-1:], 5 - len(pts), axis=0)])[:5]
        com_actor.position = (f["body"][0, 3], robot.ground_y + 1, f["body"][2, 3])
        if follow:  # Kamera fährt mit (ohne das Seitwärtspendeln)
            pl.camera.focal_point = (f["track"][0], -40, f["track"][2])
            pl.camera.position = (f["track"][0] + cam_off[0], cam_off[1], f["track"][2] + cam_off[2])
        dist = np.linalg.norm(f["track"][[0, 2]])
        label.SetText(2, f"t = {f['t']:5.2f} s   Strecke: {dist / 10:5.1f} cm   Stabilität: {f['margin']:+5.1f} mm   "
                         f"Beine in der Luft: {int(f['swing'].sum())}")

    # Kamera schräg von der Seite (60° neben der Laufrichtung, leicht von vorn)
    h = np.radians(heading + 60)
    cam_off = (850 * np.cos(h), 420, 850 * np.sin(h))
    if follow:
        pl.camera_position = [cam_off, (0, -40, 0), (0, 1, 0)]
    else:
        far = 1 + np.ptp(path[:, [0, 2]], axis=0).max() / 500
        pl.camera_position = [(c[0] + cam_off[0] * far, 420 * far, c[2] + cam_off[2] * far), (c[0], -40, c[2]), (0, 1, 0)]
    update(0)
    if out:
        if out.lower().endswith(".gif"):
            pl.open_gif(out, fps=fps)
        else:
            pl.open_movie(out, framerate=fps, quality=7)
        for k in range(len(frames)):
            update(k)
            pl.write_frame()
        pl.close()
        print(f"gespeichert: {out}")
    else:
        pl.add_timer_event(max_steps=10**9, duration=int(1000 / fps), callback=update)
        pl.show(title="Quadbot – Gangsimulation")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gait", choices=("creep", "trot"), default="creep")
    ap.add_argument("--heading", type=float, default=45.0,
                    help="Laufrichtung in Grad (45 = zwischen zwei Beinen, 0 = auf ein Bein zu)")
    ap.add_argument("--stride", type=float, default=40.0, help="Schrittlänge mm")
    ap.add_argument("--height", type=float, default=25.0, help="Fußhub mm")
    ap.add_argument("--period", type=float, default=None, help="Zykluszeit s (creep 2.4, trot 0.8)")
    ap.add_argument("--sway", type=float, default=40.0, help="Rumpfverschiebung mm (creep)")
    ap.add_argument("--sway-mode", choices=("smooth", "step"), default="smooth",
                    help="Schwerpunktausgleich: smooth = durchgehend, step = schieben und halten")
    ap.add_argument("--four-feet", type=float, default=0.3,
                    help="Anteil jedes Taktes mit allen 4 Füßen am Boden (creep)")
    ap.add_argument("--lift", type=float, default=15.0, help="Rumpf höher/tiefer als im CAD, mm")
    ap.add_argument("--distance", type=float, default=400.0, help="Laufstrecke in mm")
    ap.add_argument("--cycles", type=float, help="Anzahl Gangzyklen (statt --distance)")
    ap.add_argument("--static-camera", action="store_true", help="Kamera fest statt mitfahrend")
    ap.add_argument("--video", help="MP4-Datei statt Fenster")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--gif", help="GIF-Datei statt Fenster")
    ap.add_argument("--no-view", action="store_true", help="nur rechnen und Werte ausgeben")
    a = ap.parse_args()

    period = a.period or (2.4 if a.gait == "creep" else 0.8)
    robot = Robot()
    gait = Gait(robot, GaitParams(gait=a.gait, heading_deg=a.heading, stride=a.stride, step_height=a.height,
                                  period=period, sway=a.sway, body_lift=a.lift,
                                  sway_mode=a.sway_mode, shift_frac=a.four_feet))
    cycles = a.cycles or a.distance / a.stride
    frames = simulate(robot, gait, cycles, a.fps)
    print(f"{cycles:.1f} Zyklen, {cycles * period:.1f} s, {cycles * a.stride / 10:.0f} cm")
    report(robot, frames)
    if not a.no_view:
        show(robot, frames, a.video or a.gif, a.fps, follow=not a.static_camera, heading=a.heading)


if __name__ == "__main__":
    main()
