"""Quadbot interaktiv steuern.

    .venv/bin/python -m sim.interactive

Tasten (gedrückt halten):
    W / S   oder  ↑ / ↓     vorwärts / rückwärts
    A / D                   seitwärts links / rechts
    Q / E   oder  ← / →     drehen links / rechts
    R / F                   Rumpf höher / tiefer (fließend)
    O / I                   Füße weiter außen / innen (Spreizung)
    U / J                   Hinterteil hoch / runter (Neigung)
    Y / X                   nach links / rechts kippen
    M                       Neigen und Kippen zurück auf gerade (Mitte)
Tasten (antippen):
    G       nächste Gangart (Kriechgang lateral / diagonal / unterbrochen, Wellengang, Trab)
    5 / 6   Wellengang: weniger / mehr Bodenkontakt (Richtung Trab / Richtung Kriechgang)
    1 / 2   Takt langsamer / schneller
    3 / 4   Schritte kürzer / länger
    H / N   Fußhub höher / niedriger
    K       Kamera folgt an/aus
    Maus    Kamera drehen / zoomen wie gewohnt
"""
import time
from collections import deque

import numpy as np

from .controller import Controller
from .gait import stability_margin
from .kinematics import LIMIT, MODEL, Robot

HOLD = {
    "w": (1, 0, 0), "up": (1, 0, 0),
    "s": (-1, 0, 0), "down": (-1, 0, 0),
    "a": (0, 1, 0), "d": (0, -1, 0),
    "q": (0, 0, 1), "left": (0, 0, 1),
    "e": (0, 0, -1), "right": (0, 0, -1),
}
GAIT_NAMES = {
    "creep": "Kriechgang (Lateralfolge)",
    "creep_diag": "Kriechgang (Diagonalfolge)",
    "crawl_stop": "Unterbrochener Kriechgang",
    "wave": "Wellengang",
    "trot": "Trab",
}
GAIT_ORDER = list(GAIT_NAMES)
TRAIL = 400
SERVO_SPEED = 600.0   # °/s, MG92B laut Datenblatt (0,10 s / 60° bei 6 V)
SERVO_WARN = 0.8      # ab 80 % wird es mit Last knapp


def main():
    import pyvista as pv

    robot = Robot()
    ctrl = Controller(robot)
    data = np.load(MODEL / "model.npz")

    def mesh(name):
        v, f, c = data[f"{name}_v"], data[f"{name}_f"], data[f"{name}_c"]
        m = pv.PolyData(v, np.hstack([np.full((len(f), 1), 3), f]).ravel())
        m.cell_data["rgb"] = c
        return m

    pl = pv.Plotter(window_size=(1400, 900), title="Quadbot – Steuerung")
    pl.set_background("#2b2f36", top="#4a515c")

    # VTK-/pyvista-Standardtasten abschalten, damit sie nicht mit der Steuerung kollidieren
    pl.iren.interactor.RemoveObservers("CharEvent")
    for k in ("q", "b", "v", "C", "Up", "Down", "plus", "minus"):
        pl.clear_events_for_key(k)

    actors = {"body": pl.add_mesh(mesh("body"), scalars="rgb", rgb=True, smooth_shading=True)}
    for leg in robot.legs:
        for part in ("knie", "wade", "fuss"):
            name = f"{leg.key}_{part}"
            actors[name] = pl.add_mesh(mesh(name), scalars="rgb", rgb=True, smooth_shading=True)

    grid = 50.0
    ground = pv.Plane(center=(0, robot.ground_y - 0.5, 0), direction=(0, 1, 0),
                      i_size=3000, j_size=3000, i_resolution=60, j_resolution=60)
    ground_actor = pl.add_mesh(ground, color="#3a3f47", show_edges=True, edge_color="#555b66")

    poly = pv.PolyData(np.zeros((5, 3)), lines=np.array([5, 0, 1, 2, 3, 4]))
    pl.add_mesh(poly, color="#4cc9f0", line_width=4)
    com_actor = pl.add_mesh(pv.Sphere(radius=5), color="#f72585")
    trails = [deque(maxlen=TRAIL) for _ in robot.legs]
    trail_meshes = []
    for _ in robot.legs:
        tm = pv.PolyData(np.zeros((2, 3)), lines=np.array([2, 0, 1]))
        pl.add_mesh(tm, color="#ffd166", line_width=2, opacity=0.6)
        trail_meshes.append(tm)

    hud = pl.add_text("", position="upper_left", font_size=11, color="white")
    warn = pl.add_text("", position="upper_right", font_size=12, color="#ff6b6b")
    pl.add_text("W/S ↑/↓ vor/zurück   A/D seitwärts   Q/E ←/→ drehen   G Gangart   5/6 Bodenkontakt (Welle)   "
                "1/2 Takt   3/4 Schritt   R/F Höhe   O/I Spreizung   U/J Neigen   Y/X Kippen   M gerade   H/N Fußhub   K Kamera", position="lower_left", font_size=9, color="#c0c6d0")

    body_v = data["body_v"]
    clearance0 = float(np.percentile(body_v[:, 1], 0.1) - robot.ground_y)  # Rumpfunterkante über Boden
    pressed = set()
    state = dict(w_hist=deque(maxlen=45), q=None, last=time.perf_counter(), follow=True, prev_pos=np.zeros(3), body=None)

    def on_press(obj, _):
        k = obj.GetKeySym().lower()
        if k in HOLD or k in ("r", "f", "o", "i", "u", "j", "y", "x"):
            pressed.add(k)
            return
        s = ctrl.s
        if k == "g":
            cur = ctrl.pending_gait or ctrl.gait
            ctrl.set_gait(GAIT_ORDER[(GAIT_ORDER.index(cur) + 1) % len(GAIT_ORDER)])
        elif k == "5":
            ctrl.set_duty(s.duty - 0.025)
        elif k == "6":
            ctrl.set_duty(s.duty + 0.025)
        elif k == "1":
            s.period[ctrl.gait] = min(s.period[ctrl.gait] * 1.1, 6.0)
        elif k == "2":
            s.period[ctrl.gait] = max(s.period[ctrl.gait] / 1.1, 0.3)
        elif k == "3":
            s.stride[ctrl.gait] = max(s.stride[ctrl.gait] - 5, 10)
        elif k == "4":
            s.stride[ctrl.gait] = min(s.stride[ctrl.gait] + 5, max(ctrl.stride_max(), s.stride[ctrl.gait]))
        elif k == "h":
            s.step_height = min(s.step_height + 5, 50)
        elif k == "n":
            s.step_height = max(s.step_height - 5, 5)
        elif k == "m":
            s.pitch_deg = 0.0
            s.roll_deg = 0.0
        elif k == "k":
            state["follow"] = not state["follow"]

    def spread_limited():
        lo, hi = ctrl.width_band(ctrl.h)
        hs_, offs = ctrl.s.width_table[ctrl.fam]
        raw = float(np.interp(ctrl.h, hs_, offs)) + ctrl.s.spread
        return raw < lo - 0.5 or raw > hi + 0.5

    def on_release(obj, _):
        pressed.discard(obj.GetKeySym().lower())

    pl.iren.interactor.AddObserver("KeyPressEvent", on_press)
    pl.iren.interactor.AddObserver("KeyReleaseEvent", on_release)

    def update(*_):
        now = time.perf_counter()
        dt = min(now - state["last"], 0.05)
        state["last"] = now
        cmd = np.clip(sum((np.array(HOLD[k]) for k in pressed if k in HOLD), np.zeros(3)), -1, 1)
        hs = ctrl.s
        if "r" in pressed:
            hs.height = min(hs.height + hs.height_rate * dt, hs.stand_range[1])
        if "f" in pressed:
            hs.height = max(hs.height - hs.height_rate * dt, hs.stand_range[0])
        if "u" in pressed or "j" in pressed:
            step = hs.pitch_rate * dt * (1 if "u" in pressed else -1)
            hs.pitch_deg = float(np.clip(hs.pitch_deg + step, -30, 30))
            pt, rt = ctrl.tilt_targets()
            if abs(hs.pitch_deg) > abs(pt) + 1:    # nicht über die Grenze hinaus aufziehen
                hs.pitch_deg = pt + np.sign(hs.pitch_deg) * 1
        if "y" in pressed or "x" in pressed:
            step = hs.pitch_rate * dt * (1 if "x" in pressed else -1)
            hs.roll_deg = float(np.clip(hs.roll_deg + step, -30, 30))
            pt, rt = ctrl.tilt_targets()
            if abs(hs.roll_deg) > abs(rt) + 1:     # nicht über die Grenze hinaus aufziehen
                hs.roll_deg = rt + np.sign(hs.roll_deg) * 1
        if "o" in pressed or "i" in pressed:
            lo, hi = ctrl.width_band(ctrl.h)
            base = float(np.interp(ctrl.h, *ctrl.s.width_table[ctrl.fam]))  # automatische Spurweite
            step = hs.spread_rate * dt * (1 if "o" in pressed else -1)
            # nicht über das machbare Band hinaus verstellen
            hs.spread = float(np.clip(hs.spread + step, min(lo - base, hs.spread), max(hi - base, hs.spread)))

        body_T, feet, swing = ctrl.step(dt, cmd)
        q, err = robot.solve(body_T, feet, state["q"])
        if state["q"] is not None and dt > 0:
            w = np.degrees(np.abs(q - state["q"]).max()) / dt
            state["w_hist"].append(w)
        state["q"] = q
        servo_pct = 100 * max(state["w_hist"], default=0) / SERVO_SPEED

        for leg, ql in zip(robot.legs, q):
            for part, T in zip(("knie", "wade", "fuss"), leg.link_transforms(ql)):
                actors[f"{leg.key}_{part}"].user_matrix = body_T @ T
        actors["body"].user_matrix = body_T

        # Stützpolygon + Schwerpunkt
        st = feet[~swing].copy()
        if len(st):
            st[:, 1] = robot.ground_y + 1
            cen = st.mean(axis=0)
            st = st[np.argsort(np.arctan2(st[:, 2] - cen[2], st[:, 0] - cen[0]))]
            pts = np.vstack([st, st[:1]])
            poly.points = np.vstack([pts, np.repeat(pts[-1:], 5 - len(pts), axis=0)])[:5]
        com = body_T[:3, 3]
        com_actor.position = (com[0], robot.ground_y + 1, com[2])
        margin = stability_margin(com[[0, 2]], feet, swing)

        for i, tm in enumerate(trail_meshes):
            trails[i].append(feet[i].copy())
            pts = np.array(trails[i])
            if len(pts) >= 2:
                tm.points = pts
                tm.lines = np.hstack([[len(pts)], np.arange(len(pts))])

        # Boden im Raster mitziehen, Kamera mitführen
        ground_actor.position = (np.round(com[0] / grid) * grid, 0, np.round(com[2] / grid) * grid)
        delta = ctrl.pos - state["prev_pos"]
        state["prev_pos"] = ctrl.pos.copy()
        if state["follow"]:
            cam = pl.camera
            cam.position = tuple(np.array(cam.position) + delta)
            cam.focal_point = tuple(np.array(cam.focal_point) + delta)

        v = ctrl.cmd
        vmax, wmax = ctrl.limits()
        hud.SetText(2, (
            f"{GAIT_NAMES[ctrl.gait]}"
            + (f" {ctrl.s.duty * 100:.0f} % Bodenkontakt" if ctrl.gait == "wave" else "")
            + (f" → {GAIT_NAMES[ctrl.pending_gait]}" if ctrl.pending_gait and ctrl.pending_gait != ctrl.gait else "")
            + f"   Takt {ctrl.s.period[ctrl.gait]:.2f} s   Schritt {ctrl.stride_eff():.0f} mm"
            + (f" (Wunsch {ctrl.s.stride[ctrl.gait]:.0f}, max {ctrl.stride_max():.0f} bei dieser Höhe)"
               if ctrl.s.stride[ctrl.gait] > ctrl.stride_eff() + 0.5 else "")
            + f"   Servo-Tempo {servo_pct:3.0f} %\n"
            f"vor {v[0]:+5.0f} mm/s   seitlich {v[1]:+5.0f} mm/s   drehen {np.degrees(v[2]):+4.0f} °/s"
            f"   (max {vmax:.0f} mm/s, {np.degrees(wmax):.0f} °/s)\n"
            f"Rumpfhöhe {ctrl.h:+.0f} mm"
            + (f" (Ziel {ctrl.s.height:+.0f}, beim Laufen {ctrl.s.walk_range[ctrl.fam][0]:+.0f}…"
               f"{ctrl.s.walk_range[ctrl.fam][1]:+.0f})" if abs(ctrl.h_target - ctrl.s.height) > 0.5 else "")
            + f"   Bodenfreiheit {ctrl.h + clearance0:.0f} mm   Spreizung {ctrl.s.spread:+.0f} mm"
            + (" (Grenze)" if spread_limited() else "")
            + f"   Spur {ctrl.r_off:+.0f} mm\n"
            + f"Neigung {np.degrees(ctrl.pitch):+.0f}° (Hinterteil {'hoch' if ctrl.pitch > 0.01 else 'runter' if ctrl.pitch < -0.01 else 'gerade'})"
            + f"   Kippen {np.degrees(ctrl.roll):+.0f}° ({'rechts runter' if ctrl.roll > 0.01 else 'links runter' if ctrl.roll < -0.01 else 'gerade'})"
            + (" – begrenzt" if abs(ctrl.s.pitch_deg - ctrl.pitch_target) > 0.5 or abs(ctrl.s.roll_deg - ctrl.roll_target) > 0.5 else "")
            + f"   Fußhub {ctrl.s.step_height:.0f} mm   "
            f"Stabilität {margin:+5.1f} mm   Beine in der Luft {int(swing.sum())}"))
        msgs = []
        if err.max() > 0.5:
            msgs.append("Fuß nicht erreichbar")
        if np.abs(q).max() > LIMIT:
            msgs.append(f"Servo über ±{np.degrees(LIMIT):.0f}° ({np.degrees(np.abs(q).max()):.0f}°)")
        if servo_pct > 100 * SERVO_WARN:
            msgs.append(f"Servos zu langsam ({servo_pct:.0f} % ihres Tempos) – Takt langsamer (1)")
        if ctrl.fam == "creep" and np.isfinite(margin) and margin < 0:
            msgs.append("kippt (Schwerpunkt außerhalb)")
        warn.SetText(3, "\n".join(msgs))

    pl.camera_position = [(650, 450, 750), (0, -40, 0), (0, 1, 0)]
    update()
    pl.add_timer_event(max_steps=10**9, duration=33, callback=update)
    pl.show()


if __name__ == "__main__":
    main()
