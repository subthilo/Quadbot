"""Vorwärts- und inverse Kinematik der vier Beine.

Koordinaten wie im CAD: mm, Y = oben. Alle Gelenkwinkel 0 = Stellung im CAD.
Pro Bein drei Gelenke: hip (senkrechte Achse), knee (Knie -> Wade),
ankle (Wade -> Fuß).
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODEL = Path(__file__).parent / "model"
JOINTS = ("hip", "knee", "ankle")
LIMIT = np.radians(90)  # MG92B: ±90° um die CAD-Stellung (Annahme)


def rot_about(point, axis, angle):
    """4x4-Matrix: Drehung um die Achse durch `point`."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    r = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k
    t = np.eye(4)
    t[:3, :3] = r
    t[:3, 3] = point - r @ point
    return t


def body_transform(pos, yaw=0.0, pitch=0.0, roll=0.0):
    """Rumpfpose: Position (x, y, z) + Gieren um Y, Nicken um Z, Rollen um X."""
    t = rot_about(np.zeros(3), (0, 1, 0), yaw) @ rot_about(np.zeros(3), (0, 0, 1), pitch) \
        @ rot_about(np.zeros(3), (1, 0, 0), roll)
    t[:3, 3] += pos
    return t


@dataclass
class Leg:
    key: str
    name: str
    points: dict
    axes: dict
    tip: np.ndarray

    @property
    def direction(self):
        """Waagerechte Richtung, in die das Bein zeigt."""
        d = np.array([self.tip[0], 0, self.tip[2]])
        return d / np.linalg.norm(d)

    def link_transforms(self, q):
        """Transformationen (im Rumpf-Koordinatensystem) für knie, wade, fuss."""
        t_knie = rot_about(self.points["hip"], self.axes["hip"], q[0])
        t_wade = t_knie @ rot_about(self.points["knee"], self.axes["knee"], q[1])
        t_fuss = t_wade @ rot_about(self.points["ankle"], self.axes["ankle"], q[2])
        return t_knie, t_wade, t_fuss

    def fk(self, q):
        return (self.link_transforms(q)[2] @ np.append(self.tip, 1))[:3]

    def ik(self, target, q0=None, iters=50):
        """Gelenkwinkel, damit die Fußspitze `target` (Rumpf-KS) erreicht.

        Gedämpfte kleinste Quadrate, warm gestartet mit q0.
        Gibt (q, Restfehler in mm) zurück.
        """
        q = np.zeros(3) if q0 is None else np.array(q0, float)
        lam = 10.0
        e = target - self.fk(q)
        err = np.linalg.norm(e)
        for _ in range(iters):
            if err < 1e-3:
                break
            j = np.empty((3, 3))
            p0 = self.fk(q)
            for k in range(3):
                dq = np.zeros(3)
                dq[k] = 1e-6
                j[:, k] = (self.fk(q + dq) - p0) / 1e-6
            step = np.linalg.solve(j.T @ j + lam * np.eye(3), j.T @ e)
            n = np.linalg.norm(step)
            if n > 0.3:                       # max. ~17° pro Iteration
                step *= 0.3 / n
            q_new = q + step
            e_new = target - self.fk(q_new)
            if np.linalg.norm(e_new) < err:   # Schritt annehmen
                q, e, err = q_new, e_new, np.linalg.norm(e_new)
                lam = max(lam * 0.3, 1e-3)
            else:                             # stärker dämpfen
                lam *= 10
        return q, float(err)


class Robot:
    def __init__(self, model_dir=MODEL):
        meta = json.loads((Path(model_dir) / "model.json").read_text())
        self.legs = []
        for key, j in sorted(meta["joints"].items()):
            self.legs.append(Leg(
                key=key, name=j["name"],
                points={n: np.array(j[n]["point"]) for n in JOINTS},
                axes={n: np.array(j[n]["axis"]) for n in JOINTS},
                tip=np.array(j["foot_tip"]),
            ))
        self.ground_y = min(l.tip[1] for l in self.legs)

    def neutral_feet(self):
        """Fußpositionen in der CAD-Stellung (Rumpf-KS)."""
        return np.array([l.tip for l in self.legs])

    def solve(self, body_T, feet_world, q_prev=None):
        """IK für alle Beine. feet_world: (4,3) Fußpunkte im Welt-KS."""
        inv = np.linalg.inv(body_T)
        qs, errs = [], []
        for i, leg in enumerate(self.legs):
            target = (inv @ np.append(feet_world[i], 1))[:3]
            q, err = leg.ik(target, None if q_prev is None else q_prev[i])
            q = (q + np.pi) % (2 * np.pi) - np.pi
            if err > 0.5 or np.abs(q).max() > LIMIT:
                # in einen falschen Lösungsast gerutscht? Neu ab Grundstellung rechnen
                q2, err2 = leg.ik(target, None, iters=100)
                q2 = (q2 + np.pi) % (2 * np.pi) - np.pi
                if (err2, np.abs(q2).max()) < (err + 0.1, np.abs(q).max()):
                    q, err = q2, err2
            qs.append(q)
            errs.append(err)
        return np.array(qs), np.array(errs)
