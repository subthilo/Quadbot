"""Gangarten: liefern zu jeder Zeit t die Rumpfpose und die Fußpunkte (Welt-KS).

creep: Kriechgang, immer nur ein Bein in der Luft, der Rumpf weicht vor jedem
       Schritt vom anzuhebenden Bein weg (statisch stabil).
trot:  Trab, jeweils zwei gegenüberliegende Beine gleichzeitig.
"""
from dataclasses import dataclass

import numpy as np

from .kinematics import body_transform


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


@dataclass
class GaitParams:
    gait: str = "creep"
    heading_deg: float = 0.0   # Laufrichtung in der XZ-Ebene, 0° = +X
    stride: float = 40.0       # Schrittlänge pro Zyklus in mm
    step_height: float = 25.0  # Fußhub in mm
    period: float = 2.0        # Zykluszeit in s
    sway: float = 30.0         # Rumpfverschiebung beim Kriechgang in mm
    shift_frac: float = 0.3    # Anteil jedes Taktes, in dem alle 4 Füße am Boden sind
    sway_mode: str = "smooth"  # "smooth": durchgehende Pendelkurve, "step": schieben + halten
    body_lift: float = 0.0     # Rumpf höher (+) / tiefer (-) als im CAD


class Gait:
    def __init__(self, robot, p: GaitParams):
        self.robot, self.p = robot, p
        h = np.radians(p.heading_deg)
        self.d = np.array([np.cos(h), 0.0, np.sin(h)])
        self.v = p.stride / p.period
        self.neutral = robot.neutral_feet()
        self.neutral[:, 1] = robot.ground_y
        dirs = np.array([l.direction for l in robot.legs])
        n = len(robot.legs)
        T = p.period

        if p.gait == "creep":
            fwd = dirs @ self.d
            side = dirs @ np.cross([0, 1, 0], self.d)   # > 0 = links
            if np.all(np.abs(fwd) > 0.3) and np.all(np.abs(side) > 0.3):
                # Beine seitlich (X-Stellung): klassisch hinten-links, vorne-links,
                # hinten-rechts, vorne-rechts
                pick = lambda f, s: int(np.argmax(np.sign(f) * fwd + np.sign(s) * side))
                order = np.array([pick(-1, 1), pick(1, 1), pick(-1, -1), pick(1, -1)])
            else:
                # ein Bein zeigt nach vorn (Plus-Stellung): hinteres zuerst, dann reihum
                ang = np.arctan2(-side, fwd)
                order = np.argsort((ang - np.pi) % (2 * np.pi))
            slot = T / n
            self.swing_start = np.empty(n)
            for k, i in enumerate(order):
                self.swing_start[i] = k * slot + p.shift_frac * slot
            self.swing_dur = np.full(n, (1 - p.shift_frac) * slot)
            self.order, self.slot = order, slot
            # Verschiebung pro Takt: weg vom schwingenden Bein
            self.sway_targets = np.array([-dirs[i] * p.sway for i in order])
            # Zeitpunkte, zu denen der Ausschlag maximal sein soll: Mitte jedes Schwungs
            self.t_sway0 = p.shift_frac * slot + (1 - p.shift_frac) * slot / 2
            # Fourier-Koeffizienten der periodischen Interpolation durch die Zielpunkte
            k = np.arange(n)
            self.sway_c = [(self.sway_targets * np.exp(-2j * np.pi * m * k / n)[:, None]).mean(axis=0)
                           for m in range(n // 2 + 1)]
        elif p.gait == "trot":
            # gegenüberliegende Beine als Paar
            first = 0
            pair = [i for i in range(n) if dirs[i] @ dirs[first] < -0.9 or i == first]
            self.swing_start = np.array([0.0 if i in pair else T / 2 for i in range(n)])
            self.swing_dur = np.full(n, T / 2)
        else:
            raise ValueError(p.gait)

        stance = T - self.swing_dur
        self.a = self.v * stance / 2  # halbe Schrittlänge relativ zum Rumpf

    # Rumpfweg ohne Ausweichbewegung
    def nominal(self, t):
        return self.d * self.v * t

    def sway(self, t):
        if self.p.gait != "creep":
            return np.zeros(3)
        if self.p.sway_mode == "smooth":
            # glatte, periodische Kurve exakt durch die Zielpunkte (trigonometrische
            # Interpolation) – Geschwindigkeit und Beschleunigung ohne Sprünge
            n = len(self.order)
            w = 2 * np.pi / self.p.period * (t - self.t_sway0)
            out = self.sway_c[0].real.copy()
            for m in range(1, n // 2 + 1):
                term = self.sway_c[m] * np.exp(1j * m * w)
                out += (term.real if 2 * m == n else 2 * term.real)
            return out
        k = int(np.floor(t / self.slot))
        frac = (t - k * self.slot) / self.slot
        n = len(self.order)
        prev = self.sway_targets[(k - 1) % n]
        cur = self.sway_targets[k % n]
        return prev + (cur - prev) * smooth(frac / self.p.shift_frac)

    def body(self, t):
        pos = self.nominal(t) + self.sway(t)
        pos[1] += self.p.body_lift
        return body_transform(pos)

    def foot(self, i, t):
        """Fußpunkt (Welt) und ob das Bein in der Luft ist."""
        T = self.p.period
        land_off = self.swing_start[i] + self.swing_dur[i]
        tau = (t - land_off) % T          # Zeit seit der letzten Landung
        t_land = t - tau
        base = self.neutral[i] + self.d * self.a[i]
        p_land = base + self.nominal(t_land)
        stance = T - self.swing_dur[i]
        if tau < stance:
            return p_land, False
        phi = (tau - stance) / self.swing_dur[i]
        p_next = base + self.nominal(t_land + T)
        pos = p_land + (p_next - p_land) * smooth(phi)
        pos[1] += self.p.step_height * 16 * phi**2 * (1 - phi) ** 2  # weiches Abheben/Aufsetzen
        return pos, 1e-6 < phi < 1 - 1e-6  # Fuß am Boden bei Abheben/Aufsetzen

    def state(self, t):
        feet, swing = zip(*(self.foot(i, t) for i in range(len(self.robot.legs))))
        return self.body(t), np.array(feet), np.array(swing)


def cross2(a, b):
    return a[0] * b[1] - a[1] * b[0]


def stability_margin(com_xz, feet, swing):
    """Abstand (mm) der Schwerpunktprojektion zum Rand des Stützpolygons.

    Negativ = Schwerpunkt außerhalb (kippt). Bei < 3 Stützbeinen: Abstand zur
    Verbindungslinie (statisch nicht stabil).
    """
    pts = feet[~swing][:, [0, 2]]
    if len(pts) < 3:
        if len(pts) == 2:
            a, b = pts
            ab = b - a
            return -abs(cross2(ab, com_xz - a)) / np.linalg.norm(ab)
        return -np.inf
    c = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(*(pts - c).T[::-1]))]
    m = np.inf
    for k in range(len(pts)):
        a, b = pts[k], pts[(k + 1) % len(pts)]
        ab = b - a
        m = min(m, cross2(ab, com_xz - a) / np.linalg.norm(ab))
    return m
