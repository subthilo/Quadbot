"""Echtzeit-Ganggenerator: reagiert laufend auf Lenkbefehle.

Anders als sim.gait wird hier nichts vorab berechnet. Pro Zeitschritt:
  1. Befehl (vor/seitwärts/drehen) sanft auf das Ziel nachführen
  2. Rumpf-Sollbahn integrieren
  3. Taktgeber weiterschalten; Beine heben ab, wenn ihr Zeitfenster kommt
  4. Schwingende Füße fliegen zu einem Landepunkt, der laufend aus dem
     aktuellen Befehl vorausberechnet wird -> Richtungswechsel ohne Sprünge
  5. Schwerpunktausgleich (Kriechgang) als glatte Funktion der Gangphase

Rumpf-Koordinaten: "vorn" liegt zwischen zwei Beinen (X-Stellung).
"""
from dataclasses import dataclass, field

import numpy as np

from .kinematics import body_transform, rot_about

UP = np.array([0.0, 1.0, 0.0])


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def yaw_rot(angle):
    return rot_about(np.zeros(3), UP, angle)[:3, :3]


def approach(x, target, max_step):
    d = np.clip(target - x, -max_step, max_step)
    return x + d


@dataclass
class Settings:
    gait: str = "creep"
    # Gangarten: creep (Kriechgang Lateralfolge), creep_diag (Diagonalfolge),
    # crawl_stop (unterbrochener Kriechgang), wave (Wellengang), trot (Trab)
    period: dict = field(default_factory=lambda: {
        "creep": 2.4, "creep_diag": 2.4, "crawl_stop": 3.0, "wave": 1.4, "trot": 0.8})
    duty: float = 0.65          # Wellengang: Anteil Bodenkontakt je Fuß (0.75 = wie Diagonalfolge ... 0.5 = Trab)
    four_feet_stop: float = 0.5 # unterbrochener Kriechgang: Anteil je Takt, in dem der Rumpf fährt
    height: float = 15.0        # gewünschte Rumpfhöhe über CAD-Höhe, mm
    height_rate: float = 40.0   # mm/s, so schnell hebt/senkt sich der Rumpf im Stand
    height_rate_walk: dict = field(default_factory=lambda: {"creep": 5.0, "trot": 20.0})
                                # mm/s beim Laufen (Füße müssen die Spurweite mitziehen)
    # mechanisch machbare Bereiche (aus der Simulation ermittelt, Fußhub 25 mm)
    stand_range: tuple = (-20.0, 55.0)
    walk_range: dict = field(default_factory=lambda: {"creep": (-20.0, 50.0), "trot": (-20.0, 55.0)})
    # Spurweite (Füße nach außen +, innen -) abhängig von der Rumpfhöhe: (Höhen, Versatz) in mm.
    # Tief = breit (Beine nicht zu stark eingeknickt), hoch = schmal (nicht überstreckt).
    width_table: dict = field(default_factory=lambda: {
        "creep": ((-20, -10, 0, 5, 10, 15, 20, 30, 40, 50), (30, 20, 10, 0, -10, -20, -25, -30, -35, -35)),
        "trot": ((-20, 50, 55), (40, -30, -30)),
    })
    # Spreizung: Versatz (mm) auf die automatische Spurweite, per Taste einstellbar
    spread: float = 0.0
    spread_rate: float = 20.0   # mm/s beim Verstellen
    # mechanisch machbares Band der Spurweite je Höhe: (Höhen, min, max) in mm,
    # aus der Simulation ermittelt (alle Füße erreichbar, Servos < 85°, mit Drehen/Seitwärts)
    width_band: dict = field(default_factory=lambda: {
        "creep": ((-20, -10, -5, 0, 5, 10, 15, 20, 30, 40, 50),
                  (30, 20, 10, 10, 0, -10, -20, -30, -40, -40, -40),
                  (30, 30, 30, 20, 10, 0, -10, -10, -20, -30, -20)),
        "trot": ((-20, -15, 0, 10, 15, 20, 25, 30, 35, 45, 50, 55),
                 (30, 20, 10, 10, 0, -10, -10, -20, -40, -40, -40, -40),
                 (50, 50, 40, 30, 30, 30, 20, 20, 10, 0, -10, -30)),
    })
    pitch_deg: float = 0.0      # gewünschte Neigung: + = Hinterteil hoch, - = Hinterteil runter
    pitch_rate: float = 15.0    # °/s
    pitch_range: tuple = (-30.0, 30.0)
    roll_deg: float = 0.0       # gewünschtes Kippen: + = rechts runter, - = links runter
    tilt_sum_max: dict = field(default_factory=lambda: {"creep": 16.0, "trot": 18.0})
                                # |Neigen| + |Kippen| höchstens (diagonal kippt Richtung eines Beins)
    stand_band_margin: float = 20.0  # im Stand darf die Spurweite so viel (mm) weiter raus/rein
    # größte machbare Schrittlänge je Höhe (Höhen, mm) – aus der Simulation (Servos < 85°)
    stride_max_table: dict = field(default_factory=lambda: {
        "creep": ((-20, -10, 0, 10, 45, 50), (18, 20, 25, 35, 35, 30)),
        "trot": ((-20, 0, 45, 55), (55, 80, 80, 45)),
    })
    # max. Schwerpunktausgleich (Kriechgang) abhängig von der Höhe
    sway_table: tuple = ((-20, 0, 5, 10, 40, 45, 50), (20, 20, 30, 40, 40, 30, 20))
    step_height: float = 25.0   # Fußhub, mm
    sway: float = 40.0          # Schwerpunktausgleich Kriechgang, mm (Obergrenze, s. sway_table)
    four_feet: float = 0.3      # Anteil je Takt mit allen Füßen am Boden (Kriechgang)
    stride: dict = field(default_factory=lambda: {
        "creep": 35.0, "creep_diag": 35.0, "crawl_stop": 35.0, "wave": 40.0, "trot": 45.0})
                                # gewünschte Schrittlänge = Fußweg relativ zum Rumpf pro Stützphase, mm
    # Ruhe im Stand: Füße bleiben stehen, solange es mechanisch passt
    stand_tol: dict = field(default_factory=lambda: {"creep": 6.0, "trot": 12.0})
                                # Fuß darf im Stand so weit (mm) neben der Grundstellung stehen
    restep_width: dict = field(default_factory=lambda: {"creep": 12.0, "trot": 20.0})
                                # erst ab dieser Spurweiten-Abweichung (mm) wird nachgesetzt
    reposition_height: float = 12.0  # Fußhub beim Nachsetzen im Stand, mm
    accel: float = 120.0        # mm/s² Befehlsrampe
    turn_accel_deg: float = 60.0


class LegState:
    def __init__(self, pos):
        self.pos = pos.copy()          # Fußpunkt Welt
        self.swinging = False
        self.prog = 0.0
        self.dur = 0.0
        self.lift = pos.copy()
        self.last_cycle = -1
        self.ph0 = self.ph1 = 0.0          # Schwung von/bis (Gangphase, absolut)


class Controller:
    def __init__(self, robot, settings=None):
        self.robot = robot
        self.s = settings or Settings()
        self.ground = robot.ground_y
        self.neutral0 = robot.neutral_feet().copy()
        self.neutral0[:, 1] = self.ground
        self.r_off = 0.0                                # Spurweite: Füße weiter außen (+) / innen (-)
        self.dirs = np.array([l.direction for l in robot.legs])
        f = self.dirs[0] + self.dirs[2] if abs(self.dirs[0] @ self.dirs[2]) < 0.5 else self.dirs[0] + self.dirs[1]
        self.fwd = f / np.linalg.norm(f)               # zwischen zwei Beinen
        self.left = np.cross(UP, self.fwd)
        # Längsabstand der Kniegelenke zur Rumpfmitte (+ = vorn), für die Neigung
        self.knee_fwd = np.array([l.points["knee"] @ self.fwd for l in robot.legs])
        self.knee_left = np.array([l.points["knee"] @ self.left for l in robot.legs])

        self.pos = np.zeros(3)                          # Sollbahn (ohne Ausgleich)
        self.yaw = 0.0
        self.cmd = np.zeros(3)                          # vor mm/s, links mm/s, drehen rad/s
        self.phase = 0.0                                # Gangzyklen (fortlaufend)
        self.amp = 0.0                                  # 0 = steht, 1 = läuft
        self.legs = [LegState(self.neutral0[i]) for i in range(len(robot.legs))]
        self.pending_gait = None
        self._build_schedule(self.s.gait)
        self.sway_now = np.zeros(3)
        self.h = self.s.height          # tatsächliche Rumpfhöhe
        self.restepping = False         # Füße werden im Stand nachgesetzt
        self.post_switch = False        # nach Gangwechsel: erst Füße auf neue Spur, dann losfahren
        self.standing = True
        self.pitch = 0.0                # tatsächliche Neigung, rad
        self.pitch_target = 0.0
        self.roll = 0.0                 # tatsächliches Kippen, rad
        self.roll_target = 0.0
        self._spread_seen = self._spread_done = self.s.spread
        self._spread_t = 0.0
        self._adapt_to_height()
        for l, n in zip(self.legs, self.neutral):
            l.pos = n.copy()

    def stride_eff(self):
        """Schrittlänge: Wunschwert, begrenzt auf das bei dieser Höhe Machbare."""
        return min(self.s.stride[self.gait], self.stride_max())

    def tilt_dh(self, pitch=None, roll=None):
        """Höhenänderung an jedem Knie durch Neigen (pitch) und Kippen (roll)."""
        p = getattr(self, "pitch", 0.0) if pitch is None else pitch
        r = getattr(self, "roll", 0.0) if roll is None else roll
        return -self.knee_fwd * np.sin(p) + self.knee_left * np.sin(r)

    def leg_heights(self, h=None, pitch=None, roll=None):
        """Effektive Rumpfhöhe an jedem Bein (bei Neigen/Kippen unterschiedlich)."""
        h = self.h if h is None else h
        return h + self.tilt_dh(pitch, roll)

    def stride_max(self):
        tab = self.s.stride_max_table[self.fam]
        return float(min(np.interp(hl, *tab) for hl in self.leg_heights()))

    def tilt_room(self, h=None):
        """Wie viel (mm) ein Knie durch Neigen/Kippen höher oder tiefer darf."""
        h = self.h if h is None else h
        lo, hi = self.s.walk_range[self.fam]
        lo -= 15.0                          # nach unten ist mehr Luft (breitere Spur)
        hi -= 8.0                           # oben werden die Servowinkel knapp
        return max(min(hi - h, h - lo), 0.0)

    def pitch_limit(self, h=None):
        """Größte Neigung (Grad) allein, bei der kein Bein den Laufbereich verlässt."""
        reach = np.abs(self.knee_fwd).max()
        return float(np.degrees(np.arcsin(np.clip(self.tilt_room(h) / reach, 0, 1))))

    def roll_limit(self, h=None):
        reach = np.abs(self.knee_left).max()
        return float(np.degrees(np.arcsin(np.clip(self.tilt_room(h) / reach, 0, 1))))

    def tilt_targets(self):
        """Gewünschte Neigung/Kippen (Grad), gemeinsam so begrenzt, dass jedes Bein machbar bleibt."""
        p = np.clip(self.s.pitch_deg, *self.s.pitch_range)
        r = np.clip(self.s.roll_deg, *self.s.pitch_range)
        dh = np.abs(self.tilt_dh(np.radians(p), np.radians(r))).max()
        room = self.tilt_room()
        if dh > room and dh > 1e-6:
            k = room / dh                    # beide Winkel gleichmäßig zurücknehmen
            p = np.degrees(np.arcsin(k * np.sin(np.radians(p))))
            r = np.degrees(np.arcsin(k * np.sin(np.radians(r))))
        tot, cap = abs(p) + abs(r), self.s.tilt_sum_max[self.fam]
        if tot > cap:
            p, r = p * cap / tot, r * cap / tot
        return float(p), float(r)

    def width_band(self, h, gait=None, standing=None):
        """Machbares Band der Spurweite; im Stand etwas weiter als beim Laufen."""
        hs, lo, hi = self.s.width_band[gait or self.fam]
        m = self.s.stand_band_margin if (self.standing if standing is None else standing) else 0.0
        return float(np.interp(h, hs, lo)) - m, float(np.interp(h, hs, hi)) + m

    def width_for(self, h, gait=None, standing=None):
        """Spurweite = automatisch (nach Höhe) + Spreizung, begrenzt auf das machbare Band."""
        hs, offs = self.s.width_table[gait or self.fam]
        lo, hi = self.width_band(h, gait, standing)
        return float(np.clip(np.interp(h, hs, offs) + self.s.spread, lo, hi))

    def _adapt_to_height(self, lead_mm=0.0, width=True):
        # Füße landen dort, wo die Spurweite in Kürze sein muss (vorausschauend)
        if width:
            h_lead = approach(self.h, getattr(self, "h_target", self.h), lead_mm)
            self.r_off = self.width_for(h_lead)
        hs, sw = self.s.sway_table
        self.sway_eff = min(self.s.sway, min(float(np.interp(hl, hs, sw)) for hl in self.leg_heights()))

    @property
    def neutral(self):
        """Grundstellung der Füße (Rumpf-KS), mit aktueller Spurweite.

        Bei geneigtem Rumpf steht jedes Bein effektiv höher oder tiefer; seine Spurweite
        wird so angepasst, als hätte der Rumpf an diesem Bein diese Höhe.
        """
        offs = np.full(len(self.dirs), self.r_off)
        dh = self.tilt_dh()
        if np.abs(dh).max() > 0.05:
            base = self.width_for(self.h)
            offs += np.array([self.width_for(self.h + d) - base for d in dh])
        return self.neutral0 + offs[:, None] * self.dirs

    # ---------- Gangschema ----------
    def _build_schedule(self, gait):
        n = len(self.dirs)
        fwd, side = self.dirs @ self.fwd, self.dirs @ self.left
        pick = lambda fs, ss: int(np.argmax(fs * fwd + ss * side))
        HL, VL, HR, VR = pick(-1, 1), pick(1, 1), pick(-1, -1), pick(1, -1)
        self.win = np.zeros((n, 2))  # (Start, Dauer) als Anteil des Zyklus
        self.sway_mode, self.sway_scale, self.move_only_four = None, 1.0, False

        if gait in ("creep", "creep_diag", "crawl_stop"):
            order = [HL, VR, HR, VL] if gait == "creep_diag" else [HL, VL, HR, VR]
            ff = self.s.four_feet_stop if gait == "crawl_stop" else self.s.four_feet
            slot = 1.0 / n
            for k, i in enumerate(order):
                self.win[i] = (k * slot + ff * slot, (1 - ff) * slot)
            self.order, self.slot, self.ff = order, slot, ff
            self.sway_targets = np.array([-self.dirs[i] for i in order])  # weg vom schwingenden Bein
            if gait == "crawl_stop":
                # Rumpf (samt Ausgleich) bewegt sich nur, wenn alle vier Füße stehen
                self.sway_mode, self.move_only_four = "step", True
            else:
                # glatte Pendelkurve durch die Ausweichpunkte, Maximum in Schwungmitte
                self.sway_mode = "smooth"
                self.sway_t0 = ff * slot + (1 - ff) * slot / 2
                k = np.arange(n)
                self.sway_c = [(self.sway_targets * np.exp(-2j * np.pi * m * k / n)[:, None]).mean(axis=0)
                               for m in range(n // 2 + 1)]
        elif gait == "wave":
            # Wellengang: Phasen so, dass 75 % Bodenkontakt = Diagonalfolge, 50 % = Trab
            b = float(np.clip(self.s.duty, 0.5, 0.75))
            phase = {HL: 0.0, VR: (b - 0.5) % 1.0, HR: 0.5, VL: b % 1.0}
            for i in range(n):
                self.win[i] = (phase[i], 1.0 - b)
            self.sway_mode = "bump"
            self.sway_centers = np.array([(phase[i] + (1 - b) / 2) % 1.0 for i in range(n)])
            self.sway_targets = -self.dirs.copy()
            # je näher am Trab, desto weniger Ausgleich (dort trägt die Dynamik)
            self.sway_scale = 0.75 * float(np.clip((b - 0.5) / 0.25, 0, 1))
        else:  # Trab: diagonale Paare
            for i in range(n):
                self.win[i] = (0.0 if abs(self.dirs[i] @ self.dirs[0]) > 0.5 else 0.5, 0.5)
        self.gait = gait

    @property
    def fam(self):
        """Gangfamilie für die Machbarkeitstabellen: 'creep' (ein Bein in der Luft) oder 'trot'."""
        if self.gait in ("trot", "wave"):   # Wellengang: zeitweise 2 Beine in der Luft -> Trab-Spur
            return "trot"
        return "creep"

    def set_duty(self, duty):
        """Wellengang: Bodenkontakt-Anteil ändern (wird beim nächsten ruhigen Moment übernommen)."""
        self.s.duty = float(np.clip(duty, 0.5, 0.75))
        if self.gait == "wave":
            self.pending_gait = "wave"

    def _vscale(self, ph):
        """Rumpf-Tempo-Faktor über die Gangphase (Mittel = 1). Nur beim unterbrochenen Kriechgang ≠ 1."""
        if not self.move_only_four:
            return 1.0
        frac = (ph % self.slot) / self.slot
        if frac >= self.ff:
            return 0.0
        return 2.0 / self.ff * np.sin(np.pi * frac / self.ff) ** 2

    def _body_progress(self, t_ahead):
        """Wie viele 'Normalsekunden' der Rumpf in den nächsten t_ahead Sekunden fährt."""
        if not self.move_only_four or t_ahead <= 0:
            return t_ahead
        xs = self.phase + np.linspace(0, t_ahead / self.period, 17)
        return float(np.trapezoid([self._vscale(x) for x in xs], dx=t_ahead / 16))

    def set_gait(self, gait):
        if gait != self.gait:
            self.pending_gait = gait

    FLUID = {frozenset(("wave",))}   # nur der Bodenkontakt-Regler im Wellengang geht im Laufen

    def _needs_halt(self):
        """Gangwechsel, die nicht im Laufen gehen (andere Spur/Rumpfbewegung): kurz anhalten."""
        return self.pending_gait is not None and \
            frozenset((self.gait, self.pending_gait)) not in self.FLUID

    @property
    def period(self):
        # im Stand nachsetzen: gemächlicher Takt, damit die Servos nicht unnötig hetzen
        return self.s.period[self.gait] * getattr(self, "_slow", 1.0)

    def stance_time(self):
        """Wie lange (s Rumpfbewegung) ein Fuß während seiner Stützphase relativ zum Rumpf wandert."""
        if self.move_only_four:
            return self.period              # in seinem eigenen Schwung steht der Rumpf still
        return (1 - self.win[:, 1].max()) * self.period

    def limits(self):
        """(max. Geschwindigkeit mm/s, max. Drehrate rad/s) jeweils allein gefahren."""
        ts = self.stance_time()
        stride = self.stride_eff()
        r = np.linalg.norm(self.neutral[:, [0, 2]], axis=1).max()
        return stride / ts, stride / r / ts

    def _foot_travel(self, cmd):
        """Größter Fußweg (mm) relativ zum Rumpf während einer Stützphase."""
        ts = self.stance_time()
        v = cmd[0] * self.fwd + cmd[1] * self.left
        n = self.neutral.copy()
        n[:, 1] = 0
        moved = (yaw_rot(cmd[2] * ts) @ n.T).T + v * ts
        return np.linalg.norm(moved - n, axis=1).max()

    def _sway(self):
        if self.sway_mode is None:
            return np.zeros(3)
        n = len(self.dirs)
        if self.sway_mode == "smooth":
            w = 2 * np.pi * (self.phase - self.sway_t0)
            out = self.sway_c[0].real.copy()
            for m in range(1, n // 2 + 1):
                term = self.sway_c[m] * np.exp(1j * m * w)
                out += term.real if 2 * m == n else 2 * term.real
        elif self.sway_mode == "step":
            # in der 4-Fuß-Phase hinüberschieben, während des Schwungs halten
            x = self.phase % 1.0
            k = int(x / self.slot)
            frac = (x - k * self.slot) / self.slot
            prev, cur = self.sway_targets[(k - 1) % n], self.sway_targets[k % n]
            out = prev + (cur - prev) * smoothstep(frac / self.ff)
        else:  # "bump": je Bein eine glatte Ausweichbewegung um seine Schwungmitte
            x = (self.phase - self.sway_centers + 0.5) % 1.0 - 0.5
            w = ((1 + np.cos(2 * np.pi * x)) / 2) ** 2
            out = (w[:, None] * self.sway_targets).sum(axis=0)
        return out * self.sway_eff * self.sway_scale

    # ---------- ein Zeitschritt ----------
    def step(self, dt, command):
        """command: (vor, links, drehen) jeweils -1..1."""
        vmax, wmax = self.limits()
        target = np.array([command[0] * vmax, command[1] * vmax, command[2] * wmax])
        # kombinierte Befehle (z. B. vor + drehen) so skalieren, dass kein Fuß zu weit muss
        travel = self._foot_travel(target)
        if travel > self.stride_eff():
            target *= self.stride_eff() / travel
        # Gangwechsel, der Anhalten braucht: erst abbremsen, dann wechseln, dann weiter
        halting = self._needs_halt()
        if halting or self.post_switch:
            target[:] = 0.0
        # laufen oder stehen?
        moving = np.abs(target).max() > 1e-6 or np.abs(self.cmd).max() > 1e-3
        self.standing = not moving
        self._slow = 1.0 if (moving and not halting) else 1.6
        walking = np.abs(self.cmd).max() > 1e-3
        swinging = any(l.swinging for l in self.legs)

        # Rumpfhöhe: im Stand frei, beim Laufen in den Laufbereich der Gangart
        self.s.height = float(np.clip(self.s.height, *self.s.stand_range))
        self.h_target = self.s.height
        if moving:
            self.h_target = float(np.clip(self.h_target, *self.s.walk_range[self.fam]))

        # Spreizung geändert und Taste losgelassen? Im Stand einmal exakt nachsetzen
        if self.s.spread != self._spread_seen:
            self._spread_seen, self._spread_t = self.s.spread, 0.0
        else:
            self._spread_t += dt
        if not moving and not self.restepping and self._spread_t > 0.3 \
                and self._spread_seen != self._spread_done:
            self._spread_done = self._spread_seen
            if abs(self.width_for(self.h_target) - self.r_off) > 3.0 \
                    and abs(self.h - self.h_target) < 2.0:
                self.r_off = self.width_for(self.h)
                self.restepping = True

        # Spurweite: beim Laufen folgt sie der Höhe laufend; im Stand bleibt sie,
        # bis die Abweichung zu groß wird – dann einmal sauber nachsetzen
        if not moving and not self.restepping \
                and abs(self.width_for(self.h) - self.r_off) > self.s.restep_width[self.fam]:
            # in Etappen: neue Spurweite höchstens restep_width vor der aktuellen Höhe
            w_now = self.width_for(self.h)
            lead = self.s.restep_width[self.fam]
            ahead = np.clip(self.width_for(self.h_target) - w_now, -lead, lead)
            self.r_off = w_now + ahead
        if moving:   # Spurweite der (ggf. neuen) Gangart gilt sofort – vor der Prüfung "Füße in Position?"
            self._adapt_to_height(lead_mm=0.0, width=True)
        offs = np.array([np.linalg.norm(l.pos - self._home(i, 0.0)) for i, l in enumerate(self.legs)])
        off = offs.max()
        if moving:
            self.restepping = False
        elif off > self.s.stand_tol[self.fam]:
            self.restepping = True
        elif self.restepping and off < 3.0 and not swinging:
            self.restepping = False
        want = moving or self.restepping

        if walking:
            rate = self.s.height_rate_walk[self.fam]
            settled = True
        elif moving:  # Anlaufen: erst Füße in Position, dann langsam weiter
            settled = off < 1.25 * self.s.stand_tol[self.fam]
            rate = self.s.height_rate_walk[self.fam] if settled else 0.0
        else:
            rate = 0.0 if self.restepping else self.s.height_rate   # beim Nachsetzen kurz warten
            settled = not self.restepping and off < 1.25 * self.s.stand_tol[self.fam]  # Füße in Position
        self.h = approach(self.h, self.h_target, rate * dt)
        self._adapt_to_height(lead_mm=rate * self.period * 0.5, width=moving)
        height_ok = settled   # Höhe darf sich beim Laufen weiter anpassen
        self.amp = approach(self.amp, 1.0 if want else 0.0, dt / 0.6)

        # Fahrbefehl erst umsetzen, wenn Höhe passt und der Gang eingeschwungen ist
        # (nur beim Anfahren; wer schon läuft, läuft weiter, während sich die Höhe ändert)
        if not walking and not (height_ok and self.amp > 0.95):
            target[:] = 0.0
        self.cmd[:2] = approach(self.cmd[:2], target[:2], self.s.accel * dt)
        self.cmd[2] = approach(self.cmd[2], target[2], np.radians(self.s.turn_accel_deg) * dt)

        # Sollbahn
        v_body = self.cmd[0] * self.fwd + self.cmd[1] * self.left
        vs = self._vscale(self.phase) if self.amp > 0.95 else (0.0 if self.move_only_four else 1.0)
        self.pos += yaw_rot(self.yaw) @ v_body * dt * vs
        self.yaw += self.cmd[2] * dt * vs

        # Gangwechsel, sobald kein Bein in der Luft ist
        ready_to_switch = not halting or (not walking and not self.restepping
                                          and off < 1.25 * self.s.stand_tol[self.fam])
        if self.pending_gait and not swinging and ready_to_switch:
            self._sway_from = self.sway_now.copy()     # Welt-KS, wird gleich überblendet
            self._sway_blend = 0.0
            self._build_schedule(self.pending_gait)
            self.pending_gait = None
            self.phase = np.floor(self.phase) + 1.0  # neuer Zyklus beginnt
            self._prev_phase = self.phase            # Sprung nicht als "Fenster überschritten" werten
            if halting:
                # im Stand auf die Spurweite der neuen Gangart umsetzen, danach weiter
                self.r_off = self.width_for(self.h)
                self.restepping = self.post_switch = True
        if self.post_switch and not self.restepping and not swinging:
            self.post_switch = False

        if self.amp > 0 or swinging:
            self.phase += dt / self.period
        prev_phase = getattr(self, "_prev_phase", self.phase)
        self._prev_phase = self.phase
        cyc = int(np.floor(self.phase))
        ph = self.phase - cyc

        for i, leg in enumerate(self.legs):
            start, dur = self.win[i]
            if not leg.swinging:
                # nur am Anfang des eigenen Zeitfensters abheben (sonst ruckartig verkürzter
                # Schwung ohne passenden Schwerpunktausgleich) – lieber einen Takt warten
                # (auch wenn der Fensterstart zwischen zwei Rechenschritten lag)
                crossed = prev_phase < cyc + start <= self.phase
                in_win = crossed or start <= ph < start + 0.15 * dur
                needed = moving or offs[i] > 3.0     # im Stand nur Füße versetzen, die daneben stehen
                if in_win and leg.last_cycle != cyc and want and needed and self.amp > 0.95:
                    leg.swinging = True
                    leg.prog = 0.0
                    # Schwung in Gangphase festlegen: endet immer am Fensterende, auch wenn
                    # sich der Takt zwischendurch ändert (sonst überlappen Schwünge)
                    leg.ph0 = self.phase
                    leg.ph1 = self.phase + max(start + dur - ph, 0.5 * dur)
                    leg.dur = (leg.ph1 - leg.ph0) * self.period
                    leg.lift = leg.pos.copy()
                    leg.last_cycle = cyc
            if leg.swinging:
                leg.prog = float(np.clip((self.phase - leg.ph0) / (leg.ph1 - leg.ph0), 0.0, 1.0))
                t_rem = (leg.ph1 - self.phase) * self.period
                goal = self._home(i, t_rem)
                s = smoothstep(leg.prog)
                leg.pos = leg.lift + (goal - leg.lift) * s
                lift_h = self.s.step_height if moving else min(self.s.step_height, self.s.reposition_height)
                leg.pos[1] = self.ground + lift_h * 16 * leg.prog**2 * (1 - leg.prog) ** 2
                if leg.prog >= 1.0:
                    leg.swinging = False
                    leg.pos[1] = self.ground

        self.sway_now = yaw_rot(self.yaw) @ self._sway() * self.amp
        if getattr(self, "_sway_blend", 1.0) < 1.0:      # nach Gangwechsel weich überblenden
            self._sway_blend = min(self._sway_blend + dt / 0.6, 1.0)
            a = smoothstep(self._sway_blend)
            self.sway_now = self._sway_from * (1 - a) + self.sway_now * a
        body_pos = self.pos + self.sway_now + UP * self.h
        # Neigung um die Querachse: positiv = Hinterteil hoch / Nase runter
        self.pitch_target, self.roll_target = self.tilt_targets()
        # im Stand: während die Füße nachgesetzt werden, Neigen/Kippen kurz anhalten
        p_rate = np.radians(0.0 if (self.restepping and not moving) else self.s.pitch_rate) * dt
        self.pitch = approach(self.pitch, np.radians(self.pitch_target), p_rate)
        self.roll = approach(self.roll, np.radians(self.roll_target), p_rate)
        body_T = body_transform(body_pos, yaw=self.yaw) @ rot_about(np.zeros(3), self.left, self.pitch) \
            @ rot_about(np.zeros(3), self.fwd, self.roll)
        feet = np.array([l.pos for l in self.legs])
        swing = np.array([l.swinging and 0.02 < l.prog < 0.98 for l in self.legs])
        return body_T, feet, swing

    def _home(self, i, t_ahead):
        """Landepunkt für Bein i, wenn es in t_ahead Sekunden aufsetzt."""
        ts = self.stance_time()
        v_body = self.cmd[0] * self.fwd + self.cmd[1] * self.left
        t_body = self._body_progress(t_ahead)   # unterbrochener Kriechgang: Rumpf fährt nur zeitweise
        yaw_td = self.yaw + self.cmd[2] * t_body
        pos_td = self.pos + yaw_rot(self.yaw) @ v_body * t_body
        foot_b = yaw_rot(self.cmd[2] * ts / 2) @ self.neutral[i] + v_body * ts / 2
        p = pos_td + yaw_rot(yaw_td) @ foot_b
        p[1] = self.ground
        return p
