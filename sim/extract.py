"""STEP -> Simulationsmodell.

Liest das Fusion-STEP, teilt die Bauteile in starre Glieder auf
(Rumpf + pro Bein: knie, wade, fuss), vernetzt sie und leitet die
Gelenkachsen automatisch aus den Servo-Rotoren ab.

Ausgabe: sim/model/model.npz (Netze) und sim/model/model.json (Gelenke).
Benötigt cadquery-ocp; die Simulation selbst braucht es nicht.

    python -m sim.extract "Step/A_Quadbot v57.step"
"""
import json
import sys
from pathlib import Path

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GProp import GProp_GProps
from OCP.BRepGProp import BRepGProp
from OCP.OCP.collections import Sequence_TDF_Label
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.XCAFDoc import XCAFDoc_DocumentTool

OUT = Path(__file__).parent / "model"

COLORS = {
    "print": (214, 160, 40),   # Druckteile (ocker wie in Fusion)
    "servo": (45, 45, 50),
    "servo_label": (30, 60, 110),
    "coupling": (20, 20, 20),
    "pcb": (25, 90, 40),
    "connector": (150, 150, 160),
}


def read_leaves(step_path):
    doc = TDocStd_Document(TCollection_ExtendedString("doc"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    if reader.ReadFile(str(step_path)) != 1:
        sys.exit(f"Kann {step_path} nicht lesen")
    reader.Transfer(doc)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    def name(lab):
        a = TDataStd_Name()
        return a.Get().ToExtString() if lab.FindAttribute(TDataStd_Name.GetID_s(), a) else "?"

    leaves = []

    def walk(lab, loc, path):
        if st.IsAssembly_s(lab):
            comps = Sequence_TDF_Label()
            st.GetComponents_s(lab, comps)
            for i in range(1, comps.Length() + 1):
                c = comps.Value(i)
                ref = TDF_Label()
                st.GetReferredShape_s(c, ref)
                walk(ref, loc.Multiplied(st.GetLocation_s(c)), path + [name(c)])
        else:
            shape = st.GetShape_s(lab).Moved(loc)
            if not shape.IsNull():
                leaves.append(("/".join(path), shape))

    roots = Sequence_TDF_Label()
    st.GetFreeShapes(roots)
    for i in range(1, roots.Length() + 1):
        walk(roots.Value(i), TopLoc_Location(), [])
    return leaves


def tessellate(shape, deflection=0.25):
    BRepMesh_IncrementalMesh(shape, deflection, False, 0.4, True)
    verts, faces = [], []
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        face = TopoDS.Face(ex.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            trsf = loc.Transformation()
            off = sum(len(v) for v in verts)
            pts = np.array([tri.Node(i).Transformed(trsf).Coord() for i in range(1, tri.NbNodes() + 1)])
            tris = np.array([tri.Triangle(i).Get() for i in range(1, tri.NbTriangles() + 1)]) - 1
            if face.Orientation() == TopAbs_REVERSED:
                tris = tris[:, [0, 2, 1]]
            verts.append(pts)
            faces.append(tris + off)
        ex.Next()
    if not verts:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    return np.vstack(verts), np.vstack(faces)


def centroid(shape):
    p = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, p)
    c = p.CentreOfMass()
    return np.array([c.X(), c.Y(), c.Z()]), p.Mass()


def color_for(path):
    p = path.lower()
    if "kopplung" in p or "rotor" in p:
        return COLORS["coupling"]
    if "stator" in p:
        return COLORS["servo"]
    if "compound" in p and "bein_pcb" in p:
        return COLORS["pcb"]
    if "pinheader" in p or "ds1071" in p:
        return COLORS["connector"]
    return COLORS["print"]


def main(step_path):
    leaves = read_leaves(step_path)
    print(f"{len(leaves)} Bauteile gelesen")

    # Meshes + Schwerpunkte
    parts = []
    for path, shape in leaves:
        low = path.lower()
        if "screw" in low or path.split("/")[-1].startswith("M2"):
            continue  # Schrauben/Muttern weglassen
        v, f = tessellate(shape)
        if len(f) == 0:
            continue
        com, vol = centroid(shape)
        parts.append(dict(path=path, v=v, f=f, com=com, vol=vol, color=color_for(path)))

    legs = sorted({p["path"].split("/")[0] for p in parts if p["path"].startswith("Bein")})
    links = {"body": []}
    joints = {}

    def axis_from(servo_prefix, leg_parts):
        rotor = next(p for p in leg_parts if p["path"].startswith(servo_prefix) and p["path"].endswith(("rotor:1", "rotor(Spiegeln):1")))
        coup = next(p for p in leg_parts if p["path"].startswith(servo_prefix) and "MotorKopplung" in p["path"])
        a = coup["com"] - rotor["com"]
        a /= np.linalg.norm(a)
        # auf Hauptachse runden, wenn < 1° daneben
        k = np.argmax(np.abs(a))
        if abs(a[k]) > np.cos(np.radians(1)):
            a = np.sign(a[k]) * np.eye(3)[k]
        return rotor["com"], a

    def min_dist(a, b, n=4000):
        va = a["v"][:: max(1, len(a["v"]) // n)]
        vb = b["v"][:: max(1, len(b["v"]) // n)]
        return min(np.linalg.norm(vb - x, axis=1).min() for x in va)

    for p in parts:
        if not p["path"].startswith("Bein"):
            links["body"].append(p)

    for li, leg in enumerate(legs):
        lp = [p for p in parts if p["path"].startswith(leg + "/")]
        key = f"leg{li}"
        knie = [p for p in lp if "/Knie v" in p["path"]]
        wade = [p for p in lp if "/Wade v" in p["path"]]
        fuss = [p for p in lp if "/Fuss v" in p["path"]]
        knie1 = next(p for p in knie if "Knie1" in p["path"])
        fuss_body = fuss[0]

        # Hüftservo: Stator am Knie, Rotor/Kupplung am Rumpf
        hip_servo = next(p["path"] for p in knie if "stator" in p["path"]).split("/Tower Pro")[0]
        # Wade-Servos: der mit Kupplung näher am Knie1 ist das Kniegelenk
        wade_servos = sorted({p["path"].split("/Tower Pro")[0] for p in wade if "/servo" in p["path"]})
        def coupling(sp):
            return next(p for p in wade if p["path"].startswith(sp) and "MotorKopplung" in p["path"])
        d = {sp: (min_dist(coupling(sp), knie1), min_dist(coupling(sp), fuss_body)) for sp in wade_servos}
        knee_servo = min(wade_servos, key=lambda sp: d[sp][0] - d[sp][1])
        foot_servo = next(sp for sp in wade_servos if sp != knee_servo)

        def driven(p, sp):
            return p["path"].startswith(sp) and ("rotor" in p["path"] or "MotorKopplung" in p["path"])

        links[f"{key}_knie"] = [p for p in knie if not driven(p, hip_servo)] + [p for p in wade if driven(p, knee_servo)]
        links[f"{key}_wade"] = [p for p in wade if not driven(p, knee_servo) and not driven(p, foot_servo)]
        links[f"{key}_fuss"] = fuss + [p for p in wade if driven(p, foot_servo)]
        links["body"] += [p for p in knie if driven(p, hip_servo)]

        fv = np.vstack([p["v"] for p in fuss])
        ymin = fv[:, 1].min()
        tip = fv[fv[:, 1] < ymin + 0.5].mean(axis=0)

        jh, ah = axis_from(hip_servo, knie)
        jk, ak = axis_from(knee_servo, wade)
        jf, af = axis_from(foot_servo, wade)
        joints[key] = dict(
            name=leg,
            hip=dict(point=jh.tolist(), axis=ah.tolist(), servo=hip_servo),
            knee=dict(point=jk.tolist(), axis=ak.tolist(), servo=knee_servo),
            ankle=dict(point=jf.tolist(), axis=af.tolist(), servo=foot_servo),
            foot_tip=tip.tolist(),
        )
        print(f"{key} {leg}: Hüfte r={np.hypot(jh[0], jh[2]):.1f}  Knie r={np.hypot(jk[0], jk[2]):.1f} y={jk[1]:.1f}  "
              f"Fußgelenk r={np.hypot(jf[0], jf[2]):.1f} y={jf[1]:.1f}  Fußspitze r={np.hypot(tip[0], tip[2]):.1f} y={tip[1]:.1f}")

    OUT.mkdir(exist_ok=True)
    arrays, meta = {}, {"links": {}, "joints": joints, "up_axis": "y", "units": "mm"}
    for name, plist in links.items():
        vs, fs, cs, off = [], [], [], 0
        for p in plist:
            vs.append(p["v"]); fs.append(p["f"] + off); off += len(p["v"])
            cs.append(np.tile(p["color"], (len(p["f"]), 1)))
        arrays[f"{name}_v"] = np.vstack(vs).astype(np.float32)
        arrays[f"{name}_f"] = np.vstack(fs).astype(np.int32)
        arrays[f"{name}_c"] = np.vstack(cs).astype(np.uint8)
        meta["links"][name] = dict(parts=[p["path"] for p in plist],
                                   volume_cm3=round(sum(p["vol"] for p in plist) / 1000, 2))
    np.savez_compressed(OUT / "model.npz", **arrays)
    (OUT / "model.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"gespeichert: {OUT}/model.npz, model.json ({sum(len(a) for k, a in arrays.items() if k.endswith('_f'))} Dreiecke)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent.parent / "Step" / "A_Quadbot v57.step")
