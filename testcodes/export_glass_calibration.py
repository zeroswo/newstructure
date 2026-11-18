"""Export the joint refraction calibration (.mat) into the app's OpenCV XML.

Sources (all in dataset/标定结果/联合标定结果.mat :: modelJT)
------------------------------------------------------------
intr     (8, 12)  rows = fx, fy, cx, cy, k1, k2, p1, p2
                  cols 0..5 = A-L, A-R, B-L, B-R, C-L, C-R
                  cols 6..11 repeat 0..5 (intrinsics shared by the air and
                  glass observations of the same physical camera)
E        (6, 4, 4) rows 0..2 = stations A, B, C seen without glass
                  rows 3..5 = stations A, B, C seen through the glass
                  Rotation in [0:3, 0:3]; translation in row 3 (row-vector
                  convention: X1 = X2 * R + t).
normals  (6, 3)   rows 3..5 = plate axis of stations A, B, C in the left
                  camera frame, pointing towards the object.
n, d              refractive index and plate thickness (same unit as T).

Conventions
-----------
Verified against newstructure/pictset/blade/cal.xml, which was produced from
stereoParams.mat by this project's earlier tooling:

    R_xml = R_matlab^T
    T_xml = TranslationOfCamera2  ==  -R_xml * t_E

so the same two rules are applied here.  Cross-check: for station A the value
derived from E matches A/calibrate/stereoParams.mat to floating-point noise.

Usage
-----
    python export_glass_calibration.py [--joint PATH] [--dataset DIR]
                                       [--reference-depth MM] [--dry-run]
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

try:
    import h5py
except ImportError:  # pragma: no cover - the exporter only needs h5py
    h5py = None

STATIONS = ("A", "B", "C")
# Column pairs in modelJT/intr for each station: (left camera, right camera).
CAMERA_COLUMNS = {"A": (0, 1), "B": (2, 3), "C": (4, 5)}
# Row of modelJT/E and modelJT/normals holding the through-glass view.
GLASS_ROW = {station: 3 + index for index, station in enumerate(STATIONS)}
# Fisher 1-sigma of the plate axis, from 联合_玻璃法向.csv.
NORMAL_SIGMA_DEG = {"A": 0.584585267845565, "B": 1.33008963203176, "C": 0.260439690289716}


def load_joint_model(path):
    if h5py is None:
        raise RuntimeError("h5py is required to read a MATLAB 7.3 result file")
    with h5py.File(path, "r") as handle:
        model = handle["modelJT"]
        return {
            "intr": np.asarray(model["intr"][()], dtype=float),
            "E": np.asarray(model["E"][()], dtype=float),
            "normals": np.asarray(model["normals"][()], dtype=float),
            "n": float(np.asarray(model["n"][()]).ravel()[0]),
            "d": float(np.asarray(model["d"][()]).ravel()[0]),
        }


def station_parameters(model, station):
    left_column, right_column = CAMERA_COLUMNS[station]
    intr = model["intr"]
    extrinsics = model["E"][GLASS_ROW[station]]
    rotation = extrinsics[0:3, 0:3]
    axis_left = model["normals"][GLASS_ROW[station]]
    axis_left = axis_left / np.linalg.norm(axis_left)
    intrinsics = {}
    for side, column in (("1", left_column), ("2", right_column)):
        fx, fy, cx, cy, k1, k2, p1, p2 = intr[:, column]
        intrinsics[side] = {
            "K": np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]),
            "D": np.array([k1, k2, p1, p2, 0.0]),
        }
    return {
        "station": station,
        "K1": intrinsics["1"]["K"],
        "D1": intrinsics["1"]["D"],
        "K2": intrinsics["2"]["K"],
        "D2": intrinsics["2"]["D"],
        "R": rotation,
        "T": -rotation @ extrinsics[3, 0:3],
        "normal1": axis_left,
        "normal2": rotation @ axis_left,
        "n": model["n"],
        "d": model["d"],
    }


def matrix_xml(tag, rows, cols, data):
    indent = "   "
    body = "\n".join(
        indent + "   " + " ".join(f"{value:.15e}" for value in row) + " "
        for row in data
    )
    return (
        f"{indent}<{tag} type_id=\"opencv-matrix\">\n"
        f"{indent}   <rows>{rows}</rows>\n"
        f"{indent}   <cols>{cols}</cols>\n"
        f"{indent}   <dt>d</dt>\n"
        f"{indent}   <data>\n{body}\n{indent}   </data>\n"
        f"{indent}</{tag}>\n"
    )


def vector_rows(vector):
    return np.asarray(vector, dtype=float).reshape(-1, 1)


def build_xml(parameters, reference_depth):
    lines = ['<?xml version="1.0"?>', "<opencv_storage>"]
    lines.append(matrix_xml("K1", 3, 3, parameters["K1"]))
    lines.append(matrix_xml("D1", 1, 5, parameters["D1"].reshape(1, 5)))
    lines.append(matrix_xml("K2", 3, 3, parameters["K2"]))
    lines.append(matrix_xml("D2", 1, 5, parameters["D2"].reshape(1, 5)))
    lines.append(matrix_xml("R", 3, 3, parameters["R"]))
    lines.append(matrix_xml("T", 3, 1, vector_rows(parameters["T"])))
    lines.append("   <Glass>")
    lines.append("      <model>refraction</model>")
    lines.append(f"      <refractiveIndex>{parameters['n']:.15g}</refractiveIndex>")
    lines.append(f"      <thickness>{parameters['d']:.15g}</thickness>")
    lines.append(matrix_xml("normal1", 3, 1, vector_rows(parameters["normal1"])))
    lines.append(matrix_xml("normal2", 3, 1, vector_rows(parameters["normal2"])))
    lines.append(f"      <referenceDepth>{reference_depth:.15g}</referenceDepth>")
    lines.append("      <source>JT</source>")
    lines.append(
        f"      <normalUncertaintyDeg>{NORMAL_SIGMA_DEG[parameters['station']]:.15g}"
        "</normalUncertaintyDeg>"
    )
    lines.append(
        f"      <note>station {parameters['station']}, joint refraction calibration "
        "(modelJT); K/D shared JT intrinsics, R/T from modelJT/E, "
        "R = R_matlab^T and T = -R*t</note>"
    )
    lines.append("   </Glass>")
    lines.append("</opencv_storage>")
    return "\n".join(lines) + "\n"


def probe_with_opencv(path, station):
    import cv2

    storage = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    if not storage.isOpened():
        return f"FAIL open {path}"
    try:
        found = {key: storage.getNode(key).mat() for key in ("K1", "D1", "K2", "D2", "R", "T")}
        missing = [key for key, value in found.items() if value is None]
        glass = storage.getNode("Glass")
        index = glass.getNode("refractiveIndex").real() if not glass.empty() else float("nan")
        node_normal = glass.getNode("normal1").mat() if not glass.empty() else None
        model = glass.getNode("model").string() if not glass.empty() else ""
        if missing:
            return f"FAIL missing {missing}"
        if node_normal is None or node_normal.shape != (3, 1):
            return "FAIL Glass.normal1"
        return (
            f"OK  K1[0,0]={found['K1'][0, 0]:.6f} T={found['T'].ravel()} "
            f"n={index:.6g} model={model} normal1={np.asarray(node_normal).ravel()}"
        )
    finally:
        storage.release()


def cross_check(parameters, dataset_root):
    """Compare station A against A/calibrate/stereoParams.mat."""
    station = parameters["station"]
    candidate = os.path.join(dataset_root, station, "calibrate", "stereoParams.mat")
    if not os.path.isfile(candidate):
        return None
    import scipy.io as sio

    mat = sio.loadmat(candidate)
    rotation = np.asarray(mat["RotationOfCamera2"], dtype=float).reshape(3, 3)
    translation = np.asarray(mat["TranslationOfCamera2"], dtype=float).reshape(3)
    # parameters["R"] is already R_matlab^T, so R_matlab * R_xml must be identity.
    angle = np.degrees(
        np.arccos(np.clip((np.trace(rotation @ parameters["R"]) - 1.0) / 2.0, -1.0, 1.0))
    )
    return {
        "rotation_angle_deg": float(angle),
        "translation_delta_mm": float(np.linalg.norm(translation - parameters["T"])),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    default_root = r"D:\mywork\structure_light\dataset"
    parser.add_argument("--joint", default=os.path.join(default_root, "标定结果", "联合标定结果.mat"))
    parser.add_argument("--dataset", default=default_root)
    parser.add_argument("--reference-depth", type=float, default=1100.0)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args(argv)

    model = load_joint_model(arguments.joint)
    print(f"source: {arguments.joint}")
    print(f"n={model['n']:.6g}  d={model['d']:.6g}")
    print()

    failures = 0
    for station in STATIONS:
        parameters = station_parameters(model, station)
        text = build_xml(parameters, arguments.reference_depth)
        target = os.path.join(arguments.dataset, station, "calibrate", "glass_cal_JT.xml")
        print(f"===== station {station}")
        print(f"  K1 fx={parameters['K1'][0,0]:.6f} cx={parameters['K1'][0,2]:.6f} "
              f"cy={parameters['K1'][1,2]:.6f}")
        print(f"  K2 fx={parameters['K2'][0,0]:.6f} cx={parameters['K2'][0,2]:.6f} "
              f"cy={parameters['K2'][1,2]:.6f}")
        print(f"  T  ={np.array2string(parameters['T'], precision=6)}  |T|={np.linalg.norm(parameters['T']):.6f}")
        tilt = np.degrees(np.arccos(np.clip(parameters["normal1"][2], -1.0, 1.0)))
        azimuth = np.degrees(np.arctan2(parameters["normal1"][1], parameters["normal1"][0])) % 360.0
        print(f"  normal1 tilt={tilt:.3f} deg azimuth={azimuth:.3f} deg")
        print(f"  normal2 == R*normal1 by construction: "
              f"{np.allclose(parameters['normal2'], parameters['R'] @ parameters['normal1'], atol=1e-12)}")
        check = cross_check(parameters, arguments.dataset)
        if check:
            print(f"  vs {station}/calibrate/stereoParams.mat: rotation delta="
                  f"{check['rotation_angle_deg']:.3e} deg, translation delta="
                  f"{check['translation_delta_mm']:.3e} mm")

        if arguments.dry_run:
            print(f"  [dry-run] would write {target}")
            continue

        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        print(f"  wrote {target} ({len(text)} bytes)")
        verdict = probe_with_opencv(target, station)
        print(f"  opencv parse: {verdict}")
        if not verdict.startswith("OK"):
            failures += 1
        print()

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
