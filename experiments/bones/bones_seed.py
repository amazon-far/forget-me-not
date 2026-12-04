"""Convert the Bones-SEED G1 motions into the motion store of the motion tracking task.

Usage:
    python experiments/bones/bones_seed.py convert --meta META.parquet --labels LABELS.json
        --csv-root DIR --out DIR [--sessions NAME,NAME] [--workers 16] [--limit N]
    python experiments/bones/bones_seed.py check CSV [CSV ...]    # print the quality numbers
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import csv
import json
import math
import os
import sys
import time
from importlib import resources
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from forget_me_not.environments.jax.tracking import bones  # noqa: E402
from bones_categories import _text, categorize  # noqa: E402

SCENE_XML = Path(str(resources.files("holosoma").joinpath("data", "robots", "g1", "scenes", "scene_g1_29dof_wbt_plane.xml")))
FPS = bones.STORE_FPS

PEN_M = 0.03
FLY_M = 0.04
CONTACT_M = 0.01
CONTACT_VZ = 0.10  # m/s
LIMIT_RAD = 0.05
SELF_M = 0.04
# Each flag maps to (quality number, bound, meaning)
QUALITY = {
    "short": ("duration_s", 1.0, "shorter than 1 s"),
    "glitch": ("root_speed_max", 8.0, "a root jump: the root faster than 8 m/s (or a joint faster than 40 rad/s, or a NaN)"),
    "penetration": ("pen_max_m", 0.06, "a body point more than 6 cm under the floor, or more than 5 % of the frames 3 cm under it"),
    "flying": ("flight_max_s", 0.8, "the whole body more than 4 cm above the floor for over 0.8 s, or hovering (10th percentile of the lowest point above 4 cm)"),
    "skating": ("skate_ms", 0.20, "the standing feet slide faster than 0.20 m/s on average"),
    "joint_limits": ("limit_max_rad", 0.15, "a joint more than 0.15 rad past its range, or more than 5 % of the frames 0.05 rad past it"),
    "self_collision": ("selfcol_frac", 0.10, "more than 10 % of the frames with two body parts more than 4 cm inside each other (the slim hands; a hand"
                                               " that brushes 2-4 cm into the thigh capsule is common in the retargets and stays)"),
}
JOINT_SPEED_MAX = 40.0  # rad/s
PEN_FRAC_MAX = 0.05
FLOAT_MAX = 0.04  # m
LIMIT_FRAC_MAX = 0.05


class Kinematics:
    def __init__(self, xml: Path = SCENE_XML):
        import mujoco

        from holosoma.config_values.robot import g1_29dof
        from holosoma.utils import self_collision as table_module

        self.mujoco = mujoco
        model = mujoco.MjModel.from_xml_path(str(xml))
        self.model, self.data = model, mujoco.MjData(model)
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(model.njnt)]
        if tuple(names[1:]) != bones.G1_29DOF_JOINTS or model.nq != 36:
            raise ValueError(f"{xml}: the joints are not G1_29DOF_JOINTS after one free joint")
        floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.floor = floor
        self.geoms = np.asarray([g for g in range(model.ngeom) if g != floor and model.geom_contype[g] and model.geom_bodyid[g] > 0])
        self.geom_type = np.asarray(model.geom_type[self.geoms])
        self.geom_size = np.asarray(model.geom_size[self.geoms])
        self.geom_rbound = np.asarray(model.geom_rbound[self.geoms])
        geom_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or "" for g in self.geoms]
        self.feet = {side: np.asarray([i for i, n in enumerate(geom_names) if n.startswith(f"{side}_foot")]) for side in ("left", "right")}
        if not all(len(v) for v in self.feet.values()):
            raise ValueError("no foot collision geoms")
        self.table = table_module.sphere_table(model, dict(g1_29dof.init_state.default_joint_angles), 0.01, table_module.parts(slim_hands=True))
        self.lower = model.jnt_range[1:, 0].copy()
        self.upper = model.jnt_range[1:, 1].copy()
        self.limited = model.jnt_limited[1:].astype(bool)

    def run(self, qpos: np.ndarray) -> Dict[str, Any]:
        """Return per frame the lowest body point, the soles and the deepest self contact."""
        mj, model, d = self.mujoco, self.model, self.data
        T = qpos.shape[0]
        gpos = np.empty((T, len(self.geoms), 3))
        gzrow = np.empty((T, len(self.geoms), 3))
        xpos = np.empty((T, model.nbody, 3))
        xmat = np.empty((T, model.nbody, 9))
        for t in range(T):
            d.qpos[:] = qpos[t]
            mj.mj_kinematics(model, d)
            gpos[t] = d.geom_xpos[self.geoms]
            gzrow[t] = d.geom_xmat[self.geoms].reshape(-1, 3, 3)[:, 2, :]
            xpos[t] = d.xpos
            xmat[t] = d.xmat
        # Lowest point of each geom
        z = gpos[..., 2]
        size = self.geom_size[None]
        bottom = z - self.geom_rbound[None]
        sphere, capsule, box = self.geom_type == 2, self.geom_type == 3, self.geom_type == 6
        bottom[:, sphere] = z[:, sphere] - size[:, sphere, 0]
        bottom[:, capsule] = z[:, capsule] - np.abs(gzrow[:, capsule, 2]) * size[:, capsule, 1] - size[:, capsule, 0]
        bottom[:, box] = z[:, box] - np.sum(np.abs(gzrow[:, box, :]) * size[:, box, :], axis=-1)
        # Deepest self contact of each frame
        table = self.table
        local = table.local.astype(np.float64)
        selfcol = np.zeros(T)
        for a in range(0, T, 512):
            b = min(T, a + 512)
            rot = xmat[a:b, table.body].reshape(b - a, -1, 3, 3)
            centres = xpos[a:b, table.body] + np.einsum("tsij,sj->tsi", rot, local)
            depth = (table.radius[table.first] + table.radius[table.second])[None] - np.linalg.norm(centres[:, table.first] - centres[:, table.second], axis=-1)
            selfcol[a:b] = np.maximum(depth.max(axis=1), 0.0) if depth.size else 0.0
        return {
            "lowest": bottom.min(axis=1),
            "sole": {side: gpos[:, idx].mean(axis=1) for side, idx in self.feet.items()},
            "sole_low": {side: bottom[:, idx].min(axis=1) for side, idx in self.feet.items()},
            "selfcol": selfcol,
        }


def _rolling_min(values: np.ndarray, half: int) -> np.ndarray:
    from numpy.lib.stride_tricks import sliding_window_view

    padded = np.pad(values, (half, half), mode="edge")
    return sliding_window_view(padded, 2 * half + 1).min(axis=1)


def _runs(mask: np.ndarray) -> int:
    """Return the length of the longest run of true values."""
    best = run = 0
    for v in mask:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def yaw_of(quat_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = (quat_wxyz[:, i] for i in range(4))
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def motion_features(qpos: np.ndarray, fps: float = FPS) -> Dict[str, float]:
    xy = qpos[:, 0:2]
    # Smooth the heading over one second to remove the pelvis swing of each step
    raw = yaw_of(qpos[:, 3:7])
    width = max(1, int(round(fps)))
    kernel = np.ones(width) / width
    pad = lambda v: np.pad(v, (width // 2, width - 1 - width // 2), mode="edge")  # noqa: E731
    yaw = np.unwrap(np.arctan2(np.convolve(pad(np.sin(raw)), kernel, "valid"), np.convolve(pad(np.cos(raw)), kernel, "valid")))
    T = len(qpos)
    if T < 3:
        return {"path_m": 0.0, "net_m": 0.0, "speed_ms": 0.0, "v_fwd": 0.0, "v_lat": 0.0, "yaw_net_deg": 0.0, "yaw_path_deg": 0.0, "dir": "none", "moving_frac": 0.0}
    vel = np.gradient(xy, 1.0 / fps, axis=0)
    # Forward is the pelvis x axis in the horizontal plane
    c, s = np.cos(yaw), np.sin(yaw)
    fwd = c * vel[:, 0] + s * vel[:, 1]
    lat = -s * vel[:, 0] + c * vel[:, 1]
    speed = np.hypot(vel[:, 0], vel[:, 1])
    moving = speed > 0.25
    path = float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)))
    if moving.sum() >= max(5, int(0.1 * T)):
        mf, ml = float(np.mean(fwd[moving])), float(np.mean(lat[moving]))
        angle = math.degrees(math.atan2(ml, mf))
        direction = "forward" if abs(angle) <= 45.0 else ("backward" if abs(angle) >= 135.0 else "sideways")
    else:
        mf = ml = 0.0
        direction = "none"
    return {
        "path_m": path, "net_m": float(np.linalg.norm(xy[-1] - xy[0])), "speed_ms": float(np.mean(speed[moving])) if moving.any() else 0.0,
        "v_fwd": mf, "v_lat": ml, "yaw_net_deg": float(np.degrees(yaw[-1] - yaw[0])), "yaw_path_deg": float(np.degrees(np.sum(np.abs(np.diff(yaw))))),
        "dir": direction, "moving_frac": float(moving.mean()),
    }


def quality(qpos: np.ndarray, kin: Kinematics, fps: float = FPS) -> Tuple[Dict[str, float], List[str]]:
    T = len(qpos)
    numbers: Dict[str, float] = {"duration_s": T / fps}
    flags: List[str] = []
    if T < 2 or not np.all(np.isfinite(qpos)):
        return {**numbers, "root_speed_max": float("inf")}, ["glitch"] + (["short"] if T / fps < QUALITY["short"][1] else [])
    root_speed = np.linalg.norm(np.diff(qpos[:, 0:3], axis=0), axis=1) * fps
    joint_speed = np.abs(np.diff(qpos[:, 7:36], axis=0)) * fps
    numbers["root_speed_max"] = float(root_speed.max())
    numbers["joint_speed_max"] = float(joint_speed.max())
    out = kin.run(qpos)
    lowest = out["lowest"]
    numbers["pen_max_m"] = float(max(0.0, -lowest.min()))
    numbers["pen_frac"] = float(np.mean(lowest < -PEN_M))
    numbers["flight_max_s"] = _runs(lowest > FLY_M) / fps
    numbers["float_m"] = float(np.percentile(lowest, 10))
    numbers["lowest_median_m"] = float(np.median(lowest))
    # The local floor is the lowest sole height within 1 s of each frame
    lower = np.minimum(out["sole_low"]["left"], out["sole_low"]["right"])
    local = _rolling_min(lower, int(round(fps)))
    numbers["floor_level_m"] = float(np.median(local))
    numbers["floor_drift_m"] = float(np.percentile(local, 95) - np.percentile(local, 5))
    # A standing foot is near its lowest height, near the local floor and has a low vertical speed
    skate_sum, skate_n = 0.0, 0
    for side in ("left", "right"):
        sole, low = out["sole"][side], out["sole_low"][side]
        v = np.gradient(sole, 1.0 / fps, axis=0)
        standing = (low < _rolling_min(low, int(round(0.5 * fps))) + CONTACT_M) & (low < local + FLY_M) & (np.abs(v[:, 2]) < CONTACT_VZ)
        if standing.any():
            skate_sum += float(np.sum(np.hypot(v[standing, 0], v[standing, 1])))
            skate_n += int(standing.sum())
    numbers["skate_ms"] = skate_sum / skate_n if skate_n else 0.0
    numbers["stand_frac"] = skate_n / (2.0 * T)
    joints = qpos[:, 7:36]
    past = np.maximum(kin.lower[None] - joints, 0.0) + np.maximum(joints - kin.upper[None], 0.0)
    past[:, ~kin.limited] = 0.0
    numbers["limit_max_rad"] = float(past.max())
    numbers["limit_frac"] = float(np.mean(past.max(axis=1) > LIMIT_RAD))
    numbers["selfcol_max_m"] = float(out["selfcol"].max())
    numbers["selfcol_frac"] = float(np.mean(out["selfcol"] > SELF_M))
    if numbers["duration_s"] < QUALITY["short"][1]:
        flags.append("short")
    if numbers["root_speed_max"] > QUALITY["glitch"][1] or numbers["joint_speed_max"] > JOINT_SPEED_MAX:
        flags.append("glitch")
    if numbers["pen_max_m"] > QUALITY["penetration"][1] or numbers["pen_frac"] > PEN_FRAC_MAX:
        flags.append("penetration")
    if numbers["flight_max_s"] > QUALITY["flying"][1] or numbers["float_m"] > FLOAT_MAX:
        flags.append("flying")
    if numbers["skate_ms"] > QUALITY["skating"][1]:
        flags.append("skating")
    if numbers["limit_max_rad"] > QUALITY["joint_limits"][1] or numbers["limit_frac"] > LIMIT_FRAC_MAX:
        flags.append("joint_limits")
    if numbers["selfcol_frac"] > QUALITY["self_collision"][1]:
        flags.append("self_collision")
    return numbers, flags


META_COLUMNS = ("move_name", "move_org_name", "move_g1_path", "move_duration_frames", "package", "category", "is_mirror", "is_neutral",
                "content_name", "content_type_of_movement", "content_body_position", "content_props", "content_uniform_style",
                "content_short_description", "content_short_description_2", "content_technical_description", "content_natural_desc_1",
                "content_horizontal_move", "content_vertical_move", "take_actor")


def read_meta(path: str) -> List[Dict[str, Any]]:
    import pandas as pd

    frame = pd.read_parquet(path)
    frame = frame[frame["is_seed"]]
    return [{k: (None if (isinstance(v, float) and math.isnan(v)) else v) for k, v in row.items()} for row in frame[list(META_COLUMNS)].to_dict("records")]


def read_segments(path: str | None) -> Dict[str, Tuple[int, str]]:
    """Map move_org_name to (segment count, joined segment texts) from the labels JSON."""
    if not path:
        return {}
    with open(path) as handle:
        rows = json.load(handle)
    out = {}
    for row in rows:
        events = row.get("events") or []
        out[str(row.get("move_org_name"))] = (len(events), " | ".join(str(e.get("description", "")).strip() for e in events))
    return out


def motion_id(row: Mapping[str, Any]) -> str:
    return str(row["move_name"])


_KIN = None


def _kin() -> Kinematics:
    global _KIN
    if _KIN is None:
        _KIN = Kinematics()
    return _KIN


def convert_one(csv_path: str) -> Tuple[np.ndarray, Dict[str, Any], List[str], Dict[str, Any]]:
    qpos = bones.csv_to_qpos(csv_path).astype(np.float64)
    numbers, flags = quality(qpos, _kin())
    feats = motion_features(qpos)
    return qpos.astype(np.float32), numbers, flags, feats


def convert_session(job: Tuple[str, List[Dict[str, Any]], str]) -> Dict[str, Any]:
    csv_dir, rows, out_dir = job
    session = Path(csv_dir).name
    t0 = time.time()
    qposes, records, failures = [], [], []
    for row in rows:
        path = os.path.join(csv_dir, Path(str(row["move_g1_path"])).name)
        try:
            qpos, numbers, flags, feats = convert_one(path)
        except Exception as error:  # noqa: BLE001
            failures.append({"id": motion_id(row), "error": f"{type(error).__name__}: {error}"[:300]})
            continue
        qposes.append(qpos)
        records.append({"id": motion_id(row), "frames": int(len(qpos)), "numbers": numbers, "flags": flags, "feats": feats})
    lengths = np.asarray([len(q) for q in qposes], dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64) if len(lengths) else np.zeros(0, np.int64)
    np.savez(os.path.join(out_dir, f"{session}.npz"), qpos=np.concatenate(qposes) if qposes else np.zeros((0, 36), np.float32),
             start=starts, length=lengths, ids=np.asarray([r["id"] for r in records]))
    with open(os.path.join(out_dir, f"{session}.json"), "w") as handle:
        json.dump({"session": session, "records": records, "failures": failures, "seconds": time.time() - t0}, handle)
    return {"session": session, "motions": len(records), "failures": len(failures), "seconds": time.time() - t0}


SHARD_MOTIONS = 2000
INDEX_COLUMNS = ("id", "g1_path", "shard", "row", "frames", "duration_s", "category", "keep", "flags", "tags", "mirror", "style",
                 "package", "bones_category", "type_of_movement", "body_position", "props", "content_name", "actor", "segments",
                 "short_desc", "natural_desc", "segment_text",
                 "dir", "speed_ms", "v_fwd", "v_lat", "path_m", "net_m", "yaw_net_deg", "yaw_path_deg",
                 "pen_max_m", "pen_frac", "flight_max_s", "float_m", "floor_drift_m", "skate_ms", "stand_frac", "limit_max_rad", "limit_frac",
                 "selfcol_max_m", "selfcol_frac", "root_speed_max", "joint_speed_max")


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return "" if math.isnan(value) else (f"{value:.4f}" if abs(value) < 1e6 else f"{value:.1f}")
    if isinstance(value, (list, tuple)):
        return " ".join(str(v) for v in value)
    return "" if value is None else str(value)


def build_store(meta: Sequence[Mapping[str, Any]], segments: Mapping[str, Tuple[int, str]], session_dir: str, out: str) -> Dict[str, Any]:
    by_id = {motion_id(row): row for row in meta}
    entries = []  # (category, tags, record, session npz)
    failures = []
    for path in sorted(Path(session_dir).glob("*.json")):
        data = json.loads(path.read_text())
        failures += data["failures"]
        for record in data["records"]:
            row = by_id[record["id"]]
            category, tags = categorize(row, record["feats"])
            entries.append((category, tags, record, path.with_suffix(".npz")))
    os.makedirs(out, exist_ok=True)
    index_rows = []
    motion_qpos: Dict[str, np.ndarray] = {}
    for npz in sorted({e[3] for e in entries}):
        with np.load(npz) as data:
            qpos_all = data["qpos"]
            for m, s0, n in zip(data["ids"], data["start"], data["length"]):
                motion_qpos[str(m)] = qpos_all[int(s0):int(s0) + int(n)]
    writes = []

    def session_qpos(npz: Path, motion: str) -> np.ndarray:
        return motion_qpos[motion]

    for category in bones.CATEGORIES:
        group = sorted([e for e in entries if e[0] == category], key=lambda e: e[2]["id"])
        for k in range(0, len(group), SHARD_MOTIONS):
            chunk = group[k:k + SHARD_MOTIONS]
            shard = f"shards/{category}/{category}_{k // SHARD_MOTIONS:03d}.npz"
            qposes, starts, lengths, ids = [], [], [], []
            offset = 0
            for _, tags, record, npz in chunk:
                qpos = session_qpos(npz, record["id"])
                qposes.append(qpos)
                starts.append(offset)
                lengths.append(len(qpos))
                ids.append(record["id"])
                row = by_id[record["id"]]
                n_seg, seg_text = segments.get(str(row.get("move_org_name")), (0, ""))
                numbers, feats = record["numbers"], record["feats"]
                index_rows.append({
                    "id": record["id"], "g1_path": row["move_g1_path"], "shard": shard, "row": offset, "frames": len(qpos),
                    "duration_s": len(qpos) / FPS, "category": category, "keep": int(not record["flags"]), "flags": record["flags"],
                    "tags": tags, "mirror": int(bool(row.get("is_mirror"))), "style": _text(row.get("content_uniform_style")) or "neutral",
                    "package": row.get("package"), "bones_category": row.get("category"), "type_of_movement": row.get("content_type_of_movement"),
                    "body_position": row.get("content_body_position"), "props": row.get("content_props"), "content_name": row.get("content_name"),
                    "actor": row.get("take_actor"), "segments": n_seg, "short_desc": row.get("content_short_description"),
                    "natural_desc": row.get("content_natural_desc_1"), "segment_text": seg_text,
                    **{k2: feats.get(k2) for k2 in ("dir", "speed_ms", "v_fwd", "v_lat", "path_m", "net_m", "yaw_net_deg", "yaw_path_deg")},
                    **{k2: numbers.get(k2) for k2 in ("pen_max_m", "pen_frac", "flight_max_s", "float_m", "floor_drift_m", "skate_ms", "stand_frac", "limit_max_rad",
                                                      "limit_frac", "selfcol_max_m", "selfcol_frac", "root_speed_max", "joint_speed_max")},
                })
                offset += len(qpos)
            os.makedirs(os.path.join(out, os.path.dirname(shard)), exist_ok=True)
            writes.append((os.path.join(out, shard), np.concatenate(qposes).astype(np.float32), np.asarray(starts, np.int64),
                           np.asarray(lengths, np.int64), np.asarray(ids)))
    def write(item):
        path, qpos, starts, lengths, ids = item
        np.savez_compressed(path, qpos=qpos, start=starts, length=lengths, ids=ids, fps=np.asarray([FPS]), joint_names=np.asarray(bones.G1_29DOF_JOINTS))
        return path
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(16, os.cpu_count() or 1))) as pool:
        list(pool.map(write, writes))
    with gzip.open(os.path.join(out, bones.INDEX_FILE), "wt", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(INDEX_COLUMNS)
        for row in index_rows:
            writer.writerow([_fmt(row.get(c)) for c in INDEX_COLUMNS])
    summary = summarize(index_rows, failures, len(meta))
    with open(os.path.join(out, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=1)
    return summary


def summarize(rows: Sequence[Mapping[str, Any]], failures: Sequence[Mapping[str, Any]], meta_count: int) -> Dict[str, Any]:
    hours = lambda rs: sum(float(r["duration_s"]) for r in rs) / 3600.0  # noqa: E731
    total_h = hours(rows)
    per_cat = {}
    for category in bones.CATEGORIES:
        rs = [r for r in rows if r["category"] == category]
        kept = [r for r in rs if r["keep"]]
        per_cat[category] = {"motions": len(rs), "hours": round(hours(rs), 2), "kept_motions": len(kept), "kept_hours": round(hours(kept), 2),
                             "excluded_by_default": category in bones.EXCLUDED_CATEGORIES,
                             "neutral_kept_hours": round(hours([r for r in kept if r["style"] == "neutral"]), 2)}
    flag_share = {}
    for flag in bones.FLAGS:
        rs = [r for r in rows if flag in r["flags"]]
        only = [r for r in rs if r["flags"] == [flag]]
        flag_share[flag] = {"motions": len(rs), "share_motions": round(len(rs) / max(len(rows), 1), 4), "hours": round(hours(rs), 2),
                            "share_hours": round(hours(rs) / max(total_h, 1e-9), 4), "only_this_flag": len(only), "rule": QUALITY[flag][2]}
    removed = [r for r in rows if not r["keep"]]
    return {
        "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "fps": FPS, "euler": bones.EULER,
        "metadata_seed_motions": meta_count, "converted": len(rows), "failed": len(failures), "failures_head": list(failures)[:20],
        "hours": round(total_h, 2), "removed_motions": len(removed), "removed_share_motions": round(len(removed) / max(len(rows), 1), 4),
        "removed_hours": round(hours(removed), 2), "removed_share_hours": round(hours(removed) / max(total_h, 1e-9), 4),
        "flags": flag_share, "categories": per_cat,
        "thresholds": {k: {"number": v[0], "bound": v[1], "rule": v[2]} for k, v in QUALITY.items()},
    }


def _sessions_of(meta: Sequence[Mapping[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for row in meta:
        session = str(row["move_g1_path"]).split("/")[-2]
        out.setdefault(session, []).append(dict(row))
    return out


def cmd_convert(args) -> None:
    meta = read_meta(args.meta)
    segments = read_segments(args.labels)
    sessions = _sessions_of(meta)
    names = sorted(sessions) if not args.sessions else [s for s in args.sessions.split(",") if s]
    if args.limit:
        for name in names:
            sessions[name] = sessions[name][: args.limit]
    work = os.path.join(args.out, "_sessions")
    os.makedirs(work, exist_ok=True)
    jobs = [(os.path.join(args.csv_root, name), sessions[name], work) for name in names if not os.path.exists(os.path.join(work, f"{name}.json"))]
    print(f"SESSIONS {len(names)} to do {len(jobs)} motions {sum(len(sessions[n]) for n in names)}", flush=True)
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done in pool.map(convert_session, jobs):
            print(f"SESSION {done['session']} motions {done['motions']} failures {done['failures']} {done['seconds']:.0f} s "
                  f"(elapsed {time.time() - t0:.0f} s)", flush=True)
    kept_meta = [row for name in names for row in sessions[name]]
    summary = build_store(kept_meta, segments, work, args.out)
    print("SUMMARY " + json.dumps({k: summary[k] for k in ("converted", "failed", "hours", "removed_share_motions", "removed_share_hours")}), flush=True)


def cmd_check(args) -> None:
    kin = Kinematics()
    for path in args.csv:
        qpos = bones.csv_to_qpos(path).astype(np.float64)
        numbers, flags = quality(qpos, kin)
        feats = motion_features(qpos)
        print(Path(path).name, json.dumps({"flags": flags, **{k: round(v, 3) for k, v in numbers.items()},
                                           **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in feats.items()}}))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    convert = sub.add_parser("convert")
    convert.add_argument("--meta", required=True)
    convert.add_argument("--labels", default=None)
    convert.add_argument("--csv-root", required=True, help="the g1/csv folder (one sub folder per session)")
    convert.add_argument("--out", required=True)
    convert.add_argument("--sessions", default="")
    convert.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    convert.add_argument("--limit", type=int, default=0, help="at most this many motions per session (a test)")
    convert.set_defaults(func=cmd_convert)
    check = sub.add_parser("check")
    check.add_argument("csv", nargs="+")
    check.set_defaults(func=cmd_check)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
