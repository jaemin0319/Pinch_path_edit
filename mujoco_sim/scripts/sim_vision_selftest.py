"""Self-test of stages 2-4 and the workspace-map editing rules in simulation, with a video (no camera, no arm).

The simulated Astra stands where the real one is calibrated (pac_vision cam2base.yaml, robot_pose.yaml) and sees
random everyday objects on the desk. Real Gemini calls segment its colour frame; scene_objects turns masks + depth +
the calibration into 3-D objects; the goal above the chosen object and the path around the obstacles are computed
from that alone. The simulator's own object poses (ground truth) are used only AFTER that, to score:
  - goal point vs the true point above the object, conservative boxes vs the true objects
  - every arm body against the TRUE object shapes along the executed motion (contacts, smallest distance per body)
Scenarios:
  S1  random objects -> a target named by its colour -> plan -> 13 checks -> execute
  S2  a tall object on the straight line to the target -> the plan must go around it
  S3  a tall object placed where the TCP passes >= 5 cm away but an arm link would hit it on the direct path
      (searched with the true shape) -> environment_collision must name the link; the plan must avoid it
  S4  editing with the workspace map: a drag leaving the map shows red + a notice; released there it is reverted;
      a drag into an obstacle fails validation (environment_collision); undo; a small edit passes and runs
Robot model and planner never see the true objects: the session's model is the usual scene; the true objects live in
a separate "world" model that copies the arm's joint values every step (the arm cannot push them in this test; a
contact would be counted).

Usage: python scripts/sim_vision_selftest.py [--seed 3] [--video ~/Downloads/pinch_vision_selftest.mp4]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from pinch_sim import sim_scene as ss
from pinch_sim.canvas import set_robot_pose
from pinch_sim.collision import CollisionChecker
from pinch_sim.detour import Planner
from pinch_sim.frames import DOWN
from pinch_sim.gemini_seg import DEFAULT_MODEL, SegResult, parse, segment
from pinch_sim.kinematics import Kinematics
from pinch_sim.model import ROOT, load_config, load_scene, ready_q
from pinch_sim.monitor import draw_overlay_2d
from pinch_sim.obstacles import EnvironmentChecker
from pinch_sim.overlay import build_overlay
from pinch_sim.real_arm import RealArm, apply_profile
from pinch_sim.scene_objects import KnownGeometry, PerceptionConfig, PinholeDeprojector, choose, extract, goal_above
from pinch_sim.session import Session
from pinch_sim.trajectory import time_path, track_ik
from pinch_sim.workspace_map import load_for

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
W, H, FPS = 1280, 720, 20
COLORS = [(80, 220, 80), (230, 80, 230), (60, 220, 230), (255, 160, 40), (90, 90, 255), (240, 240, 60)]


# ---------------------------------------------------------------------------------------------- video
class Video:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        if not self.w.isOpened():
            raise RuntimeError(f"cannot write {path}")
        self.frames = 0
        self.font = ImageFont.truetype(FONT, 22) if Path(FONT).exists() else None
        self.small = ImageFont.truetype(FONT, 17) if Path(FONT).exists() else None

    def compose(self, cam_img, side_img, title: str, lines: list[str]) -> np.ndarray:
        canvas = np.full((H, W, 3), 28, np.uint8)
        canvas[0:720, 0:960] = cv2.resize(cam_img, (960, 720), interpolation=cv2.INTER_AREA)
        if side_img is not None:
            canvas[0:240, 960:1280] = side_img
        im = Image.fromarray(canvas[:, :, ::-1])
        dr = ImageDraw.Draw(im, "RGBA")
        dr.rectangle([0, 0, 960, 40], fill=(0, 0, 0, 160))
        dr.text((12, 6), title, font=self.font, fill=(255, 255, 255))
        y = 252
        for ln in lines:
            if not ln:
                continue
            col = (255, 110, 110) if ln.startswith("!") else (140, 230, 140) if ln.startswith("✓") else (235, 235, 235)
            for part in self._wrap(ln.lstrip("!"), 296):
                if y > 600:
                    break
                dr.text((972, y), part, font=self.small, fill=col)
                y += 22
        legend = [("노란 상자: 인식한 장애물 (여유 포함)", (255, 220, 0)), ("청록 원: 목표점 / 분홍 +: 실제 위치", (0, 255, 255)),
                  ("흰 테두리 빨간 선: 작업 범위 밖", (255, 80, 80)), ("수정 중 경로 색: 높이 (파랑→빨강)", (170, 170, 255))]
        dr.rectangle([962, 612, 1278, 716], fill=(0, 0, 0, 120))
        for k, (t, c) in enumerate(legend):
            dr.text((970, 618 + 24 * k), t, font=self.small, fill=c)
        return np.array(im)[:, :, ::-1].copy()

    def _wrap(self, text: str, width: int) -> list[str]:
        if self.small is None or self.small.getlength(text) <= width:
            return [text]
        out, cur = [], ""
        for ch in text:
            if self.small.getlength(cur + ch) > width:
                out.append(cur)
                cur = "  " + ch
            else:
                cur += ch
        return out + [cur]

    def add(self, frame, hold_s: float = 0.0) -> None:
        for _ in range(max(1, int(round(hold_s * FPS)))):
            self.w.write(frame)
            self.frames += 1

    def close(self) -> None:
        self.w.release()


# ---------------------------------------------------------------------------------------------- drawing
def draw_masks(img, seg):
    out = img.copy()
    for k, o in enumerate(seg):
        c = np.array(COLORS[k % len(COLORS)], np.uint8)
        out[o.mask] = (0.5 * out[o.mask] + 0.5 * c).astype(np.uint8)
        x0, y0, x1, y1 = o.box_xyxy
        cv2.rectangle(out, (x0, y0), (x1, y1), tuple(int(v) for v in c), 1)
        cv2.putText(out, o.label, (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, o.label, (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return out


def draw_boxes(img, cam, snap, highlight=None):
    for o in snap.objects:
        lo, hi = o.box_lo, o.box_hi
        P = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        uv, front = cam.project(P)
        if not front.all():
            continue
        col = (0, 140, 255) if o.oid == highlight else (0, 220, 255) if o.source == "gemini" else (200, 200, 200)
        for a in range(8):
            for b in range(a + 1, 8):
                if bin(a ^ b).count("1") == 1:
                    cv2.line(img, tuple(np.round(uv[a]).astype(int)), tuple(np.round(uv[b]).astype(int)), col, 1,
                             cv2.LINE_AA)
    return img


def draw_goal(img, cam, est, true=None):
    uv, _ = cam.project(np.atleast_2d(est))
    c = tuple(np.round(uv[0]).astype(int))
    cv2.circle(img, c, 6, (255, 255, 0), 2, cv2.LINE_AA)
    if true is not None:
        uv, _ = cam.project(np.atleast_2d(true))
        t = tuple(np.round(uv[0]).astype(int))
        cv2.drawMarker(img, t, (255, 0, 255), cv2.MARKER_CROSS, 12, 2, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------------------------------------- harness
class Bench:
    def __init__(self, args):
        self.args = args
        self.cfg = apply_profile(load_config(), RealArm.load())
        pv = ROOT.parent / "pac_vision" / "config"
        rp = yaml.safe_load((pv / "robot_pose.yaml").read_text())
        set_robot_pose(rp["x_m"], rp["y_m"], rp["yaw_deg"])
        c2b = yaml.safe_load((pv / "cam2base.yaml").read_text())
        self.cam_pos, self.cam_xmat = ss.camera_pose_from_calibration(c2b["R"], c2b["t"])
        self.m, self.idx, self.sha = load_scene(self.cfg)
        self.kin, self.col = Kinematics(self.m, self.idx, self.cfg["ik"]), CollisionChecker(self.m, self.idx)
        self.wmap = load_for(self.m, self.idx, self.cfg)
        self.q0 = ready_q(self.m)[self.idx.qpos]
        self.pc = PerceptionConfig()
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.video = Video(Path(args.video).expanduser())
        self.report: dict = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": args.model, "seed": args.seed,
                             "gemini_replayed_from": args.replay_gemini, "scenarios": {}}
        self.empty = ss.build_world(self.cfg, [], self.cam_pos, self.cam_xmat)
        self.known = KnownGeometry(self.cfg, self.empty.cam)

    # ---------------------------------------------------------------- world, perception
    def world(self, objects):
        w = ss.build_world(self.cfg, objects, self.cam_pos, self.cam_xmat)
        cam = ss.Camera(w)
        side = mujoco.Renderer(w.m, 240, 320)
        return w, cam, side

    def perceive(self, name, w, cam, rng):
        img = cam.colour()
        dep = cam.depth_mm(rng)
        cv2.imwrite(str(self.out / f"{name}_rgb.png"), img)
        if self.args.replay_gemini:
            # the recorded answer of an earlier real call on the same scene (same seed): no API use
            src = Path(self.args.replay_gemini)
            raw = (src / f"{name}_gemini_raw.txt").read_text()
            rec = json.loads((src / "report.json").read_text())["scenarios"].get(name, {}).get("gemini", {})
            objs, dropped = parse(raw, img.shape[1], img.shape[0])
            seg = SegResult(objs, f"{rec.get('model', '?')} (기록 재사용)", float(rec.get("latency_s") or 0.0), raw,
                            dropped)
            if not np.array_equal(img, cv2.imread(str(src / f"{name}_rgb.png"))):
                seg.error = "replayed answer was recorded on a different image"
        else:
            seg = segment(img, model=self.args.model)
        (self.out / f"{name}_gemini_raw.txt").write_text(seg.raw_text)
        known = self.known.mask(w.d.qpos[w.idx.qpos], dep, self.pc.known_depth_tol_m)
        snap = extract(seg.objects, dep, PinholeDeprojector(w.cam), known, self.pc,
                       calibration_hash="sim-astra-from-cam2base", t_frame=time.monotonic())
        return img, dep, seg, snap

    def score(self, objects, snap):
        rows = []
        for g in objects:
            hits = [o for o in snap.objects if o.top_centre is not None]
            o = min(hits, key=lambda x: np.hypot(*(x.top_centre[:2] - g.top_centre[:2]))) if hits else None
            if o is None or np.hypot(*(o.top_centre[:2] - g.top_centre[:2])) > 0.05:
                rows.append({"true": g.label(), "found": False})
                continue
            e = o.top_centre - g.top_centre
            lo, hi = g.aabb()
            rows.append({"true": g.label(), "found": True, "label": o.label, "source": o.source,
                         "top_err_xy_mm": round(float(np.hypot(e[0], e[1])) * 1000, 1),
                         "top_err_z_mm": round(float(e[2]) * 1000, 1),
                         "box_contains_true": bool(np.all(o.box_lo <= lo + 1e-9) and np.all(o.box_hi >= hi - 1e-9)),
                         "box_min_gap_mm": round(float(min((lo - o.box_lo)[:2].min(), (o.box_hi - hi).min())) * 1000,
                                                 1)})
        return rows

    def target(self, snap, obj: ss.SimObject, w):
        """By the colour word, like a user naming it; several / none -> the object under the finger (the user points
        at its pixel)."""
        o, why = choose(snap, (obj.color,))
        how = f"label '{obj.color}'"
        if o is None:
            uv, _ = w.cam.project(np.atleast_2d(obj.top_centre - [0, 0, 0.01]))
            u, v = np.round(uv[0]).astype(int)
            cands = [x for x in snap.objects if x.source == "gemini" and x.status == "ok"]
            o = next((x for x in cands if self._mask_of(x) is not None and self._mask_of(x)[v, u]), None)
            how = f"pointing (label {why})"
        return o, how

    def _mask_of(self, so):
        return getattr(self, "_masks", {}).get(so.oid)

    # ---------------------------------------------------------------- frames
    def frame(self, w, cam, side, session, d, title, lines, snap=None, seg=None, goal=None, goal_true=None,
              highlight=None, img=None):
        w.d.qpos[w.idx.qpos] = d.qpos[self.idx.qpos]
        mujoco.mj_forward(w.m, w.d)
        im = cam.colour() if img is None else img.copy()
        if seg is not None:
            im = draw_masks(im, seg)
        if snap is not None:
            draw_boxes(im, w.cam, snap, highlight)
        if session is not None and session.path is not None:
            ov = build_overlay(session, d)
            draw_overlay_2d(im, w.cam, ov, line_px=3, minimal=True)
        if goal is not None:
            draw_goal(im, w.cam, goal, goal_true)
        side.update_scene(w.d, camera="side_cam")
        sim = side.render()[:, :, ::-1].copy()
        if session is not None and session.path is not None:
            scam = ss.CameraModel.from_mujoco(w.m, w.d, "side_cam", 320, 240)
            draw_overlay_2d(sim, scam, build_overlay(session, d), line_px=2, minimal=True)
        return self.video.compose(im, sim, title, lines)

    # ---------------------------------------------------------------- truth check of a motion
    def true_clearance(self, w, qs):
        """Every arm body vs the TRUE object geoms along joint values qs: contacts and the smallest distances."""
        obj = list(w.object_geoms().values())
        robot = [int(g) for g in w.idx.robot_geoms]
        per_body, contacts = {}, 0
        for q in qs:
            w.d.qpos[w.idx.qpos] = q
            mujoco.mj_fwdPosition(w.m, w.d)
            contacts += sum(1 for c in w.d.contact[:w.d.ncon] if (c.geom1 in obj) != (c.geom2 in obj))
            for g in robot:
                b = w.m.body(w.m.geom_bodyid[g]).name
                for o in obj:
                    dist = float(mujoco.mj_geomDistance(w.m, w.d, g, int(o), 0.3, None))
                    per_body[b] = min(per_body.get(b, np.inf), dist)
        return contacts, {k: round(v * 1000, 1) for k, v in sorted(per_body.items(), key=lambda kv: kv[1])}

    # ---------------------------------------------------------------- one target, plan, validate, run
    def session(self, snap):
        d = mujoco.MjData(self.m)
        d.qpos[:] = ready_q(self.m)
        mujoco.mj_forward(self.m, d)
        s = Session(self.m, self.idx, self.sha, self.cfg, d, threaded=False)
        s.workspace_map = self.wmap
        env = EnvironmentChecker.from_snapshot(self.cfg, snap, clearance_m=0.01)
        s.set_scene(env)
        return s, d, env

    def run_path(self, name, s, d, w, cam, side, snap, goal, goal_true, lines):
        s.cmd_select()
        s.cmd_validate(d)
        rep = s.report
        env_c = next((c for c in rep.checks if c.kind == "environment_collision"), None)
        res = {"validation": rep.summary(), "environment_collision": env_c.message if env_c else None}
        lines = lines + [("✓ " if rep.execution_allowed else "! ") + f"검증 {rep.summary()}",
                         f"  장애물 최소 {env_c.details['min_dist_m'] * 1000:.0f} mm ({env_c.details['body']})"
                         if env_c and env_c.status == "PASS" else f"  {env_c.message if env_c else ''}"]
        self.video.add(self.frame(w, cam, side, s, d, f"{name}: 검증", lines, snap=snap, goal=goal,
                                  goal_true=goal_true), 2.5)
        if not rep.execution_allowed:
            return res, lines
        qs = []
        s.cmd_approve(d)
        t_next = d.time
        while s.state == "EXECUTING":
            s.physics_step(d)
            s.watch(d)
            qs.append(d.qpos[self.idx.qpos].copy())
            if d.time >= t_next:
                t_next += 1.0 / FPS
                self.video.add(self.frame(w, cam, side, s, d, f"{name}: 실행 중 (시뮬)", lines, snap=snap,
                                          goal=goal, goal_true=goal_true))
        tcp = self.kin.fk(d.qpos[self.idx.qpos]).p_m
        contacts, per_body = self.true_clearance(w, qs[::4] + [qs[-1]])
        res.update({"execution": s.state, "final_tcp_err_to_goal_mm": round(float(np.linalg.norm(tcp - goal)) * 1000, 2),
                    "final_tcp_err_to_true_goal_mm": round(float(np.linalg.norm(tcp - goal_true)) * 1000, 1),
                    "true_contacts": contacts, "true_min_dist_per_body_mm": per_body})
        ok = s.state == "DONE" and contacts == 0
        lines = lines + [("✓ " if ok else "! ") + f"실행 {s.state}, 실제 물체와 접촉 {contacts}회",
                         f"  팔 전체 최소 거리 {min(per_body.values()):.0f} mm",
                         f"  ({min(per_body, key=per_body.get)})"]
        self.video.add(self.frame(w, cam, side, s, d, f"{name}: 도착", lines, snap=snap, goal=goal,
                                  goal_true=goal_true), 3.0)
        return res, lines

    # ---------------------------------------------------------------- scenarios
    def scenario(self, name, objects, target_obj, rng, title, extra_check=None, edit=False):
        w, cam, side = self.world(objects)
        img, dep, seg, snap = self.perceive(name, w, cam, rng)
        self._masks = {f"g{i}": so.mask for i, so in enumerate(seg.objects)}
        rows = self.score(objects, snap)
        rec = {"title": title, "objects_true": [o.summary() for o in objects], "gemini": seg.summary(),
               "snapshot": [o.summary() for o in snap.objects], "scene_version": snap.version, "score": rows}
        lines = [f"Gemini {seg.model}", f"  {len(seg.objects)}개 인식, {seg.latency_s:.1f} s"]
        if seg.error:
            lines.append("! " + seg.error[:60])
        self.video.add(self.video.compose(img, None, f"{name}: {title}", ["시뮬 Astra 영상",
                                          f"물체 {len(objects)}개 (무작위)"]), 2.0)
        self.video.add(self.frame(w, cam, side, None, self.empty.d, f"{name}: Gemini 세그멘테이션", lines,
                                  seg=seg.objects, img=img), 2.5)
        found = sum(r["found"] for r in rows)
        cont = sum(r.get("box_contains_true", False) for r in rows)
        lines += [f"3D 물체 {found}/{len(objects)}, 상자⊇실제 {cont}/{found}"]
        self.video.add(self.frame(w, cam, side, None, self.empty.d, f"{name}: 깊이 + 보정 → 3D 상자", lines,
                                  snap=snap, img=img), 2.5)
        tobj, how = self.target(snap, target_obj, w)
        if tobj is None:
            rec["result"] = "target not found"
            self.report["scenarios"][name] = rec
            return rec
        goal = goal_above(tobj, self.pc)
        goal_true = target_obj.top_centre + [0, 0, self.pc.standoff_m]
        e = goal - goal_true
        rec["target"] = {"chosen_by": how, "label": tobj.label, "goal_m": goal.round(4).tolist(),
                         "true_goal_m": goal_true.round(4).tolist(),
                         "goal_err_xy_mm": round(float(np.hypot(e[0], e[1])) * 1000, 1),
                         "goal_err_z_mm": round(float(e[2]) * 1000, 1)}
        lines += [f"목표: {tobj.label} ({how})",
                  ("✓ " if np.linalg.norm(e) < 0.01 else "! ") + f"목표점 오차 xy {rec['target']['goal_err_xy_mm']:.1f}"
                  f" / z {rec['target']['goal_err_z_mm']:+.1f} mm"]
        s, d, env = self.session(snap)
        planner = Planner(self.cfg, self.kin, self.col, env, self.wmap)
        if extra_check is not None:
            extra_check(rec, s, d, env, planner, goal, w, lines)
        ok, why = s.cmd_object_target(goal, d, planner, tobj.label)
        rec["plan"] = s.last_plan.summary() if s.last_plan else {"error": why}
        if not ok:
            lines.append("! 경로 없음: " + (s.last_plan.reason[:40] if s.last_plan else why))
            self.video.add(self.frame(w, cam, side, s, d, f"{name}: 경로 없음", lines, snap=snap, goal=goal), 3)
            self.report["scenarios"][name] = rec
            return rec
        rejected = [c for c in s.last_plan.candidates if not c["ok"]]
        lines += [f"계획: {s.last_plan.chosen} (후보 {len(s.last_plan.candidates)}개, 탈락 {len(rejected)})"]
        if rejected:
            lines.append(f"  direct 탈락: {rejected[0]['why'][:34]}" if rejected[0]["name"] == "direct" else "")
        self.video.add(self.frame(w, cam, side, s, d, f"{name}: 장애물 회피 경로 (팔 전체)", lines, snap=snap,
                                  goal=goal, goal_true=goal_true, highlight=tobj.oid), 3.0)
        if edit:
            rec["edit"], lines = self.edit_checks(name, s, d, w, cam, side, snap, goal, goal_true, lines)
        rec["run"], lines = self.run_path(name, s, d, w, cam, side, snap, goal, goal_true, lines)
        self.report["scenarios"][name] = rec
        cam.close()
        side.close()
        return rec

    # ---------------------------------------------------------------- S4: editing rules
    def edit_checks(self, name, s, d, w, cam, side, snap, goal, goal_true, lines):
        out = {}
        P = s.path.points_m
        fp0 = s.path.fingerprint
        # (a) a drag that leaves the workspace map: search the point / direction (radially out, down, in, up)
        best = None
        for k in range(len(P) // 4, len(P) - len(P) // 6, max(1, len(P) // 20)):
            r_dir = np.array([P[k, 0], P[k, 1], 0.0]) / max(np.hypot(P[k, 0], P[k, 1]), 1e-9)
            for dv in (r_dir, np.array([0, 0, -1.0]), -r_dir, (r_dir + np.array([0, 0, -1.0])) / np.sqrt(2)):
                if not s.edit_begin(k, P[k].copy(), free=True):
                    continue
                s.edit_update(P[k] + 0.15 * dv)
                r = s.workspace_check()
                s.edit_cancel()
                if r is not None and not r.inside:
                    best = (k, dv)
                    break
            if best:
                break
        if best is None:
            out["leave_map"] = "no drag within 15 cm leaves the map on this path"
        else:
            k, dv = best
            p0 = P[k].copy()
            s.edit_begin(k, p0, free=True)
            n0 = len(s.events)
            for i in range(1, 21):
                s.edit_update(p0 + 0.15 * dv * i / 20)
                s.update_workspace_notice()
                r = s.workspace_check()
                warn = r is not None and not r.inside
                self.video.add(self.frame(w, cam, side, s, d, f"{name}: 수정 - 작업영역 밖으로 끌기",
                                          lines + [("! 빨간 구간: 작업 가능 범위 밖" if warn else "드래그 중 ...")],
                                          snap=snap, goal=goal), 0.15)
            notices = [e.kind for e in s.events[n0:] if e.kind == "workspace"]
            self.video.add(self.frame(w, cam, side, s, d, f"{name}: 놓기 직전 (빨간 경고)",
                                      lines + ["! 빨간 구간: 작업 가능 범위 밖", "  알림: 닿을 수 없는 곳"],
                                      snap=snap, goal=goal), 2.0)
            kept = s.edit_end()
            reverted = (not kept) and s.path.fingerprint == fp0
            out["leave_map"] = {"index": int(k), "direction": dv.round(3).tolist(), "red_during_drag": bool(notices),
                                "notice_events": len(notices), "released_kept": bool(kept),
                                "reverted_to_before": bool(reverted),
                                "event": next((e.message for e in s.events[n0:] if e.kind == "workspace_revert"), "")}
            self.video.add(self.frame(w, cam, side, s, d, f"{name}: 놓음 → 수정 전으로 복귀",
                                      lines + [("✓ " if reverted else "! ") + "범위 밖에서 놓음 → 수정 취소",
                                               "  경로 = 수정 전과 동일" if reverted else "  경로가 바뀜!"],
                                      snap=snap, goal=goal), 2.5)
        # (b) a drag into an obstacle (inside the map): validation must fail on environment_collision
        others = [o for o in snap.objects if o.top_centre is not None and np.linalg.norm(o.top_centre[:2] - goal[:2]) > 0.06]
        if others:
            P = s.path.points_m
            ob = min(others, key=lambda o: float(np.min(np.linalg.norm(P[1:-1] - o.top_centre, axis=1))))
            k = 1 + int(np.argmin(np.linalg.norm(P[1:-1] - ob.top_centre, axis=1)))
            k = int(np.clip(k, len(P) // 5, len(P) - len(P) // 5))
            tgt = (ob.box_lo + ob.box_hi) / 2                     # into the obstacle's box (mid-height)
            kept, drags = False, 0
            for drags in range(1, 4):                              # one drag moves a point at most 15 cm
                P = s.path.points_m
                k = 1 + int(np.argmin(np.linalg.norm(P[1:-1] - tgt, axis=1)))
                dv = tgt - P[k]
                dv = dv / np.linalg.norm(dv) * min(0.15, float(np.linalg.norm(dv)))
                p0 = P[k].copy()
                s.edit_begin(k, p0, free=True)
                for i in range(1, 16):
                    s.edit_update(p0 + dv * i / 15)
                    s.update_workspace_notice()
                    self.video.add(self.frame(w, cam, side, s, d, f"{name}: 수정 - 장애물 쪽으로 끌기",
                                              lines + [f"→ {ob.label} 쪽으로 ({drags})"], snap=snap, goal=goal),
                                   0.12)
                kept = s.edit_end()
                pk = s.path.points_m[k]
                if np.all(pk >= ob.box_lo) and np.all(pk <= ob.box_hi):
                    break
            s.cmd_select()
            s.cmd_validate(d)
            rep = s.report
            env_c = next((c for c in rep.checks if c.kind == "environment_collision"), None)
            out["into_obstacle"] = {"obstacle": ob.label, "kept": bool(kept), "drags": drags,
                                    "validation": rep.summary(),
                                    "environment_collision": env_c.message if env_c else None,
                                    "state": s.state}
            self.video.add(self.frame(w, cam, side, s, d, f"{name}: 검증 실패 (장애물)", lines + [
                ("✓ " if not rep.execution_allowed else "! ") + f"검증 {rep.summary()[:28]}",
                f"  {(env_c.message if env_c else '')[:34]}"], snap=snap, goal=goal), 3.0)
            for _ in range(drags):                     # undo every kept drag
                s.handle_key("U", d)
            out["undo_back_to_plan"] = s.path.fingerprint == fp0
        # (c) a small edit that stays inside: up 3 cm at the middle
        P = s.path.points_m
        k = len(P) // 2
        p0 = P[k].copy()
        s.edit_begin(k, p0, free=True)
        for i in range(1, 11):
            s.edit_update(p0 + [0, 0, 0.03 * i / 10])
            s.update_workspace_notice()
            self.video.add(self.frame(w, cam, side, s, d, f"{name}: 수정 - 범위 안 (위로 3 cm)", lines,
                                      snap=snap, goal=goal), 0.15)
        out["small_edit_kept"] = bool(s.edit_end())
        out["small_edit_inside"] = bool(s.workspace_check() is None or s.workspace_check().inside)
        return out, lines + ["수정: 범위 밖→복귀, 장애물→검증 실패,", "  되돌리기, 위로 3 cm 수정"]


# ---------------------------------------------------------------------------------------------- S3 search
SWEEP_BODIES = ("link_1", "r_a_1")     # bodies near the base that only follow J1: no other path avoids a trap there


def find_link_trap(bench: Bench, objects, target_goal, want_detour: bool | None = None, max_plans: int = 25):
    """Scene setup only (TRUE shapes): a tall cylinder where the direct path's TCP stays >= 5 cm away horizontally but
    an arm link other than the gripper body would touch it, while the start and goal poses stay clear (also of the
    box grown by about the perception margins). want_detour True: the link must be one whose height depends on the
    pose (not SWEEP_BODIES) and the planner, given the grown box, must find another path; False: it must find none."""
    from pinch_sim.detour import DetourConfig
    from pinch_sim.frames import polar_to_floor
    pl = Planner(bench.cfg, bench.kin, bench.col, EnvironmentChecker(bench.cfg, []), bench.wmap)
    start = bench.kin.fk(bench.q0)
    name, wps = next(pl.candidates(start, bench.q0, target_goal))
    path = pl._path(name, start, bench.q0, wps)
    ik = track_ik(bench.kin, time_path(path, bench.cfg), bench.q0)
    qs, q_goal, tcp = ik.q[::3], ik.q[-1], path.points_m
    env = EnvironmentChecker(bench.cfg, [("trap", [0, 0, 0], [0.07, 0.07, 0.30])], clearance_m=0.0)
    g = env.obs[0]

    def place(xy, half_xy, top):
        env.m.geom_pos[g] = [xy[0], xy[1], top / 2]
        env.m.geom_size[g] = [half_xy, half_xy, top / 2]
        env.m.geom_rbound[g] = float(np.linalg.norm([half_xy, half_xy, top / 2]))
        env.m.geom_aabb[g] = [0.0, 0.0, 0.0, half_xy, half_xy, top / 2]

    best, plans = None, 0
    for r in np.arange(0.12, 0.36, 0.01):
        for th in np.radians(np.arange(-60, 100, 4)):
            xy = polar_to_floor(r, th, -1.0)[:2]
            if np.min(np.hypot(*(tcp[:, :2] - xy).T)) - 0.035 < 0.05:      # TCP passes within 5 cm: not a trap
                continue
            if any(np.hypot(*(xy - o.xy)) < o.radius_xy + 0.06 for o in objects):
                continue
            for h in (0.20, 0.24, 0.28, 0.32, 0.36):
                place(xy, 0.035, h)
                _, worst, _ = env.check_many(qs)
                if not (worst.contact or worst.min_dist_m <= 0.0) or worst.body == "housing_1":
                    continue
                if want_detour and worst.body in SWEEP_BODIES:
                    continue
                if env.check(bench.q0).min_dist_m <= 0.015 or env.check(q_goal).min_dist_m <= 0.015:
                    continue
                cand = (float(r), float(th), float(h), worst.body)
                if want_detour is None:
                    if best is None or h < best[2]:
                        best = cand
                    break
                place(xy, 0.06, h + 0.012)                                  # about the perceived box
                ends_ok = env.check(bench.q0).min_dist_m > 0.014 and env.check(q_goal).min_dist_m > 0.014
                place(xy, 0.035, h)
                if not ends_ok:
                    continue
                if plans >= max_plans:
                    return best
                plans += 1
                grown = EnvironmentChecker(bench.cfg, [("g", [xy[0] - 0.06, xy[1] - 0.06, 0.0],
                                                        [xy[0] + 0.06, xy[1] + 0.06, h + 0.012])], clearance_m=0.01)
                res = Planner(bench.cfg, bench.kin, bench.col, grown, bench.wmap,
                              DetourConfig(rrt_iters=300, rrt_time_s=3.0)).plan(start, bench.q0, target_goal)
                if (res.path is not None) == want_detour:
                    return cand
                break
    return best


def find_blocker_height(bench: Bench, tgt) -> float:
    """Scene setup only (true shapes): the tallest box on the straight line's midpoint that leaves the start and goal
    poses free but blocks the direct path. A taller one stands under the forearm at the goal: no path exists then."""
    start = bench.kin.fk(bench.q0)
    goal = tgt.top_centre + [0, 0, bench.pc.standoff_m]
    mid = (start.p_m[:2] + tgt.xy) / 2
    q_goal = bench.kin.solve_ik(goal, DOWN, bench.q0).q
    for h in np.arange(0.30, 0.15, -0.01):
        lo, hi = np.array([mid[0] - 0.05, mid[1] - 0.05, 0.0]), np.array([mid[0] + 0.05, mid[1] + 0.05, h + 0.01])
        env = EnvironmentChecker(bench.cfg, [("blk", lo, hi)], clearance_m=0.01)
        pl = Planner(bench.cfg, bench.kin, bench.col, env, bench.wmap)
        name, wps = next(pl.candidates(start, bench.q0, goal))
        if env.check(q_goal).min_dist_m > 0.015 and env.check(bench.q0).min_dist_m > 0.015 and \
                not pl.quick_check(pl._path(name, start, bench.q0, wps), bench.q0)["ok"]:
            return float(h)
    raise RuntimeError("no blocking height found for S2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--video", default=str(Path.home() / "Downloads" / f"pinch_vision_selftest_{time.strftime('%Y%m%d_%H%M')}.mp4"))
    ap.add_argument("--replay-gemini", metavar="RUN_DIR",
                    help="use the Gemini answers recorded by an earlier run (logs/selftest_*), same --seed: no API call")
    ap.add_argument("--out", default=str(ROOT / "logs" / f"selftest_{time.strftime('%Y%m%d_%H%M%S')}"))
    a = ap.parse_args()
    b = Bench(a)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    cam = b.empty.cam

    # S1 random objects
    objs1 = ss.random_objects(rng, 4, cam)
    b.scenario("S1", objs1, objs1[int(rng.integers(len(objs1)))], rng, "무작위 물체 4개 → 목표 위 목표점")

    # S2 a tall object on the straight line from the start to the target
    tgt = ss.SimObject("obj0", "cup", "red", dict(ss.PALETTE)["red"], np.array([0.05, -0.33]), 0.0,
                       np.array([0.035, 0.045]))
    h = find_blocker_height(b, tgt)
    start_xy = b.kin.fk(b.q0).p_m[:2]
    mid = (start_xy + tgt.xy) / 2
    blk = ss.SimObject("obj1", "box", "blue", dict(ss.PALETTE)["blue"], mid, 0.3, np.array([0.035, 0.03, h / 2]))
    objs2 = ss.random_objects(rng, 1, cam, fixed=[tgt, blk])
    b.scenario("S2", objs2, tgt, rng, "직선 경로 위 키 큰 물체 → 우회 + 경로 수정 규칙", edit=True)

    # S3 a link trap
    # targets far round from HOME: the arm sweeps a wide sector on the way
    targets3 = {True: ([-0.20, -0.26], [-0.22, -0.16], [-0.05, -0.32], [0.26, -0.20]),   # (searched 2026-11-23:
                False: ([-0.22, -0.16], [-0.20, -0.26])}                               #  first ones have one)
    for sname, want in (("S3", True), ("S3b", False)):
        trap = tgt3 = None
        for txy in targets3[want]:
            tgt3 = ss.SimObject("obj0", "ball", "yellow", dict(ss.PALETTE)["yellow"], np.array(txy), 0.0,
                                np.array([0.032]))
            trap = find_link_trap(b, [tgt3], tgt3.top_centre + [0, 0, b.pc.standoff_m], want_detour=want)
            if trap is not None:
                break
        if trap is None:
            b.report["scenarios"][sname] = {"result": f"no link trap {'with' if want else 'without'} a detour found"}
            continue
        from pinch_sim.frames import polar_to_floor
        r, th, h, body = trap
        bottle = ss.SimObject("obj1", "bottle", "green", dict(ss.PALETTE)["green"], polar_to_floor(r, th, -1.0)[:2],
                              0.0, np.array([0.035, h / 2]))

        def check_direct(rec, s, d, env, planner, goal, w, lines):
            """The direct path per arm body: against the perceived boxes (what the planner sees) and against the
            true bottle (scoring only)."""
            start = b.kin.fk(b.q0)
            name, wps = next(planner.candidates(start, b.q0, goal))
            path = planner._path(name, start, b.q0, wps)
            c = planner.quick_check(path, b.q0)
            ik = track_ik(b.kin, time_path(path, b.cfg), b.q0)
            _, worst, _ = env.check_many(ik.q)
            seen = {k: round(v * 1000, 1) for k, v in sorted(worst.per_body.items(), key=lambda kv: kv[1])}
            true_contacts, true_per_body = b.true_clearance(w, list(ik.q[::2]) + [ik.q[-1]])
            tcp_h = float(np.min(np.hypot(*(path.points_m[:, :2] - bottle.xy).T)) - bottle.size[0])
            rec["direct_path"] = {"tcp_horizontal_clearance_to_true_mm": round(tcp_h * 1000, 1),
                                  "quick_check": {k: v for k, v in c.items() if k != "q_end"},
                                  "per_body_to_perceived_boxes_mm": seen, "per_body_to_true_objects_mm": true_per_body,
                                  "true_contacts": true_contacts, "trap_search_body": body}
            hit = min(true_per_body, key=true_per_body.get)
            lines += [f"직선 경로: TCP는 병과 {tcp_h * 100:.1f} cm",
                      f"! 실제로는 {hit} {true_per_body[hit]:.0f} mm" + (" (접촉)" if true_per_body[hit] <= 0 else ""),
                      f"  인식 상자 기준 {min(seen, key=seen.get)} {min(seen.values()):.0f} mm → 탈락"]
        b.scenario(sname, [tgt3, bottle], tgt3, rng, "TCP는 멀지만 팔 링크가 닿는 배치" + (
            " → 다른 길로 우회" if want else " → 우회로 없음, 움직이지 않아야 함"), extra_check=check_direct)
    b.report["elapsed_s"] = round(time.time() - t0, 1)
    b.report["video"] = str(b.video.path)
    b.video.close()
    (b.out / "report.json").write_text(json.dumps(b.report, indent=1, ensure_ascii=False, default=str))
    print(json.dumps(b.report, indent=1, ensure_ascii=False, default=str)[:6000])
    print(f"video: {b.video.path} ({b.video.frames} frames, {b.video.frames / FPS:.0f} s); report: {b.out}/report.json")


if __name__ == "__main__":
    main()
