from __future__ import annotations

import argparse
import csv
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from core.gui import teach_wizard
from open.config import load_config_file


ModeGuard = Callable[[], dict[str, Any]]
ConfigureTeach = Callable[[str, Path, str], None]
SetPhase = Callable[..., None]
RecordPoint = Callable[[str], bool]
ApplyTeach = Callable[[argparse.Namespace], dict[str, Any]]


@dataclass
class TeachSession:
    session_id: str
    object_name: str
    skill: str
    variant: str | None
    arm: str
    service_prefix: str
    files: teach_wizard.TeachFiles
    phases: list[dict[str, Any]]
    phase_index: int = 0
    phase_start_index: int | None = None
    status: str = "ready"
    started_at: float = 0.0
    completed_at: float | None = None
    message: str = ""
    result: dict[str, Any] = field(default_factory=dict)


class TeachSessionManager:
    """Manage one manually sampled Skill teaching session.

    TEACH mode only provides gravity compensation. A phase must be started
    explicitly before the ROS recorder accepts manual waypoint requests. Each
    phase may contain any positive number of waypoints; ending it advances the
    same CSV session to the next registered phase.
    """

    def __init__(
        self,
        *,
        mock: bool = False,
        mode_guard: ModeGuard | None = None,
        configure_teach: ConfigureTeach | None = None,
        set_phase: SetPhase | None = None,
        record_point: RecordPoint | None = None,
        apply_teach: ApplyTeach | None = None,
        state_path: Path | None = None,
    ) -> None:
        self.mock = bool(mock)
        self._mode_guard = mode_guard or teach_wizard._require_managed_teach_mode
        self._configure_teach = (
            configure_teach or teach_wizard._configure_existing_recorder_output
        )
        self._set_phase = set_phase or teach_wizard._set_existing_recorder_phase
        self._record_point = record_point or self._record_via_service
        self._apply_teach = apply_teach or teach_wizard.run_apply
        self._state_path = Path(state_path).expanduser() if state_path else None
        self._lock = threading.RLock()
        self._session: TeachSession | None = self._load_state()

    def start(self, args: dict[str, Any]) -> dict[str, Any]:
        """Start the current phase, creating the Skill session if necessary."""

        with self._lock:
            self._reload_state()
            if self._session and self._session.status == "teaching":
                raise RuntimeError("当前 phase 正在示教；请先结束当前 phase。")
            if self._session and self._session.status == "ready":
                self._require_same_target(args, self._session)
                session = self._session
                if not self.mock:
                    self._mode_guard()
                    # Re-bind the recorder on every phase start so a recorder
                    # restart resumes the verified session CSV and next index.
                    self._configure_teach(
                        session.service_prefix,
                        session.files.csv,
                        session.arm,
                    )
            else:
                session = self._new_session(args)
                self._session = session

            phase = self._current_phase(session)
            session.phase_start_index = self._next_index(session.files.csv)
            try:
                if not self.mock:
                    self._set_phase(
                        session.service_prefix,
                        str(phase["phase"]),
                        active=True,
                    )
            except Exception:
                session.phase_start_index = None
                raise
            session.status = "teaching"
            session.message = (
                f"当前示教 phase：{phase['phase']}。"
                "拖动机械臂和夹爪后，点击“记录示教点”或执行 CLI 录点命令。"
            )
            self._persist()
            return self._payload(session)

    def record(self, args: dict[str, Any] | None = None) -> dict[str, Any]:
        del args
        with self._lock:
            self._reload_state()
            session = self._require_session("teaching")
            if not self.mock:
                self._mode_guard()
            before = self._recorded_indices(session.files.csv)
            expected_index = max(before, default=-1) + 1
            if self.mock:
                self._append_mock_sample(session)
                ok = True
            else:
                ok = self._record_point(session.service_prefix)
            if not ok:
                raise RuntimeError("示教控制器拒绝了本次录点；请检查关节状态和 ROS 日志。")
            after = self._recorded_indices(session.files.csv)
            phase = self._current_phase(session)
            if not self.mock:
                new_indices = after - before
                if new_indices != {expected_index}:
                    raise RuntimeError(
                        "录点服务返回后 CSV 的 waypoint index 不连续："
                        f"预期 {expected_index}，实际 {sorted(new_indices)}。"
                    )
                if not self._csv_has_sample(
                    session.files.csv,
                    expected_index,
                    session.arm,
                    str(phase["phase"]),
                ):
                    raise RuntimeError(
                        "CSV 新增 waypoint 缺少当前机械臂或 phase 标记；"
                        "拒绝把它计入示教会话。"
                    )
            session.message = (
                f"已为 phase {phase['phase']} 记录第 "
                f"{self._current_phase_count(session)} 个示教点。"
            )
            self._persist()
            return self._payload(session)

    def finish(self, args: dict[str, Any] | None = None) -> dict[str, Any]:
        """Finish the current phase; apply the Skill after the last phase."""

        del args
        with self._lock:
            self._reload_state()
            session = self._require_session("teaching")
            count = self._current_phase_count(session)
            if count <= 0:
                raise RuntimeError("当前 phase 还没有示教点，不能结束。")
            if not self.mock:
                self._set_phase(session.service_prefix, None, active=False)

            phase = self._current_phase(session)
            start_index = int(session.phase_start_index or 0)
            phase.update(
                {
                    "start_index": start_index,
                    "end_index": start_index + count - 1,
                    "waypoint_count": count,
                    "status": "complete",
                }
            )
            session.phase_start_index = None
            if session.phase_index + 1 < len(session.phases):
                session.phase_index += 1
                session.status = "ready"
                next_phase = self._current_phase(session)["phase"]
                session.message = (
                    f"phase {phase['phase']} 已结束，共 {count} 个示教点。"
                    f"再次点击“开始示教”将进入下一个 phase：{next_phase}。"
                )
            else:
                self._complete(session)
            self._persist()
            return self._payload(session)

    def status(self, args: dict[str, Any] | None = None) -> dict[str, Any]:
        del args
        with self._lock:
            self._reload_state()
            if self._session is None:
                return self._idle_payload()
            return self._payload(self._session)

    def finish_active(self) -> dict[str, Any] | None:
        """Cancel an unfinished Skill session when leaving TEACH mode."""

        with self._lock:
            self._reload_state()
            session = self._session
            if session is None or session.status not in {"ready", "teaching"}:
                return None
            if session.status == "teaching" and not self.mock:
                try:
                    self._set_phase(session.service_prefix, None, active=False)
                except RuntimeError:
                    # The system manager may already have stopped the ROS node.
                    pass
            session.status = "cancelled"
            session.completed_at = time.time()
            session.message = "已退出示教模式；未完成的 Skill 示教没有应用。"
            self._persist()
            return self._payload(session)

    def _new_session(self, args: dict[str, Any]) -> TeachSession:
        namespace = self._namespace(args)
        files = teach_wizard._teach_files(namespace)
        annotation = (
            self._mock_annotation(namespace, files)
            if self.mock
            else load_config_file(files.annotation)
        )
        if not annotation:
            raise RuntimeError("尚未生成示教标注；请先完成“识别位姿”。")
        if not self.mock:
            self._mode_guard()
            teach_wizard._load_and_validate_record_annotation(namespace, files)

        arm = str(namespace.arm or "").strip()
        if arm not in {"left", "right"}:
            raise ValueError("必须明确选择左臂或右臂。")
        phases = self._phases(namespace, files)
        if not phases:
            raise ValueError("当前 Skill 没有登记可示教 phase。")
        if files.csv.exists() and files.csv.stat().st_size > 0:
            raise RuntimeError(
                f"示教轨迹已存在: {files.csv}；请填写新的“示教版本”。"
            )
        files.csv.parent.mkdir(parents=True, exist_ok=True)
        if files.csv.exists():
            files.csv.unlink()
        if not self.mock:
            self._configure_teach(namespace.service_prefix, files.csv, arm)
        return TeachSession(
            session_id=uuid.uuid4().hex,
            object_name=files.object_name,
            skill=files.skill,
            variant=files.variant,
            arm=arm,
            service_prefix=namespace.service_prefix,
            files=files,
            phases=[dict(phase, status="pending") for phase in phases],
            started_at=time.time(),
        )

    def _complete(self, session: TeachSession) -> None:
        waypoints = self._annotation_waypoints(session)
        try:
            teach_wizard._verify_recorded_csv_rows(session.files.csv, waypoints)
            missing_arm = [
                int(waypoint["index"])
                for waypoint in waypoints
                if not self._csv_has_arm(
                    session.files.csv, int(waypoint["index"]), session.arm
                )
            ]
            if missing_arm:
                raise RuntimeError(
                    f"示教轨迹缺少 {session.arm} 臂数据: {missing_arm}"
                )
            teach_wizard._write_waypoints(
                session.files.annotation,
                waypoints=waypoints,
                arm=session.arm,
            )
            result = (
                {
                    "ok": True,
                    "message": "mock Skill 示教已应用。",
                    "profile": "mock://usage_profile.yaml",
                    "patch": "mock://patch.yaml",
                    "validation": {"ok": True},
                }
                if self.mock
                else self._apply_teach(self._namespace_for_session(session))
            )
            if result.get("ok") is not True:
                raise RuntimeError(str(result.get("message") or "示教轨迹应用失败。"))
        except (OSError, ValueError, RuntimeError) as exc:
            session.status = "error"
            session.completed_at = time.time()
            session.message = f"Skill 示教校验或应用失败：{exc}"
            session.result = {}
            return

        session.status = "complete"
        session.completed_at = time.time()
        session.message = (
            f"Skill {session.skill} 的全部 phase 示教完成，"
            "机械臂与夹爪数据已应用。"
        )
        session.result = dict(result)

    def _payload(self, session: TeachSession) -> dict[str, Any]:
        current = (
            self._current_phase(session)
            if session.status in {"ready", "teaching"}
            else None
        )
        completed_phases = sum(
            phase.get("status") == "complete" for phase in session.phases
        )
        payload = {
            "ok": session.status != "error",
            "session_id": session.session_id,
            "status": session.status,
            "message": session.message,
            "object": session.object_name,
            "skill": session.skill,
            "variant": session.variant,
            "arm": session.arm,
            "captured_count": len(self._recorded_indices(session.files.csv)),
            "current_phase_waypoint_count": (
                self._current_phase_count(session)
                if session.status == "teaching"
                else 0
            ),
            "phase_index": session.phase_index if current else None,
            "phase_number": session.phase_index + 1 if current else None,
            "phase_count": len(session.phases),
            "completed_phase_count": completed_phases,
            "current_phase": str(current["phase"]) if current else None,
            "phases": [dict(item) for item in session.phases],
            "can_start": session.status
            in {"ready", "complete", "cancelled", "error"},
            "can_record": session.status == "teaching",
            "can_finish": (
                session.status == "teaching"
                and self._current_phase_count(session) > 0
            ),
            "arm_and_gripper_timeline": True,
            "csv": str(session.files.csv),
            "annotation": str(session.files.annotation),
            "started_at": session.started_at,
            "completed_at": session.completed_at,
        }
        payload.update(
            {
                key: value
                for key, value in session.result.items()
                if key not in {"ok", "message"}
            }
        )
        return payload

    @staticmethod
    def _idle_payload() -> dict[str, Any]:
        return {
            "ok": True,
            "status": "idle",
            "message": "尚未开始 Skill 示教。",
            "captured_count": 0,
            "phase_count": 0,
            "completed_phase_count": 0,
            "can_start": True,
            "can_record": False,
            "can_finish": False,
        }

    def _require_session(self, expected_status: str) -> TeachSession:
        if self._session is None or self._session.status != expected_status:
            if expected_status == "teaching":
                raise RuntimeError("当前没有正在示教的 phase。")
            raise RuntimeError("示教会话状态不正确。")
        return self._session

    @staticmethod
    def _current_phase(session: TeachSession) -> dict[str, Any]:
        if not 0 <= session.phase_index < len(session.phases):
            raise RuntimeError("示教 phase 索引越界。")
        return session.phases[session.phase_index]

    def _current_phase_count(self, session: TeachSession) -> int:
        if session.phase_start_index is None:
            return 0
        phase = str(self._current_phase(session)["phase"])
        return sum(
            index >= session.phase_start_index
            for index in self._recorded_phase_indices(
                session.files.csv,
                phase=phase,
                arm=session.arm,
            )
        )

    @staticmethod
    def _recorded_indices(path: Path) -> set[int]:
        return teach_wizard._recorded_csv_indices(path)

    @classmethod
    def _next_index(cls, path: Path) -> int:
        indices = cls._recorded_indices(path)
        return max(indices, default=-1) + 1

    @staticmethod
    def _csv_has_arm(path: Path, index: int, arm: str) -> bool:
        if not path.exists() or path.stat().st_size == 0:
            return False
        with path.open(newline="", encoding="utf-8") as stream:
            return any(
                str(row.get("index") or "").strip() == str(index)
                and str(row.get("arm") or "").strip() == arm
                for row in csv.DictReader(stream)
            )

    @staticmethod
    def _csv_has_sample(path: Path, index: int, arm: str, phase: str) -> bool:
        if not path.exists() or path.stat().st_size == 0:
            return False
        with path.open(newline="", encoding="utf-8") as stream:
            return any(
                str(row.get("index") or "").strip() == str(index)
                and str(row.get("arm") or "").strip() == arm
                and str(row.get("phase") or "").strip() == phase
                for row in csv.DictReader(stream)
            )

    @staticmethod
    def _recorded_phase_indices(
        path: Path,
        *,
        phase: str,
        arm: str,
    ) -> set[int]:
        if not path.exists() or path.stat().st_size == 0:
            return set()
        indices: set[int] = set()
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if str(row.get("phase") or "").strip() != phase:
                    continue
                if str(row.get("arm") or "").strip() != arm:
                    continue
                try:
                    indices.add(int(str(row.get("index") or "").strip()))
                except ValueError:
                    continue
        return indices

    @staticmethod
    def _annotation_waypoints(session: TeachSession) -> list[dict[str, Any]]:
        waypoints: list[dict[str, Any]] = []
        for phase in session.phases:
            start = phase.get("start_index")
            end = phase.get("end_index")
            if not isinstance(start, int) or not isinstance(end, int):
                continue
            for index in range(start, end + 1):
                waypoint = {
                    "index": index,
                    "phase": str(phase["phase"]),
                    "arm": session.arm,
                }
                if phase.get("reference_object"):
                    waypoint["reference_object"] = str(phase["reference_object"])
                waypoints.append(waypoint)
        return waypoints

    @staticmethod
    def _require_same_target(args: dict[str, Any], session: TeachSession) -> None:
        expected = {
            "object": session.object_name,
            "skill": session.skill,
            "variant": session.variant or "",
            "arm": session.arm,
        }
        mismatched = [
            key
            for key, value in expected.items()
            if str(args.get(key) or "").strip()
            and str(args.get(key) or "").strip() != value
        ]
        if mismatched:
            raise RuntimeError(
                "当前 Skill 示教尚未完成，不能更换：" + ", ".join(mismatched)
            )

    @staticmethod
    def _namespace(args: dict[str, Any]) -> argparse.Namespace:
        raw_phases = args.get("phases") or args.get("phase") or []
        phases = [raw_phases] if isinstance(raw_phases, str) else list(raw_phases)
        return argparse.Namespace(
            object=str(args.get("object") or "").strip(),
            skill=str(args.get("skill") or "").strip(),
            variant=str(args.get("variant") or "").strip() or None,
            data_dir=str(args.get("dataDir") or args.get("data_dir") or "").strip()
            or None,
            csv=None,
            annotation=None,
            patch_output=None,
            image_output=None,
            arm=str(args.get("arm") or "").strip() or None,
            phase=phases,
            service_prefix=str(
                args.get("servicePrefix")
                or args.get("service_prefix")
                or "/openarm_drag_teach"
            ).rstrip("/"),
            profile=str(args.get("profile") or "").strip() or None,
            patch_only=False,
            skip_validate=False,
            format="yaml",
            json=True,
        )

    @classmethod
    def _namespace_for_session(cls, session: TeachSession) -> argparse.Namespace:
        return cls._namespace(
            {
                "object": session.object_name,
                "skill": session.skill,
                "variant": session.variant,
                "arm": session.arm,
                "dataDir": str(session.files.data_dir),
            }
        )

    @staticmethod
    def _phases(
        namespace: argparse.Namespace,
        files: teach_wizard.TeachFiles,
    ) -> list[dict[str, Any]]:
        if namespace.phase:
            return [teach_wizard._parse_phase_spec(item) for item in namespace.phase]
        return teach_wizard._resolve_record_phases(namespace, files.annotation)

    @staticmethod
    def _mock_annotation(
        namespace: argparse.Namespace,
        files: teach_wizard.TeachFiles,
    ) -> dict[str, Any]:
        files.annotation.parent.mkdir(parents=True, exist_ok=True)
        annotation = {
            "object": namespace.object,
            "skill": namespace.skill,
            "arm": namespace.arm or "right",
            "object_mobility": "movable",
            "object_pose_source": "teach_mat_apriltag",
            "object_pose_at_teach": {
                "frame_id": "openarm_body_link0",
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": 0.0,
            },
        }
        files.annotation.write_text(
            teach_wizard.dump_config(annotation, fmt="yaml"), encoding="utf-8"
        )
        return annotation

    @classmethod
    def _append_mock_sample(cls, session: TeachSession) -> None:
        index = cls._next_index(session.files.csv)
        phase = cls._current_phase(session)
        path = session.files.csv
        path.parent.mkdir(parents=True, exist_ok=True)
        header = [
            "session_id",
            "index",
            "phase",
            "arm",
            "base_frame",
            "tip_frame",
            "x",
            "y",
            "z",
            "qx",
            "qy",
            "qz",
            "qw",
            "joint8",
        ]
        write_header = not path.exists() or path.stat().st_size == 0
        with path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=header)
            if write_header:
                writer.writeheader()
            writer.writerow(
                {
                    "session_id": session.session_id,
                    "index": index,
                    "phase": phase["phase"],
                    "arm": session.arm,
                    "base_frame": "openarm_body_link0",
                    "tip_frame": f"openarm_{session.arm}_hand_tcp",
                    "x": 0.4 + index * 0.01,
                    "y": 0.0,
                    "z": 0.2,
                    "qx": 0.0,
                    "qy": 0.0,
                    "qz": 0.0,
                    "qw": 1.0,
                    "joint8": 0.02 + index * 0.001,
                }
            )

    @staticmethod
    def _record_via_service(service_prefix: str) -> bool:
        return teach_wizard._call_service(
            service_prefix,
            "record",
            check_success=True,
            echo=False,
        )

    def _persist(self) -> None:
        if self._state_path is None or self._session is None:
            return
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._state_path.with_suffix(self._state_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self._session_dict(self._session), ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self._state_path)

    def _reload_state(self) -> None:
        if self._state_path is None or not self._state_path.exists():
            return
        loaded = self._load_state()
        if loaded is not None:
            self._session = loaded

    def _load_state(self) -> TeachSession | None:
        if self._state_path is None or not self._state_path.exists():
            return None
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
            files_raw = raw["files"]
            files = teach_wizard.TeachFiles(
                object_name=str(files_raw["object_name"]),
                skill=str(files_raw["skill"]),
                variant=files_raw.get("variant"),
                data_dir=Path(files_raw["data_dir"]),
                teach_dir=Path(files_raw["teach_dir"]),
                csv=Path(files_raw["csv"]),
                annotation=Path(files_raw["annotation"]),
                patch=Path(files_raw["patch"]),
                image=Path(files_raw["image"]),
                camera_info=Path(files_raw["camera_info"]),
            )
            return TeachSession(
                session_id=str(raw["session_id"]),
                object_name=str(raw["object_name"]),
                skill=str(raw["skill"]),
                variant=raw.get("variant"),
                arm=str(raw["arm"]),
                service_prefix=str(raw["service_prefix"]),
                files=files,
                phases=[dict(item) for item in raw["phases"]],
                phase_index=int(raw.get("phase_index", 0)),
                phase_start_index=raw.get("phase_start_index"),
                status=str(raw.get("status", "cancelled")),
                started_at=float(raw.get("started_at", 0.0)),
                completed_at=raw.get("completed_at"),
                message=str(raw.get("message", "")),
                result=dict(raw.get("result") or {}),
            )
        except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError):
            return None

    @staticmethod
    def _session_dict(session: TeachSession) -> dict[str, Any]:
        files = session.files
        return {
            "schema_version": 1,
            "session_id": session.session_id,
            "object_name": session.object_name,
            "skill": session.skill,
            "variant": session.variant,
            "arm": session.arm,
            "service_prefix": session.service_prefix,
            "files": {
                "object_name": files.object_name,
                "skill": files.skill,
                "variant": files.variant,
                "data_dir": str(files.data_dir),
                "teach_dir": str(files.teach_dir),
                "csv": str(files.csv),
                "annotation": str(files.annotation),
                "patch": str(files.patch),
                "image": str(files.image),
                "camera_info": str(files.camera_info),
            },
            "phases": session.phases,
            "phase_index": session.phase_index,
            "phase_start_index": session.phase_start_index,
            "status": session.status,
            "started_at": session.started_at,
            "completed_at": session.completed_at,
            "message": session.message,
            "result": session.result,
        }
