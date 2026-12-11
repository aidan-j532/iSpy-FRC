import json
import logging
import ntcore
import dataclasses
import wpiutil.wpistruct
from wpimath.geometry import Pose2d, Rotation2d
from iSpy import units as unit_packs
from iSpy.plugins.bases import UtilityBase, TransformProvider
from iSpy.vision.transforms import transform_2d

@wpiutil.wpistruct.make_wpistruct(name="Object")
@dataclasses.dataclass
class ObjectStruct:
    x: float
    y: float
    z: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0

DEFAULT_PUBLISH = [
    {"name": "fps", "data_type": "number", "source": "fps", "nt_topic": "fps"},
    {
        "name": "num_detections",
        "data_type": "number",
        "source": "detection_count",
        "nt_topic": "num_detections",
    },
    {
        "name": "camera_lag",
        "data_type": "number",
        "source": "camera_lag_s",
        "nt_topic": "camera_lag",
    },
    {
        "name": "vision_data",
        "data_type": "json",
        "source": "detections",
        "nt_topic": "vision_data",
    },
    {
        "name": "selected_target",
        "data_type": "json",
        "source": "addon_data.selected_target",
        "nt_topic": "selected_target",
    },
]

class NetworkTableHandler(UtilityBase, TransformProvider):
    plugin_name = "FRC/network_table_handler"
    disabled_in_replay = True

    @classmethod
    def get_breakdown_parts(cls) -> dict:
        return {
            "FRC/network_table_handler": ("NetworkTables", "#2a9d8f"),
            "FRC/network_table_handler_pose": ("Robot pose", "#2a9d8f"),
        }

    @classmethod
    def config_schema(cls) -> dict:
        return {
            "network_tables_ip": {
                "type": "text",
                "label": "Robot IP",
                "hint": "IP address of the robot's NetworkTables server "
                "(usually the roboRIO).",
                "default": "10.0.0.2",
            },
            "publish": {
                "type": "list",
                "label": "Publish to NetworkTables",
                "hint": "Data entries published every tick. Sources are "
                "frame_data keys (fps, detection_count, camera_lag_s, "
                "detections) plus utility outputs as "
                "addon_data.<output_key>. Type 'auto' detects bool / "
                "number / string from the value; dicts and lists are "
                "published as a JSON string.",
                "default": DEFAULT_PUBLISH,
                "fields": {
                    "name": {
                        "type": "text",
                        "label": "Name",
                    },
                    "data_type": {
                        "type": "select",
                        "label": "Type",
                        "options": [
                            "auto",
                            "number",
                            "boolean",
                            "string",
                            "json",
                            "struct[]",
                        ],
                        "default": "auto",
                    },
                    "source": {
                        "type": "select",
                        "options_source": "publish_sources",
                        "label": "Source",
                    },
                    "nt_topic": {
                        "type": "text",
                        "label": "NT Topic",
                    },
                },
            },
        }

    def __init__(self, context: dict):
        super().__init__(context)
        self.logger = logging.getLogger(__name__)

        ip = self.config.get("network_tables_ip", "10.0.0.2")
        self.inst = ntcore.NetworkTableInstance.getDefault()
        self.inst.setServer(ip)
        self.inst.startClient4("iSpy")
        self._conn_state = None
        self.logger.info(
            "NetworkTables client started (server %s) - connecting in the background.",
            ip,
        )

        self._subscribers: dict = {}
        self._tables: dict = {}
        self._viewer = self.context.get("viewer3d")

    def isConnected(self) -> bool:
        return self.inst.isConnected()

    def _unit(self) -> str:
        if self.global_config is None:
            return "frc"
        try:
            return self.global_config.get("unit", "frc")
        except Exception:
            return "frc"

    def get_health(self) -> dict:
        connected = self.isConnected()
        ip = self.config.get("network_tables_ip", "10.0.0.2")
        return {
            "color": "green" if connected else "red",
            "state": "Connected" if connected else "Disconnected",
            "metrics": [
                {"label": "Robot IP", "value": str(ip)},
                {
                    "label": "Status",
                    "value": "Connected" if connected else "Disconnected",
                },
            ],
        }

    def _log_connection_state(self):
        connected = self.inst.isConnected()
        if connected and self._conn_state != "up":
            self._conn_state = "up"
            self.logger.info("NetworkTables connected.")
        elif not connected and self._conn_state != "down":
            self._conn_state = "down"
            self.logger.warning(
                "NetworkTables not connected yet - client is retrying in the "
                "background. Robot server may be off or the IP may be wrong."
            )

    def get_robot_pose(self) -> Pose2d:
        if not self.isConnected():
            return Pose2d()
        try:
            sub_key = "AdvantageKit/RealOutputs/Odometry/Robot"
            if sub_key not in self._subscribers:
                table = self._get_table("AdvantageKit/RealOutputs/Odometry")
                self._subscribers[sub_key] = table.getStructTopic(
                    "Robot", Pose2d
                ).subscribe(Pose2d())
            pose = self._subscribers[sub_key].get()
            if isinstance(pose, Pose2d):
                return Pose2d(
                    -pose.Y(),
                    pose.X(),
                    Rotation2d(-pose.rotation().radians()),
                )
            return pose
        except Exception as e:
            self.logger.error("Failed to get robot pose: %s", e)
            return Pose2d()

    def _has_trackers(self) -> bool:
        vision = self.context.get("vision_instance")
        if vision is None:
            return False
        if getattr(vision, "trackers", None):
            return True
        camera_trackers = getattr(vision, "camera_trackers", None) or {}
        return any(bool(items) for items in camera_trackers.values())

    def transform_detections(self, detections):
        # Without a tracker, detections stay robot-relative so the robot can
        # apply its own odometry. Trackers maintain fields in field space, so
        # only then are detections published in the field frame.
        if not self.isConnected() or not self._has_trackers():
            return detections
        pose = self.get_robot_pose()
        if not isinstance(pose, Pose2d):
            return detections
        tx = pose.X()
        ty = pose.Y()
        yaw = pose.rotation().radians()
        for det in (detections or []):
            if hasattr(det, "x"):
                transform_2d(det, tx, ty, 0.0, 0.0, 0.0, yaw)
        return detections

    def get_reference_pose(self):
        if not self.isConnected():
            return None
        pose = self.get_robot_pose()
        if not isinstance(pose, Pose2d):
            return None
        return {
            "x": float(pose.X()),
            "y": float(pose.Y()),
            "heading": float(pose.rotation().radians()),
        }

    def update(self, frame_data: dict):

        self._log_connection_state()
        if not self.isConnected():
            return

        publish_entries = self.config.get("publish", DEFAULT_PUBLISH)
        if not isinstance(publish_entries, list):
            publish_entries = DEFAULT_PUBLISH

        for entry in publish_entries:
            self._publish_entry(entry, frame_data)

        self.inst.flush()
        self._update_viewer_overlay(frame_data)

    def _publish_entry(self, entry: dict, frame_data: dict):
        name = entry.get("name", "")
        source = entry.get("source", "")
        nt_topic = entry.get("nt_topic", name)
        data_type = entry.get("data_type", "number")

        if not source or not nt_topic:
            return

        value = self._resolve_source(source, frame_data)
        if value is None:
            return

        try:
            if data_type == "auto":
                self._publish_auto(value, nt_topic)
            elif data_type == "json":
                self._publish_json(value, nt_topic)
            elif data_type == "struct[]":
                self._send_detections(value)
            elif data_type == "number":
                self._send_data(float(value), nt_topic, "VisionData")
            elif data_type == "boolean":
                self._send_data(bool(value), nt_topic, "VisionData")
            elif data_type == "string":
                self._send_data(str(value), nt_topic, "VisionData")
        except Exception as e:
            self.logger.error("Failed to publish '%s': %s", name, e)

    def _publish_json(self, value, nt_topic: str):
        try:
            encoded = json.dumps(self._json_value(value), default=str)
        except (TypeError, ValueError) as e:
            self.logger.warning(
                "Could not serialize JSON topic '%s': %s",
                nt_topic,
                e,
            )
            return
        self._send_data(encoded, nt_topic, "VisionData")

    def _json_value(self, value):
        if hasattr(value, "to_dict"):
            return self._json_value(value.to_dict())
        if isinstance(value, dict):
            return {key: self._json_value(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._json_value(item) for item in value]
        return value

    def _publish_auto(self, value, nt_topic: str):
        if isinstance(value, bool):
            self._send_data(bool(value), nt_topic, "VisionData")
        elif isinstance(value, (int, float)):
            self._send_data(float(value), nt_topic, "VisionData")
        elif isinstance(value, str):
            self._send_data(str(value), nt_topic, "VisionData")
        else:
            try:
                encoded = json.dumps(value, default=str)
            except (TypeError, ValueError) as e:
                self.logger.warning(
                    "Could not serialize addon output for topic '%s': %s",
                    nt_topic,
                    e,
                )
                return
            self._send_data(encoded, nt_topic, "VisionData")

    def _resolve_source(self, source: str, frame_data: dict):
        if source == "detections":
            # Detections stay in the native frame inside iSpy; NetworkTables
            # consumers get them in the active pack's published frame.
            return [
                unit_packs.published_detection(detection, self._unit())
                for detection in (frame_data.get("detections", []) or [])
            ]

        parts = source.split(".")
        obj = frame_data
        for part in parts:
            if isinstance(obj, dict):
                obj = obj.get(part)
            else:
                return None
        return obj

    def _get_table(self, table_name: str):
        if table_name not in self._tables:
            self._tables[table_name] = self.inst.getTable(table_name)
        return self._tables[table_name]

    def _send_detections(self, detections: list):
        table = self._get_table("VisionData")
        pub_key = "pub/VisionData/vision_data"
        structs = []
        for entry in detections:
            data = entry.to_dict() if hasattr(entry, "to_dict") else entry
            if not isinstance(data, dict):
                continue
            structs.append(
                ObjectStruct(
                    x=float(data.get("x", 0.0)),
                    y=float(data.get("y", 0.0)),
                    z=float(data.get("z", 0.0)),
                    roll=float(data.get("roll", 0.0)),
                    pitch=float(data.get("pitch", 0.0)),
                    yaw=float(data.get("yaw", 0.0)),
                )
            )
        if pub_key not in self._subscribers:
            self._subscribers[pub_key] = table.getStructArrayTopic(
                "vision_data", ObjectStruct
            ).publish()
        self._subscribers[pub_key].set(structs)

    def _send_data(self, value, data_name: str, table_name: str):
        table = self._get_table(table_name)
        pub_key = f"pub/{table_name}/{data_name}"
        if pub_key not in self._subscribers:
            if isinstance(value, bool):
                pub = table.getBooleanTopic(data_name).publish()
            elif isinstance(value, (int, float)):
                pub = table.getDoubleTopic(data_name).publish()
            elif isinstance(value, str):
                pub = table.getStringTopic(data_name).publish()
            else:
                return
            self._subscribers[pub_key] = pub
        self._subscribers[pub_key].set(value)

    def _send_boolean(self, value: bool, data_name: str, table_name: str):
        self._send_data(value, data_name, table_name)

    def _update_viewer_overlay(self, frame_data: dict):
        if self._viewer is None:
            return
        pose = frame_data.get("reference_pose")
        if not pose or not isinstance(pose, dict):
            return
        unit = self._unit()
        # get_robot_pose() is native; the viewer consumes published coords.
        # The pose arrives in meters, so scale after the frame conversion.
        native_x, native_y, native_z = pose["x"], pose["y"], 0.15
        pub_x, pub_y, pub_z = unit_packs.published_point_from_native(
            (native_x, native_y, native_z), unit
        )
        scale = unit_packs.meters_to_output(unit)
        x, y, z = pub_x * scale, pub_y * scale, pub_z * scale
        self._viewer.add_overlay(
            "robot",
            {
                "type": "robot",
                "x": x,
                "y": y,
                "z": z,
                "roll": 0,
                "pitch": 0,
                "yaw": unit_packs.published_heading_from_native(pose["heading"], unit),
                "color": "#4c8bf5",
                "label": "Robot",
                "data": {
                    "width": 0.76 * scale,
                    "height": 0.30 * scale,
                    "depth": 0.69 * scale,
                },
            },
        )

    def stop(self):
        pass

