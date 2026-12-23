import asyncio
from unittest.mock import AsyncMock, Mock
from xml.dom.minidom import parseString

import numpy as np
import pytest
from yarl import URL

from keystone import onvif_features as features
from keystone.aiport import AiPortService, PairedCameraState
from keystone.aiport_detector import SmartDetectTracker, SmartZone, SnapshotRingBuffer
from keystone.config import Config, load_config
from keystone.onvif_camera import OnvifCameraSupport
from keystone.onvif_events import ANALYTICS, MEDIA2, SCHEMA
from keystone.onvif_metadata import MotionCells
from keystone.onvif_metadata import OnvifDetection as Detection

CAMERA = "020000000001"
STREAM = "rtsp://192.0.2.20:8554/high"


def xml(namespace, name, body):
    return parseString(f'<r:{name} xmlns:r="{namespace}" xmlns:tt="{SCHEMA}">{body}</r:{name}>').documentElement


@pytest.mark.parametrize("analytics_config", [True, False])
async def test_capability_discovery_matches_paired_profile_and_verifies_snapshot(monkeypatch, analytics_config):
    services = {
        MEDIA2: URL("http://192.0.2.20/media2"),
        ANALYTICS: URL("http://192.0.2.20/analytics"),
    }
    sample = "".join(
        f'<tt:Object ObjectId="{i}"><tt:Appearance><tt:Shape><tt:BoundingBox left="-1" right="0" top="1" bottom="0"/></tt:Shape>'
        f'<tt:Class><tt:Type>{kind}</tt:Type></tt:Class></tt:Appearance></tt:Object>'
        for i, kind in enumerate(["Human", "Vehicle", "Animal"], 1)
    )
    analytics = '<r:Analytics token="analytics"/>' if analytics_config else ""

    async def call(endpoint, name, fields="", **kwargs):
        if name == "GetProfiles":
            return xml(MEDIA2, "GetProfilesResponse",
                       f'<r:Profiles token="high"><r:Configurations>{analytics}<r:Metadata token="metadata">'
                       '<tt:Analytics>true</tt:Analytics></r:Metadata></r:Configurations></r:Profiles>'
                       '<r:Profiles token="low"><r:Configurations/></r:Profiles>')
        if name == "GetStreamUri":
            path = "high" if ">high<" in fields else "low"
            # The camera advertises its own port, while Protect supplied a mapped port.
            return xml(MEDIA2, "GetStreamUriResponse", f"<r:Uri>rtsp://192.0.2.20:554/{path}</r:Uri>")
        if name == "GetSnapshotUri":
            assert ">high<" in fields
            return xml(MEDIA2, "GetSnapshotUriResponse", "<r:Uri>http://192.0.2.20/snapshot.jpg</r:Uri>")
        if name == "GetSupportedMetadata":
            return xml(ANALYTICS, "GetSupportedMetadataResponse",
                       f'<r:AnalyticsModule><r:SampleFrame>{sample}<tt:Extension>'
                       '<tt:MotionInCells Columns="4" Rows="2" Cells="AAA="/></tt:Extension>'
                       '<tt:ImageRef>http://192.0.2.20/image</tt:ImageRef></r:SampleFrame></r:AnalyticsModule>')
        raise AssertionError(name)
    monkeypatch.setattr(features, "discover_services", AsyncMock(return_value=services))
    monkeypatch.setattr(features, "_Client", Mock(return_value=Mock(call=AsyncMock(side_effect=call))))
    caps = await features.discover_onvif_capabilities(STREAM, CAMERA)
    assert caps.object_types == ({"person", "vehicle", "animal"} if analytics_config else set())
    assert caps.profile.token == "high"
    assert caps.snapshot_uri == URL("http://192.0.2.20/snapshot.jpg")
    assert caps.feature_map["smart_detection"] is analytics_config
    assert caps.feature_map["motion_cells"]
    assert caps.feature_map["snapshots"]


async def test_automatic_feature_selection_and_fallback(tmp_path, monkeypatch):
    cfg = Config(state_dir=tmp_path)
    cfg.aiport.camera_motion_events = "auto"
    cfg.aiport.ordinary_motion_events = "auto"
    cfg.aiport.use_camera_onvif_capabilities = True
    cfg.aiport.use_camera_features = {k: "auto" for k in (
        "smart_detection", "motion_cells", "detection_images", "snapshots",
    )}
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=Mock())
    profile = features.OnvifProfile(MEDIA2, URL("http://192.0.2.20/media2"), "high", "analytics", True)
    caps = features.OnvifCapabilities(
        profile=profile, object_types=frozenset({"person", "vehicle", "animal"}),
        motion_cells=True, image_refs=True,
        snapshot_uri=URL("http://192.0.2.20/snapshot.jpg"),
    )
    discover = AsyncMock(return_value=caps)
    monkeypatch.setattr("keystone.onvif_camera.discover_onvif_capabilities", discover)
    cam = PairedCameraState(device_id=CAMERA, stream_url=STREAM)
    await cam.onvif.select(svc, cam, onvif=True)
    assert cam.onvif.inference_active
    assert cam.onvif.capabilities == caps
    # A camera unable to cover the requested classes uses the native detector.
    discover.return_value = features.OnvifCapabilities(profile=profile, object_types=frozenset({"vehicle"}), motion_cells=True)
    incomplete = PairedCameraState(device_id=CAMERA, stream_url=STREAM)
    await incomplete.onvif.select(svc, incomplete, onvif=True)
    assert not incomplete.onvif.inference_active

    assert incomplete.onvif.uses_motion_cells(cfg.aiport)
    # An off preference takes precedence even when the camera is capable.
    cfg.aiport.use_camera_features = {name: "off" for name in cfg.aiport.use_camera_features}
    disabled = PairedCameraState(device_id=CAMERA, stream_url=STREAM)
    await disabled.onvif.select(svc, disabled, onvif=True)
    assert not disabled.onvif.inference_active
    assert not disabled.onvif.uses_motion_cells(cfg.aiport)
    cfg.aiport.use_camera_onvif_capabilities = False
    cfg.aiport.use_camera_features = {"smart_detection": "auto"}
    discover.reset_mock()
    await disabled.onvif.select(svc, disabled, onvif=True)
    discover.assert_not_awaited()
    assert disabled.onvif.capabilities is None and not disabled.onvif.inference_active
    cfg.aiport.use_camera_onvif_capabilities = True
    cfg.aiport.use_camera_features = {}
    discover.return_value = caps
    await disabled.onvif.select(svc, disabled, onvif=True)
    assert disabled.onvif.inference_active


@pytest.mark.parametrize("motion_cells", [False, True])
async def test_automatic_metadata_transport_failure_selects_local_detector(tmp_path, monkeypatch, motion_cells):
    from keystone.onvif_metadata import MotionCellFeed

    cfg = Config(state_dir=tmp_path)
    cfg.aiport.use_camera_onvif_capabilities = True
    cfg.aiport.ordinary_motion_events = "auto"
    cfg.aiport.camera_motion_events = "auto"
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=Mock())
    profile = features.OnvifProfile(MEDIA2, URL("http://192.0.2.20/media2"), "high", "analytics", True)
    cam = PairedCameraState(
        device_id=CAMERA, stream_url=STREAM, onvif=OnvifCameraSupport(enabled=True, inference_active=True,
                                 capabilities=features.OnvifCapabilities(profile=profile, motion_cells=motion_cells)),
    )
    svc._cameras[CAMERA] = cam
    monkeypatch.setattr("keystone.onvif_camera.OnvifCameraSupport._analyze_metadata", AsyncMock(return_value=True))
    reader = AsyncMock()
    monkeypatch.setattr(MotionCellFeed, "read", reader)

    async def local(camera):
        assert (camera.onvif.motion_feed is not None) is motion_cells
        await asyncio.sleep(0)

    analyzer = AsyncMock(side_effect=local)
    monkeypatch.setattr(svc, "_analyze_camera_loop", analyzer)
    await svc._run_camera_analyzer(cam)
    assert not cam.onvif.inference_active
    if motion_cells:
        analyzer.assert_awaited_once_with(cam)
        reader.assert_awaited_once_with(svc, cam)
    else:
        analyzer.assert_awaited_once_with(cam)
        reader.assert_not_awaited()


@pytest.mark.parametrize("motion_cells", [False, True])
async def test_metadata_transport_recovery_promotes_camera_objects(tmp_path, monkeypatch, motion_cells):
    cfg = Config(state_dir=tmp_path)
    cfg.aiport.use_camera_onvif_capabilities = True
    cfg.aiport.ordinary_motion_events = "auto"
    cfg.aiport.camera_motion_events = "auto"
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=Mock())
    profile = features.OnvifProfile(MEDIA2, URL("http://192.0.2.20/media2"), "high", "analytics", True)
    cam = PairedCameraState(
        device_id=CAMERA, stream_url=STREAM, onvif=OnvifCameraSupport(enabled=True, inference_active=True, capabilities=features.OnvifCapabilities(
            profile=profile, object_types=frozenset({"person", "vehicle", "animal"}),
            motion_cells=motion_cells,
        )),
    )
    svc._cameras[CAMERA] = cam
    local_started = asyncio.Event()
    local_stopped = asyncio.Event()
    source_closed = asyncio.Event()
    grid = MotionCells(np.array([[True]]))
    relay = Mock()
    relay.restarts = 1
    cam.relay = relay
    motion_report = (relay, 1, [(1000, 500, None, grid)])
    objects = (relay, 1, [(1250, 750, [], None)])
    subsequent = (relay, 1, [(1500, 1000, [], None)])

    async def aligned(service, camera, *, motion_only=False):
        assert not motion_only
        await local_started.wait()
        try:
            yield motion_report
            assert not cam.onvif.inference_active
            assert not local_stopped.is_set()
            yield objects
            yield subsequent
        finally:
            source_closed.set()

    async def local(camera, **kwargs):
        assert (camera.onvif.motion_feed is not None) is motion_cells
        local_started.set()
        try:
            await asyncio.Future()
        finally:
            local_stopped.set()

    async def analyze(self, service, camera, emit, *, recovered=None):
        if recovered is None:
            return True
        assert local_stopped.is_set() and cam.onvif.inference_active
        source, first = recovered
        assert first == objects
        assert await anext(source) == subsequent
        return False

    monkeypatch.setattr("keystone.onvif_metadata.aligned_metadata_frames", aligned)
    monkeypatch.setattr("keystone.onvif_camera.OnvifCameraSupport._analyze_metadata", analyze)
    monkeypatch.setattr(svc, "_analyze_camera_loop", local)
    await asyncio.wait_for(svc._run_camera_analyzer(cam), timeout=2)
    assert cam.onvif.inference_active
    assert source_closed.is_set()


def test_grid_transformation_locates_cells_in_the_correct_polygon():
    left = SmartZone(zone_id=1, polygon=[(0, 0), (500, 0), (500, 1000), (0, 1000)], object_types=None)
    right = SmartZone(zone_id=2, polygon=[(500, 0), (1000, 0), (1000, 1000), (500, 1000)], object_types=None)
    grid = MotionCells(np.array([[True, False], [False, False]]), (.5, -1, .25, .5))
    assert grid.zones((left, right), []) == (2,)
    assert grid.zones((left, right), [right]) == ()


def test_feature_modes_validate(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("aiport:\n  use_camera_onvif_capabilities: true\n  use_camera_features:\n    motion_cells: auto\n    snapshots: false\n")
    config = load_config(path)
    assert config.aiport.camera_feature("motion_cells")
    assert not config.aiport.camera_feature("snapshots")
    assert config.aiport.camera_feature("smart_detection")
    assert not Config(state_dir=tmp_path).aiport.camera_feature("smart_detection")
    path.write_text("aiport:\n  use_camera_onvif_capabilities: invalid\n")
    with pytest.raises(ValueError, match="must be boolean"):
        load_config(path)
    path.write_text("aiport:\n  use_camera_features:\n    motion_cells: force\n")
    with pytest.raises(ValueError, match="auto or off"):
        load_config(path)


@pytest.mark.parametrize("supported", [True, False])
async def test_sync_protect_object_rules(monkeypatch, supported):
    profile = features.OnvifProfile(MEDIA2, URL("http://192.0.2.20/media2"), "high", "analytics", True)
    caps = features.OnvifCapabilities(
        services={ANALYTICS: URL("http://192.0.2.20/analytics")},
        profile=profile, object_types=frozenset({"person", "vehicle", "animal"}),
    )
    description = (
        '<tt:RuleDescription Name="tt:ObjectDetection"><tt:Parameters>'
        '<tt:SimpleItemDescription Name="ClassFilter"/><tt:SimpleItemDescription Name="ConfidenceLevel"/>'
        '<tt:ElementItemDescription Name="Field"/></tt:Parameters></tt:RuleDescription>'
        if supported else '<tt:RuleDescription Name="tt:MotionRegionDetector"/>'
    )
    requests = {}

    async def call(endpoint, name, fields="", **kwargs):
        requests[name] = fields
        assert endpoint.url == caps.services[ANALYTICS]
        assert "<rpc:ConfigurationToken>analytics</rpc:ConfigurationToken>" in fields
        if name == "GetSupportedRules":
            return xml(ANALYTICS, "GetSupportedRulesResponse", f"<r:SupportedRules>{description}</r:SupportedRules>")
        if name == "GetRules":
            return xml(ANALYTICS, "GetRulesResponse", (
                '<r:Rule Name="keystone-object-1" Type="tt:ObjectDetection"/>'
                '<r:Rule Name="keystone-object-2" Type="tt:ObjectDetection"/>'
                '<r:Rule Name="external" Type="tt:ObjectDetection"/>'
                '<r:Rule Name="motion" Type="tt:MotionRegionDetector"/>'
            ))
        return xml(ANALYTICS, name + "Response", "")

    monkeypatch.setattr(features, "_Client", Mock(return_value=Mock(call=AsyncMock(side_effect=call))))
    zones = [
        SmartZone(1, [(0, 0), (1000, 0), (1000, 1000)], {"vehicle", "person"}, sensitivity=50),
        SmartZone(3, [(100, 100), (900, 100), (900, 900)], {"vehicle"}, sensitivity=70),
    ]
    assert await features.sync_onvif_object_rules(STREAM, caps, zones, {"vehicle"}) is supported
    if not supported:
        assert set(requests) == {"GetSupportedRules"}
        return
    assert 'Name="keystone-object-1" Type="tt:ObjectDetection"' in requests["ModifyRules"]
    assert 'Name="ConfidenceLevel" Value="0.55"' in requests["ModifyRules"]
    assert 'Name="ClassFilter" Value="Vehicle"' in requests["ModifyRules"]
    assert '<tt:Point x="-1" y="1"/>' in requests["ModifyRules"]
    assert 'Name="keystone-object-3" Type="tt:ObjectDetection"' in requests["CreateRules"]
    assert 'Name="ConfidenceLevel" Value="0.37"' in requests["CreateRules"]
    assert requests["DeleteRules"].endswith("<rpc:RuleName>keystone-object-2</rpc:RuleName>")
    assert "external" not in requests["DeleteRules"]
    assert "motion" not in requests["DeleteRules"]

    requests.clear()
    zones[1].sensitivity = None
    assert not await features.sync_onvif_object_rules(STREAM, caps, zones, {"vehicle"})
    assert set(requests) == {"GetSupportedRules", "GetRules", "DeleteRules"}
    assert "<rpc:RuleName>keystone-object-1</rpc:RuleName>" in requests["DeleteRules"]
    assert "<rpc:RuleName>keystone-object-2</rpc:RuleName>" in requests["DeleteRules"]


async def test_protect_sensitivity_is_synchronized_on_settings_and_metadata_connection(tmp_path, monkeypatch):
    cfg = Config(state_dir=tmp_path)
    cfg.aiport.use_camera_onvif_capabilities = True
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=Mock())
    profile = features.OnvifProfile(MEDIA2, URL("http://192.0.2.20/media2"), "high", "analytics", True)
    caps = features.OnvifCapabilities(
        profile=profile, object_types=frozenset({"person", "vehicle", "animal"}),
    )
    cam = PairedCameraState(device_id=CAMERA, stream_url=STREAM, onvif=OnvifCameraSupport(enabled=True, capabilities=caps, inference_active=True))
    svc._cameras[CAMERA] = cam
    sync = AsyncMock(return_value=True)
    monkeypatch.setattr("keystone.onvif_camera.sync_onvif_object_rules", sync)
    await svc._dispatch_rpc("ChangeSmartDetectSettings", {
        "deviceID": CAMERA, "objectTypes": ["vehicle"],
        "zones": {"1": {"coord": [0, 0, 1000, 0, 1000, 1000], "sensitivity": 70}},
    })
    assert cam.zones[0].sensitivity == 70
    assert cam.onvif.confidence_threshold(svc, cam) is None
    sync.assert_awaited_once_with(STREAM, caps, cam.zones, {"vehicle"})
    from keystone.onvif_metadata import aligned_metadata_frames

    async def disconnected_metadata(*args):
        yield None

    monkeypatch.setattr("keystone.onvif_metadata.metadata_frames", disconnected_metadata)
    assert [batch async for batch in aligned_metadata_frames(svc, cam)] == [None]
    assert sync.await_count == 2
    ensure = Mock()
    monkeypatch.setattr(svc, "_ensure_analyzer", ensure)
    await svc._dispatch_rpc("ChangeSmartDetectSettings", {"deviceID": CAMERA, "objectTypes": []})
    assert not cam.onvif.inference_active
    sync.assert_awaited_with(STREAM, caps, cam.zones, set())
    await svc._dispatch_rpc("ChangeSmartDetectSettings", {"deviceID": CAMERA, "objectTypes": ["vehicle"]})
    assert cam.onvif.inference_active
    sync.assert_awaited_with(STREAM, caps, cam.zones, {"vehicle"})
    assert ensure.call_count == 2

    sync.return_value = False
    await svc._dispatch_rpc("ChangeSmartDetectSettings", {
        "deviceID": CAMERA, "zones": {"1": {"coord": [0, 0, 1000, 0, 1000, 1000]}},
    })
    assert cam.onvif.inference_active
    assert cam.onvif.confidence_threshold(svc, cam) == cfg.aiport.confidence_threshold
    assert ensure.call_count == 2


@pytest.mark.parametrize("delegated", [True, False])
def test_camera_metadata_confidence_uses_protect_zones_when_not_delegated(delegated):
    polygon = [(0, 0), (1000, 0), (1000, 1000), (0, 1000)]
    tracker = SmartDetectTracker(
        "CAM", SnapshotRingBuffer(), allowed_types={"vehicle"},
        zones=[SmartZone(1, polygon, sensitivity=70), SmartZone(2, polygon)],
    )
    support = OnvifCameraSupport()
    threshold = None if delegated else 0.55
    det = Detection("vehicle", 0.4, (200, 200, 100, 100), (0.2, 0.2, 0.3, 0.3), source_object_id=1)
    support.object_reports(tracker, [det], wall_ms=1000, stream_ms=1000, confidence_threshold=threshold)
    assert list(support.objects.values())[0].zones == ([1, 2] if delegated else [1])
    weak = Detection("vehicle", 0.3, (600, 600, 100, 100), (0.6, 0.6, 0.7, 0.7), source_object_id=2)
    support.object_reports(tracker, [weak], wall_ms=2000, stream_ms=2000, confidence_threshold=threshold)
    assert any(track.tracker_id == 2 for track in support.objects.values()) is delegated


async def test_camera_snapshot_is_selected_independently_of_object_inference(tmp_path, monkeypatch):
    cfg = Config(state_dir=tmp_path)
    cfg.aiport.use_camera_onvif_capabilities = True
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=Mock())
    caps = features.OnvifCapabilities(snapshot_uri=URL("http://192.0.2.20/snapshot.jpg"))
    cam = PairedCameraState(device_id=CAMERA, stream_url=STREAM, onvif=OnvifCameraSupport(enabled=True, capabilities=caps))
    snapshot = AsyncMock(return_value=b"camera-jpeg")
    monkeypatch.setattr("keystone.onvif_camera.MetadataImages", Mock(return_value=Mock(snapshot=snapshot)))
    assert not cam.onvif.inference_active
    assert await svc._capture_source_snapshot(cam) == b"camera-jpeg"
    snapshot.assert_awaited_once_with()


async def test_native_motion_region_rule_sync_uses_standard_polygon(monkeypatch):
    profile = features.OnvifProfile(MEDIA2, URL("http://192.0.2.20/media2"), "high", "analytics", True)
    caps = features.OnvifCapabilities(services={ANALYTICS: URL("http://192.0.2.20/analytics")}, profile=profile)
    requests = {}

    async def call(endpoint, name, fields="", **kwargs):
        requests[name] = fields
        if name == "GetSupportedRules":
            return xml(ANALYTICS, "GetSupportedRulesResponse", '<tt:RuleDescription Name="tt:MotionRegionDetector">'
                       '<tt:Parameters><tt:ElementItemDescription Name="MotionRegion"/></tt:Parameters></tt:RuleDescription>')
        if name == "GetRules":
            return xml(ANALYTICS, "GetRulesResponse", '<r:Rule Name="keystone-motion-2" Type="tt:MotionRegionDetector"/>'
                       '<r:Rule Name="external" Type="tt:MotionRegionDetector"/>')
        return xml(ANALYTICS, name + "Response", "")

    monkeypatch.setattr(features, "_Client", Mock(return_value=Mock(call=AsyncMock(side_effect=call))))
    zone = SmartZone(7, [(0, 0), (500, 0), (500, 1000), (0, 1000)], sensitivity=75)
    assert await features.sync_onvif_motion_rules(STREAM, caps, (zone,))
    assert 'Name="keystone-motion-7" Type="tt:MotionRegionDetector"' in requests["CreateRules"]
    assert 'Armed="true" Sensitivity="0.75"' in requests["CreateRules"]
    assert '<tt:Point x="-1" y="1"/>' in requests["CreateRules"]
    assert "keystone-motion-2" in requests["DeleteRules"]
    assert "external" not in requests["DeleteRules"]


async def test_standard_object_rule_does_not_require_a_vendor_field(monkeypatch):
    profile = features.OnvifProfile(MEDIA2, URL("http://192.0.2.20/media2"), "high", "analytics", True)
    caps = features.OnvifCapabilities(services={ANALYTICS: URL("http://192.0.2.20/analytics")},
                                     profile=profile, object_types=frozenset({"vehicle"}))
    requests = {}

    async def call(endpoint, name, fields="", **kwargs):
        requests[name] = fields
        if name == "GetSupportedRules":
            return xml(ANALYTICS, "GetSupportedRulesResponse", '<tt:RuleDescription Name="tt:ObjectDetection">'
                       '<tt:Parameters><tt:SimpleItemDescription Name="ClassFilter"/>'
                       '<tt:SimpleItemDescription Name="ConfidenceLevel"/></tt:Parameters></tt:RuleDescription>')
        if name == "GetRuleOptions":
            return xml(ANALYTICS, "GetRuleOptionsResponse", '<r:RuleOptions Name="ConfidenceLevel"><tt:FloatRange>'
                       '<tt:Min>0</tt:Min><tt:Max>100</tt:Max></tt:FloatRange></r:RuleOptions>'
                       '<r:RuleOptions Name="ClassFilter"><tt:StringList>Vehicle</tt:StringList></r:RuleOptions>')
        return xml(ANALYTICS, name + "Response", "")

    monkeypatch.setattr(features, "_Client", Mock(return_value=Mock(call=AsyncMock(side_effect=call))))
    zone = SmartZone(1, [(0, 0), (1000, 0), (1000, 1000), (0, 1000)], sensitivity=50)
    assert await features.sync_onvif_object_rules(STREAM, caps, [zone], {"vehicle"})
    assert 'Name="ClassFilter" Value="Vehicle"' in requests["CreateRules"]
    assert 'Name="Field"' not in requests["CreateRules"]
    assert 'Name="ConfidenceLevel" Value="55"' in requests["CreateRules"]
    assert not await features.sync_onvif_object_rules(STREAM, caps,
        [SmartZone(1, [(0, 0), (500, 0), (500, 1000)], sensitivity=50)], {"vehicle"})


def test_onvif_support_reports_enabled_and_independent_feature_flags():
    from keystone.onvif_events import OBJECT_TOPIC, REGION_TOPIC

    cfg = Config()
    profile = features.OnvifProfile(MEDIA2, URL("http://192.0.2.20/media2"), "high", "analytics", True)
    caps = features.OnvifCapabilities(profile=profile, object_types=frozenset({"vehicle"}), motion_cells=True,
                                     event_topics=frozenset({OBJECT_TOPIC, REGION_TOPIC}))
    support = OnvifCameraSupport(capabilities=caps)
    assert not support.enabled and support.supported_features["tracking"]
    assert not support.supports(cfg.aiport, "object_events")
    cfg.aiport.use_camera_onvif_capabilities = True
    support.enabled = True
    assert support.supported_features["boxes"] and support.supported_features["inference"]
    assert support.supports(cfg.aiport, "object_events") and support.supports(cfg.aiport, "motion_region_events")
    assert not support.supported_features["snapshots"]
    cfg.aiport.use_camera_features["object_events"] = "off"
    assert support.supported_features["object_events"] and not support.supports(cfg.aiport, "object_events")
