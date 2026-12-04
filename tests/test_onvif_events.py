"""ONVIF motion transport fixtures; all HTTP traffic stays on loopback."""

import asyncio
import base64
import hashlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

import pytest
from aiohttp import ClientConnectorCertificateError, ClientSession, web
from aiohttp.test_utils import TestServer

from keystone import onvif_events as ev
from keystone.tls import build_server_ssl_context, ensure_device_certificate

_VENDOR = "urn:example:pullpoint"
_NS = {"s": ev.SOAP, "tev": ev.EVENTS, "tt": ev.SCHEMA, "tns1": ev.TOPICS, "wsnt": ev.WSNT,
       "wstop": ev.WSTOP, "a": ev.WSA, "old": ev.WSA04, "cam": _VENDOR}
_XMLNS = " ".join(f'xmlns:{name}="{uri}"' for name, uri in _NS.items())
_VIDEO = "<tt:VideoSource><tt:MotionAlarm wstop:topic='true'/></tt:VideoSource>"
_RULE = "<tns1:RuleEngine><CellMotionDetector><Motion wstop:topic='true'/></CellMotionDetector></tns1:RuleEngine>"
_PROPERTIES = f"<tev:GetEventPropertiesResponse><tev:TopicSet>{_VIDEO}{_RULE}</tev:TopicSet></tev:GetEventPropertiesResponse>"
_CLOCK = "2040-02-03T04:05:06Z"


def _soap(body):
    return web.Response(body=f"<s:Envelope {_XMLNS}><s:Body>{body}</s:Body></s:Envelope>".encode(),
                        content_type="application/soap+xml")


def _subscription(address, *, version="a", expires="2040-02-03T04:07:06Z", refs=""):
    return (f"<tev:CreatePullPointSubscriptionResponse><tev:SubscriptionReference>"
            f"<{version}:Address>{escape(address)}</{version}:Address>{refs}</tev:SubscriptionReference>"
            f"<wsnt:CurrentTime>{_CLOCK}</wsnt:CurrentTime><wsnt:TerminationTime>{expires}</wsnt:TerminationTime>"
            "</tev:CreatePullPointSubscriptionResponse>")


def _notice(topic="tns1:VideoSource/MotionAlarm", value="true", *, field="State", source="front",
            source_field="Source", op="Changed", stamp="2025-05-10T09:12:01.123Z", extra=""):
    return (f"<wsnt:NotificationMessage><wsnt:Topic>{topic}</wsnt:Topic><wsnt:Message>"
            f'<tt:Message PropertyOperation="{op}" UtcTime="{stamp}"><tt:Source>'
            f'<tt:SimpleItem Name="{source_field}" Value="{source}"/></tt:Source>'
            f'<tt:Data><tt:SimpleItem Name="{field}" Value="{value}"/>{extra}</tt:Data>'
            "</tt:Message></wsnt:Message></wsnt:NotificationMessage>")


def _pull(notices=""):
    return _soap(f"<tev:PullMessagesResponse>{notices}</tev:PullMessagesResponse>")


@asynccontextmanager
async def _device(respond) -> AsyncIterator[TestServer]:
    async def handle(req):
        data = await req.read()
        envelope = ET.fromstring(data)
        header = envelope.find("s:Header", _NS)
        body = envelope.find("s:Body", _NS)[0]
        ns, operation = body.tag[1:].split("}")
        assert ns == (ev.WSNT if operation in ("Renew", "Unsubscribe") else ev.EVENTS)
        assert header.findtext("{*}Action") == ev._ACTIONS[operation]
        assert ev._ACTIONS[operation] in req.headers["Content-Type"]
        assert header.findtext("{*}To") == str(req.url)
        return await respond(operation, req, header, body)

    app = web.Application()
    app.router.add_post("/{path:.*}", handle)
    async with TestServer(app) as server:
        yield server


async def _stop(task):
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 3)


def _element(xml):
    return ev._SoapBuilder().parseString(f"<root {_XMLNS}>{xml}</root>".encode()).documentElement.firstChild


def test_motion_is_an_advertised_exact_topic_and_source():
    props = _element(f"<tev:GetEventPropertiesResponse><wstop:TopicSet>{_RULE}{_VIDEO}"
                     "<cam:VideoSource><cam:MotionAlarm/></cam:VideoSource>"
                     "</wstop:TopicSet></tev:GetEventPropertiesResponse>")
    assert ev._advertised(props) == set(ev._MOTION)
    bad = _element("<tev:GetEventPropertiesResponse><wstop:TopicSet>"
                   "<tns1:Analytics><tns1:MotionAlarm/></tns1:Analytics>"
                   "<tns1:VideoSource><tns1:MotionAlarm wstop:topic='false'/></tns1:VideoSource>"
                   "</wstop:TopicSet></tev:GetEventPropertiesResponse>")
    assert ev._advertised(bad) == set()
    good_rule = _notice("tns1:RuleEngine/CellMotionDetector/Motion", "0", field="IsMotion",
                        source_field="VideoSourceConfigurationToken", stamp="not-a-date")
    mixed = (
        _notice(op="Initialized", value="1", stamp="2025-05-10T11:12:01.123456+02:00")
        + _notice(source="other") + _notice(source_field="Rule")
        + _notice(topic="cam:VideoSource/MotionAlarm") + _notice(topic="tns1:VideoSource/MotionAlarm/Extra")
        + _notice(topic="tns1:RuleEngine/LineDetector/Crossed") + _notice(field="Confidence")
        + _notice(value="unknown") + _notice(extra='<tt:SimpleItem Name="State" Value="false"/>')
        + good_rule + _notice(op="Deleted") + _notice(op="Unspecified")
    )
    response = _element(f"<tev:PullMessagesResponse>{mixed}</tev:PullMessagesResponse>")
    stamp = int(datetime(2025, 5, 10, 9, 12, 1, 123000, UTC).timestamp() * 1000)
    assert [(v,t) for _,v,t in ev._notifications(response, ev._MOTION[0], "front")] == [(True, stamp), (None, stamp), (None, stamp), (None, stamp), (None, stamp)]
    assert [(v,t) for _,v,t in ev._notifications(response, ev._MOTION[1], "front")] == [(False, None)]


@pytest.mark.parametrize("raw", [
    "", "rtsp://192.0.2.40/stream", "http://fixture:secret@192.0.2.40/events",
    "http://@192.0.2.40/service", "http://192.0.2.40:99999/events", "http://192.0.2.40:0/events", "//192.0.2.41/service",
    "https://192.0.2.40:443/other", "http://192.0.2.40:8000/other", "http://192.0.2.40/path#fragment",
])
def test_subscription_address_stays_on_configured_origin(raw):
    with pytest.raises(ev._ProtocolError, match="endpoint"):
        ev.onvif_endpoint_url(raw, ev.onvif_endpoint_url("http://192.0.2.40/events"))


@pytest.mark.parametrize("raw", ["/events", "http://192.0.2.40:0/events", "https://user:private@camera.example/events"])
def test_configured_endpoint_must_be_absolute_and_safe(raw):
    with pytest.raises(ValueError, match="endpoint") as failure:
        ev.onvif_endpoint_url(raw)
    assert raw not in str(failure.value)


def test_reference_parameter_bounds_and_header_names(monkeypatch):
    url = ev.onvif_endpoint_url("https://camera.example/events")
    assert ev.onvif_endpoint_url("https://CAMERA.EXAMPLE:443/sub?q=a%2Fb", url).raw_query_string == "q=a%2Fb"
    for param in ("<a:To>https://other.example</a:To>", "<cam:Long>padding</cam:Long>"):
        if param.startswith("<cam:Long>"):
            monkeypatch.setattr(ev, "_MAX_REFERENCE_HEADERS", 32)
        refs = f"<a:ReferenceParameters>{param}</a:ReferenceParameters>"
        with pytest.raises(ev._ProtocolError):
            ev._Endpoint.subscription(_element(_subscription("/sub", refs=refs)), url)


def test_lease_keeps_camera_and_monotonic_time_domains(monkeypatch):
    clock = SimpleNamespace(monotonic=lambda: 100.0, time=lambda: 0.0)
    monkeypatch.setattr(ev, "time", clock)
    client = ev._Client(None, "", "")
    expires = "<wsnt:TerminationTime>2040-02-03T04:06:06Z</wsnt:TerminationTime>"
    # A missing CurrentTime tells us nothing about this camera's wall clock.
    assert client.renew_at(_element(f"<wsnt:RenewResponse>{expires}</wsnt:RenewResponse>")) == 100 + ev._LEASE_S * .75
    assert client.renew_at(_element(f"<tev:PullMessagesResponse><tev:CurrentTime>{_CLOCK}</tev:CurrentTime>"
                                    f"{expires}</tev:PullMessagesResponse>")) == 145
    clock.monotonic = lambda: 120.0
    clock.time = lambda: 4102444800.0
    assert client.renew_at(_element(f"<wsnt:RenewResponse>{expires}</wsnt:RenewResponse>")) == 150


async def test_untrusted_https_certificate_is_rejected_before_soap(tmp_path):
    calls = []

    async def handler(request):
        calls.append(request.path)
        return _soap(_PROPERTIES)

    app = web.Application()
    app.router.add_post("/events", handler)
    cert, key = ensure_device_certificate(tmp_path, "00:00:5E:00:53:01", "127.0.0.1")
    server = TestServer(app, scheme="https")
    await server.start_server(ssl=build_server_ssl_context(cert, key))
    try:
        async with ClientSession() as session:
            client = ev._Client(session, "fixture", "fixture-password")
            with pytest.raises(ClientConnectorCertificateError):
                await client.call(ev._Endpoint(server.make_url("/events")), "GetEventProperties")
    finally:
        await server.close()
    assert not calls


async def test_bridge_initial_unknown_empty_pull_and_cancel():
    calls = []
    states = []
    notified = asyncio.Event()

    async def respond(op, request, header, body):
        calls.append(op)
        if op == "GetEventProperties":
            return _soap(_PROPERTIES)
        if op == "CreatePullPointSubscription":
            return _soap(_subscription("?sub=fixture", version="old"))
        assert request.path_qs == "/events?sub=fixture"
        assert header.find("old:Action", _NS) is not None
        if op == "PullMessages":
            if calls.count(op) == 1:
                return _pull()
            return _pull(_notice() + _notice(value="false"))
        return _soap(f"<tev:{op}Response/>")

    async def state(value, ts):
        states.append(value)
        if value is False:
            notified.set()

    async with _device(respond) as device:
        task = asyncio.create_task(ev.listen_motion(str(device.make_url("/events")), state))
        try:
            await asyncio.wait_for(notified.wait(), 3)
        finally:
            await _stop(task)
    assert calls == ["GetEventProperties", "CreatePullPointSubscription", "SetSynchronizationPoint",
                     "PullMessages", "PullMessages", "Unsubscribe"]
    assert states == [None, True, False, None]


async def test_renew_camera_clock_username_digest_and_reference_parameters():
    password = "local-test-password<&>"
    nonces = []
    seen_renew = asyncio.Event()
    calls = []
    path = "/subscription?sid=t%2Ftest&k=a%3Ab"

    async def respond(op, request, header, body):
        calls.append(op)
        assert request.headers.get("Authorization") is None
        wsse = header.find(f"{{{ev._SEC}}}Security")[0]
        assert wsse.findtext(f"{{{ev._SEC}}}Username") == "fixture<&>"
        nonce = base64.b64decode(wsse.findtext(f"{{{ev._SEC}}}Nonce"), validate=True)
        created = wsse.findtext(f"{{{ev._UTIL}}}Created")
        digest = hashlib.sha1(nonce + created.encode() + password.encode(), usedforsecurity=False).digest()
        assert wsse.findtext(f"{{{ev._SEC}}}Password") == base64.b64encode(digest).decode()
        assert nonce not in nonces
        nonces.append(nonce)
        if op == "GetEventProperties":
            return _soap(_PROPERTIES)
        if op == "CreatePullPointSubscription":
            refs = ('<a:ReferenceParameters xmlns:profile="urn:example:profiles"><cam:Subscription cam:index="2">'
                    "<cam:Key>profile:front</cam:Key></cam:Subscription></a:ReferenceParameters>")
            return _soap(_subscription(path, expires="2040-02-03T04:05:06.350Z", refs=refs))
        assert request.raw_path == path
        assert created.startswith("2040-02-03T04:05:")
        param = header.find("cam:Subscription", _NS)
        assert param is not None and param.get(f"{{{ev.WSA}}}IsReferenceParameter") == "true"
        assert param.get(f"{{{_VENDOR}}}index") == "2" and param.findtext("cam:Key", namespaces=_NS) == "profile:front"
        assert b'xmlns:profile="urn:example:profiles"' in await request.read()
        if op == "Renew":
            seen_renew.set()
            assert body.findtext("wsnt:TerminationTime", namespaces=_NS).startswith("PT")
            return _soap("<wsnt:RenewResponse><wsnt:TerminationTime>2040-02-03T04:10:06Z</wsnt:TerminationTime></wsnt:RenewResponse>")
        if op == "PullMessages":
            assert body.findtext("tev:MessageLimit", namespaces=_NS) == "32"
            return _pull()
        return _soap(f"<{'wsnt' if op == 'Unsubscribe' else 'tev'}:{op}Response/>")

    async def state(value, stamp):
        assert value is None and stamp is None

    async with _device(respond) as device:
        task = asyncio.create_task(ev.listen_motion(str(device.make_url("/events")), state,
                                                    username="fixture<&>", password=password))
        try:
            await asyncio.wait_for(seen_renew.wait(), 3)
        finally:
            await _stop(task)
    assert calls.count("CreatePullPointSubscription") == calls.count("Renew") == calls.count("Unsubscribe") == 1


async def test_failure_falls_back_and_new_subscription_can_initialize():
    states = []
    calls = []
    restored = asyncio.Event()

    async def respond(op, req, header, body):
        calls.append(op)
        created = calls.count("CreatePullPointSubscription")
        if op == "GetEventProperties":
            return _soap(_PROPERTIES)
        if op == "CreatePullPointSubscription":
            return _soap(_subscription(f"/events?sub={created}"))
        if op == "SetSynchronizationPoint":
            return web.Response(status=405)
        assert req.query["sub"] == str(created)
        if op == "PullMessages":
            if calls.count(op) == 2:
                return web.Response(status=503)
            return _pull(_notice(value="true" if created == 1 else "false", op="Initialized",
                                 source="front", field="IsMotion"))
        return _soap("<wsnt:UnsubscribeResponse/>")

    async def state(value, stamp):
        states.append(value)
        if value is False:
            restored.set()

    async with _device(respond) as device:
        task = asyncio.create_task(ev.listen_motion(str(device.make_url("/events")), state, source_token="front"))
        try:
            await asyncio.wait_for(restored.wait(), 4)
        finally:
            await _stop(task)
    assert states == [None, True, None, False, None]
    assert calls.count("GetEventProperties") == calls.count("CreatePullPointSubscription") == calls.count("Unsubscribe") == 2


async def test_cancelling_in_flight_pull_releases_subscription():
    waiting = asyncio.Event()
    unsubscribed = asyncio.Event()
    calls = []

    async def respond(op, request, header, body):
        calls.append(op)
        if op == "GetEventProperties":
            return _soap(_PROPERTIES)
        if op == "CreatePullPointSubscription":
            return _soap(_subscription("/allocated"))
        assert request.path == "/allocated"
        if op == "SetSynchronizationPoint":
            reply = _soap("<s:Fault><s:Code><s:Value>s:Sender</s:Value><s:Subcode>"
                          "<s:Value>tev:ActionNotSupported</s:Value></s:Subcode></s:Code></s:Fault>")
            reply.set_status(500)
            return reply
        if op == "PullMessages":
            waiting.set()
            await asyncio.wait_for(unsubscribed.wait(), 2)
            return _pull()
        assert op == "Unsubscribe"
        unsubscribed.set()
        return _soap("<wsnt:UnsubscribeResponse/>")

    async def unknown(value, stamp):
        assert value is None and stamp is None

    async with _device(respond) as device:
        task = asyncio.create_task(ev.listen_motion(str(device.make_url("/events")), unknown))
        try:
            await asyncio.wait_for(waiting.wait(), 2)
        finally:
            await _stop(task)
    assert unsubscribed.is_set()
    assert calls.count("Unsubscribe") == 1


@pytest.mark.parametrize("case", ["no_motion", "auth", "referral", "redirect", "fault", "dtd", "deep", "large", "encoding"])
async def test_unavailable_device_never_sends_a_motion_event_or_follows_a_referral(case, monkeypatch, caplog):
    states = []
    calls = []
    rejected = asyncio.Event()
    forwarded = []
    password = "fictional-test-secret"
    monkeypatch.setattr(ev, "_MAX_XML", 8192)

    async def destination(req):
        forwarded.append(req.path)
        return web.Response()

    async def respond(op, request, header, body):
        calls.append(op)
        if case == "referral" and op == "GetEventProperties":
            return _soap(_PROPERTIES)
        rejected.set()
        if case == "referral":
            return _soap(_subscription(str(other.make_url("/untrusted"))))
        if case == "redirect":
            return web.Response(status=307, headers={"Location": str(other.make_url("/untrusted"))})
        if case == "auth":
            return web.Response(status=401, headers={"WWW-Authenticate": 'Basic realm="fixture"'}, text=password)
        if case == "no_motion":
            return _soap("<tev:GetEventPropertiesResponse><tev:TopicSet><tt:VideoSource/>"
                         "</tev:TopicSet></tev:GetEventPropertiesResponse>")
        if case == "fault":
            return _soap("<s:Fault><s:Reason><s:Text>fictional-test-secret</s:Text></s:Reason></s:Fault>")
        if case == "dtd":
            return web.Response(body=b"<!DOCTYPE test><test/>")
        if case == "deep":
            return _soap("<x>" * 70 + "</x>" * 70)
        if case == "encoding":
            return web.Response(body=b'<?xml version="1.0" encoding="not-a-real-encoding"?><test/>')
        return web.Response(body=b" " * (ev._MAX_XML + 1))

    async def state(value, stamp):
        states.append(value)

    other_app = web.Application()
    other_app.router.add_route("*", "/{path:.*}", destination)
    with caplog.at_level("DEBUG", logger=ev.__name__):
        async with TestServer(other_app) as other, _device(respond) as device:
            task = asyncio.create_task(ev.listen_motion(str(device.make_url("/events")), state,
                                                        username="fixture", password=password))
            try:
                await asyncio.wait_for(rejected.wait(), 2)
                async with asyncio.timeout(2):
                    while not any(r.name == ev.__name__ for r in caplog.records):
                        await asyncio.sleep(0.01)
            finally:
                await _stop(task)
    assert states == [None]
    assert calls == (["GetEventProperties", "CreatePullPointSubscription"] if case == "referral" else ["GetEventProperties"])
    assert not forwarded
    assert password not in caplog.text


@pytest.mark.parametrize("same_pull", [False, True])
async def test_independent_motion_properties_cannot_end_the_paired_input(same_pull):
    calls, states, statuses = [], [], []
    front = _notice(source="front")
    rule_off = _notice("tns1:RuleEngine/CellMotionDetector/Motion", "false", source="front", field="IsMotion")
    rear_idle = _notice(value="false", source="rear", op="Initialized")

    async def reply(op, req, header, body):
        calls.append(op)
        if op == "GetEventProperties":
            return _soap(_PROPERTIES)
        if op == "CreatePullPointSubscription":
            return _soap(_subscription("/events?sub=1"))
        if op == "PullMessages":
            if same_pull:
                return _pull(front + rule_off + rear_idle)
            return _pull(front + rule_off if calls.count(op) == 1 else rear_idle)
        return _soap(f"<tev:{op}Response/>")

    async def state(value, _stamp):
        states.append(value)

    async with _device(reply) as device:
        await asyncio.wait_for(ev.listen_motion(str(device.make_url("/events")), state, on_status=statuses.append), 3)
    assert statuses[-1] == "ambiguous-source"
    assert states == ([None, None] if same_pull else [None, True, None])
    assert calls[-1] == "Unsubscribe"


@pytest.mark.parametrize("skew", [-30, 30])
async def test_camera_clock_and_lease_from_pull(skew, monkeypatch):
    calls, observed = [], []
    third_pull = asyncio.Event()
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(ev, "time", SimpleNamespace(time=lambda: 100.0, monotonic=loop.time))

    def utc(seconds):
        return datetime.fromtimestamp(seconds + skew, UTC).isoformat()

    async def reply(op, request, header, body):
        calls.append(op)
        if op == "GetEventProperties":
            return _soap(_PROPERTIES)
        if op == "CreatePullPointSubscription":
            return _soap(_subscription("/sub", expires=utc(100.35)).replace(_CLOCK, utc(100)))
        if op == "PullMessages":
            n = calls.count(op)
            if n == 3:
                third_pull.set()
            notices = ""
            if n == 1:
                notices = _notice(stamp=utc(94)) + _notice(value="false", stamp=utc(97))
            if n == 2:
                notices = _notice(value="unknown", stamp=utc(100))
            return _soap(f"<tev:PullMessagesResponse><tev:CurrentTime>{utc(100)}</tev:CurrentTime>"
                         f"<tev:TerminationTime>{utc(220)}</tev:TerminationTime>{notices}</tev:PullMessagesResponse>")
        if op == "Renew":
            return web.Response(status=405)
        return _soap(f"<tev:{op}Response/>")

    async def observe(state, stamp):
        observed.append((state, stamp))

    async with _device(reply) as device:
        task = asyncio.create_task(ev.listen_motion(str(device.make_url("/events")), observe))
        try:
            await asyncio.wait_for(third_pull.wait(), 3)
        finally:
            await _stop(task)
    assert [state for state, _ in observed] == [None, True, False, None]
    assert [t for _, t in observed[1:3]] == pytest.approx([94_000, 97_000], abs=5)
    assert "Renew" not in calls
