from unittest.mock import AsyncMock, Mock
from xml.dom.minidom import parseString

from yarl import URL

from keystone import onvif_floodlight as floodlight
from keystone.onvif_events import DEVICEIO, EVENTS, RELAY_TOPIC, SCHEMA, WSNT, _notifications


async def test_relay_discovers_pairing_and_preserves_timed_activation(monkeypatch):
    endpoint = URL("http://192.0.2.20/deviceio")
    events = URL("http://192.0.2.20/events")
    discover = AsyncMock(return_value={DEVICEIO: endpoint, EVENTS: events})
    monkeypatch.setattr(floodlight, "discover_services", discover)
    client = Mock()
    response = parseString(f'<io:GetRelayOutputsResponse xmlns:io="{DEVICEIO}"><io:RelayOutputs token="light"/></io:GetRelayOutputsResponse>').documentElement
    client.call = AsyncMock(return_value=response)
    monkeypatch.setattr(floodlight, "_Client", Mock(return_value=client))
    relay = floodlight.Relay(Mock(), "020000000001", "")
    assert await relay.set("rtsp://192.0.2.20/high", True, 3001)
    assert await relay.set("rtsp://192.0.2.20/high", False, 0)
    discover.assert_awaited_once()
    commands = [(call.args[1], call.args[2] if len(call.args) > 2 else "") for call in client.call.await_args_list]
    assert [name for name, _ in commands] == ["GetRelayOutputs", "SetRelayOutputSettings", "SetRelayOutputState", "SetRelayOutputSettings", "SetRelayOutputState"]
    assert "<tt:Mode>Monostable</tt:Mode>" in commands[1][1]
    assert "<tt:DelayTime>PT3.001S</tt:DelayTime>" in commands[1][1]
    assert "<rpc:LogicalState>active</rpc:LogicalState>" in commands[2][1]
    assert "<rpc:LogicalState>inactive</rpc:LogicalState>" in commands[4][1]


def test_relay_notification_selects_only_the_configured_output():
    node = parseString(f'''<tev:PullMessagesResponse xmlns:tev="{EVENTS}" xmlns:wsnt="{WSNT}" xmlns:tt="{SCHEMA}">
        <wsnt:NotificationMessage><wsnt:Topic>tns1:Device/Trigger/Relay</wsnt:Topic><wsnt:Message>
        <tt:Message PropertyOperation="Changed"><tt:Source><tt:SimpleItem Name="RelayToken" Value="light"/></tt:Source>
        <tt:Data><tt:SimpleItem Name="LogicalState" Value="active"/></tt:Data></tt:Message></wsnt:Message></wsnt:NotificationMessage>
        </tev:PullMessagesResponse>''').documentElement
    assert list(_notifications(node, RELAY_TOPIC, "other")) == []
    assert list(_notifications(node, RELAY_TOPIC, "light"))[0][1] is True
