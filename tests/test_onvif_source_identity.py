"""Analysis onvif regressions."""

from dataclasses import replace
from unittest.mock import AsyncMock
from urllib.parse import urlparse

import pytest

from keystone import onvif_substream


@pytest.mark.parametrize("selection", ["substream", "profile:sub"])
async def test_shared_uri_with_conflicting_source_is_rejected(monkeypatch, selection):
    profiles = [
        ("main", "source1", "cfg1", 0, 2560),
        ("sub", "source1", "cfg1", 0, 640),
        ("other", "source2", "cfg2", 0, 640),
    ]
    xml = "<GetProfilesResponse>" + "".join(
        f'<Profiles token="{token}"><VideoSourceConfiguration token="{cfg}">'
        f'<SourceToken>{source}</SourceToken><Bounds x="{x}" y="0" width="2560" height="1440"/>'
        f'</VideoSourceConfiguration><VideoEncoderConfiguration><Encoding>H264</Encoding>'
        f'<Resolution><Width>{width}</Width><Height>{1440 if token == "main" else 360}</Height>'
        f'</Resolution></VideoEncoderConfiguration></Profiles>'
        for token, source, cfg, x, width in profiles
    ) + "</GetProfilesResponse>"
    monkeypatch.setattr(onvif_substream, "_post_soap", AsyncMock(return_value=(
        200, '<GetServicesResponse><Service><Namespace>http://www.onvif.org/ver10/media/wsdl</Namespace>'
        '<XAddr>http://192.0.2.1/media</XAddr></Service></GetServicesResponse>',
    )))
    monkeypatch.setattr(onvif_substream, "_authenticated_soap", AsyncMock(return_value=(200, xml, None)))
    async def uri(_session, *, profile_token, wsse_created, **kwargs):
        return ("rtsp://192.0.2.1/" + ("main" if profile_token == "main" else "sub"), wsse_created)
    monkeypatch.setattr(onvif_substream, "_fetch_profile_uri", uri)
    diagnostics = []
    found, sub = await onvif_substream._discover_on_port(
        None, scheme="http", host="192.0.2.1", host_fmt="192.0.2.1", port=80,
        stream_url="rtsp://192.0.2.1/main", main_parsed=urlparse("rtsp://192.0.2.1/main"),
        main_width=2560, username="", password="", timeout=1, nonce_counts={},
        analysis_stream=selection, diagnostics=diagnostics,
    )
    assert found and sub is None
    assert any("conflict" in reason for reason in diagnostics)


@pytest.mark.parametrize("change", [
    {"source_token": "other"}, {"source_config_token": "other"}, {"bounds": (1, 0, 2559, 1440)},
    {"rotation": ("ON", "90")}, {"source_verified": False}, {"width": 1280},
])
def test_same_uri_identity_rejects_conflicting_views(change):
    profile = onvif_substream.OnvifProfile(
        "sub", "H264", 640, 360, 5, 1024, "source", (0, 0, 2560, 1440),
        source_config_token="config",
    )
    assert onvif_substream._same_profile_source(profile, replace(profile, token="alias"))
    assert not onvif_substream._same_profile_source(profile, replace(profile, **change))


@pytest.mark.parametrize("incomplete", [False, True])
async def test_unknown_other_profile_uri_is_not_assumed_safe(monkeypatch, incomplete):
    profiles = [
        ("main", "source1", "cfg1", 2560),
        ("sub", "source1", "cfg1", 640),
        ("other", "source2", "cfg2", 640),
    ]
    xml = "<GetProfilesResponse>" + "".join(
        f'<Profiles token="{token}"><VideoSourceConfiguration token="{cfg}">'
        f'<SourceToken>{source}</SourceToken><Bounds x="0" y="0" width="2560" height="1440"/>'
        f'</VideoSourceConfiguration>'
        + ("" if incomplete and token == "other" else
           f'<VideoEncoderConfiguration><Encoding>H264</Encoding><Resolution><Width>{width}</Width>'
           f'<Height>{1440 if token == "main" else 360}</Height></Resolution></VideoEncoderConfiguration>')
        + '</Profiles>'
        for token, source, cfg, width in profiles
    ) + "</GetProfilesResponse>"
    monkeypatch.setattr(onvif_substream, "_post_soap", AsyncMock(return_value=(
        200, '<GetServicesResponse><Service><Namespace>http://www.onvif.org/ver10/media/wsdl</Namespace>'
        '<XAddr>http://192.0.2.1/media</XAddr></Service></GetServicesResponse>',
    )))
    monkeypatch.setattr(onvif_substream, "_authenticated_soap", AsyncMock(return_value=(200, xml, None)))

    async def uri(_session, *, profile_token, wsse_created, **kwargs):
        if profile_token == "other":
            return None, wsse_created
        return "rtsp://192.0.2.1/" + ("main" if profile_token == "main" else "sub"), wsse_created

    monkeypatch.setattr(onvif_substream, "_fetch_profile_uri", uri)
    diagnostics = []
    found, sub = await onvif_substream._discover_on_port(
        None, scheme="http", host="192.0.2.1", host_fmt="192.0.2.1", port=80,
        stream_url="rtsp://192.0.2.1/main", main_parsed=urlparse("rtsp://192.0.2.1/main"),
        main_width=2560, username="", password="", timeout=1, nonce_counts={},
        analysis_stream="substream", diagnostics=diagnostics,
    )
    assert found and sub is None
    assert "profile source identity unverified" in diagnostics


@pytest.mark.parametrize("same", [False, True])
async def test_duplicate_profile_tokens_require_equivalent_identity(monkeypatch, same):
    xml = "<GetProfilesResponse>" + "".join(
        f'<Profiles token="{token}"><VideoSourceConfiguration token="{source}">'
        f'<SourceToken>{source}</SourceToken><Bounds x="0" y="0" width="2560" height="1440"/>'
        f'</VideoSourceConfiguration><VideoEncoderConfiguration><Encoding>H264</Encoding>'
        f'<Resolution><Width>{width}</Width><Height>{1440 if token == "main" else 360}</Height>'
        f'</Resolution></VideoEncoderConfiguration></Profiles>'
        for token, source, width in [
            ("main", "source1", 2560), ("sub", "source1", 640),
            ("sub", "source1" if same else "source2", 640),
        ]
    ) + "</GetProfilesResponse>"
    monkeypatch.setattr(onvif_substream, "_post_soap", AsyncMock(return_value=(
        200, '<GetServicesResponse><Service><Namespace>http://www.onvif.org/ver10/media/wsdl</Namespace>'
        '<XAddr>http://192.0.2.1/media</XAddr></Service></GetServicesResponse>',
    )))
    monkeypatch.setattr(onvif_substream, "_authenticated_soap", AsyncMock(return_value=(200, xml, None)))

    async def uri(_session, *, profile_token, wsse_created, **kwargs):
        return "rtsp://192.0.2.1/" + profile_token, wsse_created

    monkeypatch.setattr(onvif_substream, "_fetch_profile_uri", uri)
    diagnostics = []
    found, sub = await onvif_substream._discover_on_port(
        None, scheme="http", host="192.0.2.1", host_fmt="192.0.2.1", port=80,
        stream_url="rtsp://192.0.2.1/main", main_parsed=urlparse("rtsp://192.0.2.1/main"),
        main_width=2560, username="", password="", timeout=1, nonce_counts={},
        analysis_stream="substream", diagnostics=diagnostics,
    )
    assert found
    assert (sub is not None) is same
    if not same:
        assert "conflicting duplicate profile token" in diagnostics
