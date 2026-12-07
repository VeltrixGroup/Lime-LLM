"""ONVIF: ask the camera for its RTSP link; clear messages when that fails."""

from __future__ import annotations

import base64
import hashlib
import re

import httpx
import pytest

from storeguard.cloud import onvif
from storeguard.cloud.onvif import OnvifError, get_rtsp_url, rtsp_url

_USER, _PASS = "onvifuser", "S3cret!"


def _soap(body: str) -> str:
    return (
        '<?xml version="1.0"?><SOAP-ENV:Envelope xmlns:SOAP-ENV="http://www.w3.org/2003/05/soap-envelope" '
        'xmlns:tds="http://www.onvif.org/ver10/device/wsdl" xmlns:trt="http://www.onvif.org/ver10/media/wsdl" '
        'xmlns:tt="http://www.onvif.org/ver10/schema">'
        f"<SOAP-ENV:Body>{body}</SOAP-ENV:Body></SOAP-ENV:Envelope>"
    )


_FAULT = _soap(
    "<SOAP-ENV:Fault><SOAP-ENV:Code><SOAP-ENV:Value>SOAP-ENV:Sender</SOAP-ENV:Value>"
    "<SOAP-ENV:Subcode><SOAP-ENV:Value>ter:NotAuthorized</SOAP-ENV:Value></SOAP-ENV:Subcode>"
    "</SOAP-ENV:Code><SOAP-ENV:Reason><SOAP-ENV:Text>Sender not Authorized</SOAP-ENV:Text>"
    "</SOAP-ENV:Reason></SOAP-ENV:Fault>"
)


def _login_ok(body: str) -> bool:
    user = re.search(r"<Username>(.*?)</Username>", body)
    if user is None or user.group(1) != _USER:
        return False
    digest = re.search(r"<Password[^>]*>(.*?)</Password>", body).group(1)
    nonce = base64.b64decode(re.search(r"<Nonce[^>]*>(.*?)</Nonce>", body).group(1))
    created = re.search(r"<Created[^>]*>(.*?)</Created>", body).group(1)
    expected = base64.b64encode(hashlib.sha1(nonce + created.encode() + _PASS.encode()).digest()).decode()
    return digest == expected


class _Camera:
    """A fake ONVIF camera: device service on /onvif/device_service, media on /onvif/Media."""

    def __init__(self, internal_ip: str = "10.0.0.99") -> None:
        self.internal_ip = internal_ip
        self.calls: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = request.content.decode()
        op = re.search(r"<s:Body><(?:\w+:)?(\w+)", body).group(1)
        self.calls.append(op)
        if op == "GetSystemDateAndTime":
            return httpx.Response(200, text=_soap(
                "<tds:GetSystemDateAndTimeResponse><tds:SystemDateAndTime><tt:UTCDateTime>"
                "<tt:Time><tt:Hour>10</tt:Hour><tt:Minute>0</tt:Minute><tt:Second>0</tt:Second></tt:Time>"
                "<tt:Date><tt:Year>2026</tt:Year><tt:Month>12</tt:Month><tt:Day>7</tt:Day></tt:Date>"
                "</tt:UTCDateTime></tds:SystemDateAndTime></tds:GetSystemDateAndTimeResponse>"
            ))
        if not _login_ok(body):
            return httpx.Response(400, text=_FAULT)
        if op == "GetCapabilities":
            return httpx.Response(200, text=_soap(
                "<tds:GetCapabilitiesResponse><tds:Capabilities><tt:Media>"
                f"<tt:XAddr>http://{self.internal_ip}:8899/onvif/Media</tt:XAddr>"
                "</tt:Media></tds:Capabilities></tds:GetCapabilitiesResponse>"
            ))
        if op == "GetProfiles":
            assert request.url.path == "/onvif/Media" and request.url.port == 8899
            return httpx.Response(200, text=_soap(
                '<trt:GetProfilesResponse><trt:Profiles token="Profile_1" fixed="true"><tt:Name>main</tt:Name>'
                '</trt:Profiles><trt:Profiles token="Profile_2"><tt:Name>sub</tt:Name></trt:Profiles>'
                "</trt:GetProfilesResponse>"
            ))
        if op == "GetStreamUri":
            token = re.search(r"<trt:ProfileToken>(.*?)</trt:ProfileToken>", body).group(1)
            stream = "11" if token == "Profile_1" else "12"
            return httpx.Response(200, text=_soap(
                "<trt:GetStreamUriResponse><trt:MediaUri>"
                f"<tt:Uri>rtsp://{self.internal_ip}:554/{stream}?transport=tcp</tt:Uri>"
                "</trt:MediaUri></trt:GetStreamUriResponse>"
            ))
        return httpx.Response(500, text=_soap("<x/>"))


def test_main_and_sub_stream_links() -> None:
    cam = _Camera()
    transport = httpx.MockTransport(cam)
    main = get_rtsp_url("192.168.1.50", 80, _USER, _PASS, "main", transport=transport)
    # the camera reports its internal IP; the link uses the one typed in
    assert main == "rtsp://onvifuser:S3cret%21@192.168.1.50:554/11?transport=tcp"
    sub = get_rtsp_url("192.168.1.50", 80, _USER, _PASS, "sub", transport=transport)
    assert sub.endswith("192.168.1.50:554/12?transport=tcp")
    assert cam.calls[:4] == ["GetSystemDateAndTime", "GetCapabilities", "GetProfiles", "GetStreamUri"]


def test_wrong_login() -> None:
    with pytest.raises(OnvifError) as err:
        get_rtsp_url("192.168.1.50", 80, _USER, "wrong", transport=httpx.MockTransport(_Camera()))
    assert err.value.stage == "auth" and "ONVIF" in err.value.message


def test_no_login() -> None:
    with pytest.raises(OnvifError) as err:
        get_rtsp_url("192.168.1.50", 80, "", "", transport=httpx.MockTransport(_Camera()))
    assert err.value.stage == "auth" and "укажите" in err.value.message


def test_nothing_listens() -> None:
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(OnvifError) as err:
        get_rtsp_url("192.168.1.50", 8000, _USER, _PASS, transport=httpx.MockTransport(refuse))
    assert err.value.stage == "connect" and "192.168.1.50:8000" in err.value.message


def test_a_web_page_is_not_onvif() -> None:
    page = httpx.MockTransport(lambda r: httpx.Response(200, text="<html><body>login</body"))
    with pytest.raises(OnvifError) as err:
        get_rtsp_url("192.168.1.50", 80, _USER, _PASS, transport=page)
    assert err.value.stage == "onvif"


def test_http_digest_retry_on_401() -> None:
    """Cameras that want HTTP Digest on top of the SOAP login get a second try."""
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("authorization", ""))
        if not request.headers.get("authorization"):
            return httpx.Response(401, headers={"WWW-Authenticate": 'Digest realm="cam", nonce="n1", qop="auth"'})
        return _Camera()(request)

    url = get_rtsp_url("192.168.1.50", 80, _USER, _PASS, transport=httpx.MockTransport(handler))
    assert url.startswith("rtsp://onvifuser:")
    assert any(h.startswith("Digest ") for h in seen)


def test_rtsp_url_ipv6_and_no_login() -> None:
    assert rtsp_url("rtsp://10.0.0.1/s", "fe80::1", "", "") == "rtsp://[fe80::1]/s"
    assert onvif.DEFAULT_PORT == 80


def test_media_service_on_an_unreachable_port_falls_back_to_the_typed_one() -> None:
    """Port forwarding: the camera says :8899, only the typed-in :8080 reaches it."""
    cam = _Camera()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.port == 8899:
            raise httpx.ConnectError("refused", request=request)
        if request.url.path == "/onvif/Media":  # reached through the typed-in port
            request = httpx.Request("POST", "http://x:8899/onvif/Media", content=request.content)
        return cam(request)

    url = get_rtsp_url("192.168.1.50", 8080, _USER, _PASS, transport=httpx.MockTransport(handler))
    assert url == "rtsp://onvifuser:S3cret%21@192.168.1.50:554/11?transport=tcp"


def test_error_names_the_port_that_failed() -> None:
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(OnvifError) as err:
        get_rtsp_url("192.168.1.50", 2020, _USER, _PASS, transport=httpx.MockTransport(handler))
    assert "192.168.1.50:2020" in err.value.message
