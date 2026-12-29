"""Offers that hide the browser's address behind a name, in the local worker."""

import asyncio
import errno
import socket
import threading
from unittest.mock import AsyncMock, MagicMock

import pytest

from inference.core.interfaces.webrtc_worker import cpu
from inference.core.interfaces.webrtc_worker.entities import WebRTCWorkerRequest

BROWSER_NAME = "0b1c2d3e-4f50-4a61-8b72-93a4b5c6d7e8.local"
CANDIDATE = "a=candidate:1 1 udp 2113937151 {} 50000 typ host generation 0\r\n"
OFFER = (
    "v=0\r\n"
    "m=application 9 UDP/DTLS/SCTP webrtc-datachannel\r\n"
    "{}"
    "a=candidate:2 1 udp 1677729535 203.0.113.9 50001 typ srflx raddr 0.0.0.0 rport 0\r\n"
    "a=ice-ufrag:abcd\r\n"
)
NAMED_OFFER = OFFER.format(CANDIDATE.format(BROWSER_NAME))


def _know(monkeypatch, addresses):
    def getaddrinfo(host, *args, **kwargs):
        if host not in addresses:
            raise socket.gaierror(socket.EAI_NONAME, "unknown name")

        return [(socket.AF_INET, socket.SOCK_DGRAM, 17, "", (addresses[host], 0))]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


@pytest.mark.parametrize(
    "addresses, added",
    [
        (
            {BROWSER_NAME: "192.0.2.10", "host.docker.internal": "198.51.100.254"},
            ["192.0.2.10", "198.51.100.254"],
        ),
        ({BROWSER_NAME: "192.0.2.10"}, ["192.0.2.10"]),
        ({"host.docker.internal": "198.51.100.254"}, ["198.51.100.254"]),
        ({}, []),
    ],
)
def test_addresses_the_system_knows_are_added(monkeypatch, addresses, added):
    _know(monkeypatch, addresses)

    offer = asyncio.run(cpu._add_browser_addresses(NAMED_OFFER))

    candidates = [CANDIDATE.format(host) for host in (BROWSER_NAME, *added)]
    assert offer == OFFER.format("".join(candidates))


def test_failed_lookup_keeps_the_offer(monkeypatch):
    failure = OSError(errno.EBUSY, "Device or resource busy")
    monkeypatch.setattr(socket, "getaddrinfo", MagicMock(side_effect=failure))

    assert asyncio.run(cpu._add_browser_addresses(NAMED_OFFER)) == NAMED_OFFER


def test_slow_lookup_does_not_hold_the_session(monkeypatch):
    answered = threading.Event()

    def getaddrinfo(host, *args, **kwargs):
        answered.wait(timeout=5)

        return [(socket.AF_INET, socket.SOCK_DGRAM, 17, "", ("192.0.2.10", 0))]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(cpu, "ADDRESS_LOOKUP_TIMEOUT_SECONDS", 0.01)

    async def extend_offer():
        offer = await cpu._add_browser_addresses(NAMED_OFFER)
        answered.set()

        return offer

    assert asyncio.run(extend_offer()) == NAMED_OFFER


def test_offer_with_addresses_only_needs_no_lookup(monkeypatch):
    getaddrinfo = MagicMock()
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    offer = OFFER.format(CANDIDATE.format("192.0.2.10"))

    assert asyncio.run(cpu._add_browser_addresses(offer)) == offer
    getaddrinfo.assert_not_called()


def test_session_starts_with_the_added_addresses(monkeypatch):
    _know(monkeypatch, {BROWSER_NAME: "192.0.2.10"})
    start_session = AsyncMock()
    monkeypatch.setattr(cpu, "init_rtc_peer_connection_with_loop", start_session)
    monkeypatch.setattr(cpu, "Watchdog", MagicMock())
    monkeypatch.setattr(cpu.os, "_exit", MagicMock())
    request = WebRTCWorkerRequest(
        workflow_configuration={
            "type": "WorkflowConfiguration",
            "workflow_id": "example",
            "workspace_name": "workspace",
        },
        webrtc_offer={"type": "offer", "sdp": NAMED_OFFER},
        stream_output=[],
    )

    cpu.rtc_peer_connection_process(webrtc_request=request, answer_conn=MagicMock())

    offer = start_session.await_args.kwargs["webrtc_request"].webrtc_offer
    assert CANDIDATE.format("192.0.2.10") in offer.sdp
