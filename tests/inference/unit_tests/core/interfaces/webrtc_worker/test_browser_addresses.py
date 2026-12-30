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
TCP_CANDIDATE = "a=candidate:3 1 tcp 1518280447 {} 9 typ host tcptype active\r\n"
OFFER = (
    "v=0\r\n"
    "m=application 9 UDP/DTLS/SCTP webrtc-datachannel\r\n"
    "{}"
    "a=candidate:2 1 udp 1677729535 203.0.113.9 50001 typ srflx raddr 0.0.0.0 rport 0\r\n"
    "a=ice-ufrag:abcd\r\n"
)
NAMED_OFFER = OFFER.format(CANDIDATE.format(BROWSER_NAME))


def _know(monkeypatch, addresses):
    def gethostbyname(name):
        if name not in addresses:
            raise socket.gaierror(socket.EAI_NONAME, "unknown name")

        return addresses[name]

    monkeypatch.setattr(socket, "gethostbyname", gethostbyname)


@pytest.mark.parametrize(
    "addresses, added",
    [
        (
            {BROWSER_NAME: "192.0.2.10", "host.docker.internal": "198.51.100.254"},
            ["192.0.2.10", "198.51.100.254"],
        ),
        ({BROWSER_NAME: "192.0.2.10"}, ["192.0.2.10"]),
        ({"host.docker.internal": "198.51.100.254"}, ["198.51.100.254"]),
        (
            {BROWSER_NAME: "192.0.2.10", "host.docker.internal": "192.0.2.10"},
            ["192.0.2.10"],
        ),
        ({}, []),
    ],
)
def test_addresses_the_system_knows_are_added(monkeypatch, addresses, added):
    _know(monkeypatch, addresses)

    offer = asyncio.run(cpu._add_browser_addresses(NAMED_OFFER))

    candidates = [CANDIDATE.format(host) for host in (BROWSER_NAME, *added)]
    assert offer == OFFER.format("".join(candidates))


def test_each_name_gets_its_own_address(monkeypatch):
    other_name = "F9E8D7C6-B5A4-4392-8170-6F5E4D3C2B1A.local"
    _know(monkeypatch, {BROWSER_NAME: "192.0.2.10", other_name: "192.0.2.20"})

    def offer_with(*hosts):
        lines = [CANDIDATE, TCP_CANDIDATE]
        candidates = "".join(line.format(host) for line in lines for host in hosts)

        return (
            OFFER.format(candidates) + "m=video 9 UDP/TLS/RTP/SAVPF 96\r\n" + candidates
        )

    named_offer = offer_with(BROWSER_NAME, other_name)

    offer = asyncio.run(cpu._add_browser_addresses(named_offer))

    assert offer == offer_with(BROWSER_NAME, "192.0.2.10", other_name, "192.0.2.20")


def test_names_past_the_limit_are_not_looked_up(monkeypatch):
    gethostbyname = MagicMock(return_value="192.0.2.10")
    monkeypatch.setattr(socket, "gethostbyname", gethostbyname)
    names = [f"name-{number}.local" for number in range(cpu.MAX_BROWSER_NAMES + 1)]

    offer = asyncio.run(
        cpu._add_browser_addresses(OFFER.format("".join(map(CANDIDATE.format, names))))
    )

    looked_up = {call.args[0] for call in gethostbyname.call_args_list}
    assert looked_up == {"host.docker.internal", *names[:-1]}
    assert CANDIDATE.format(names[-1]) in offer


@pytest.mark.timeout(5)
def test_long_malformed_candidate_does_not_hold_the_session():
    offer = OFFER.format("a=candidate:" * 40_000 + "\r\n")

    assert asyncio.run(cpu._add_browser_addresses(offer)) == offer


def test_failed_lookup_keeps_the_offer(monkeypatch):
    failure = OSError(errno.EBUSY, "Device or resource busy")
    monkeypatch.setattr(socket, "gethostbyname", MagicMock(side_effect=failure))

    assert asyncio.run(cpu._add_browser_addresses(NAMED_OFFER)) == NAMED_OFFER


def test_slow_lookup_does_not_hold_the_session(monkeypatch):
    session_ended = threading.Event()
    answers = []

    def gethostbyname(name):
        session_ended.wait(timeout=5)
        answers.append(name)

        return "192.0.2.10"

    monkeypatch.setattr(socket, "gethostbyname", gethostbyname)
    monkeypatch.setattr(cpu, "ADDRESS_LOOKUP_TIMEOUT_SECONDS", 0.01)

    offer = asyncio.run(cpu._add_browser_addresses(NAMED_OFFER))

    answers_before_the_end = list(answers)
    session_ended.set()
    assert offer == NAMED_OFFER
    assert answers_before_the_end == []


def test_offer_with_addresses_only_needs_no_lookup(monkeypatch):
    gethostbyname = MagicMock()
    monkeypatch.setattr(socket, "gethostbyname", gethostbyname)
    offer = OFFER.format(CANDIDATE.format("192.0.2.10"))

    assert asyncio.run(cpu._add_browser_addresses(offer)) == offer
    gethostbyname.assert_not_called()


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
