"""Adapt a single video peer to the Cloud Streaming relay's passive ICE-TCP.

aioice only pairs UDP candidates. Public MediaMTX ingress exposes TCP 8189.
A loopback socket translates datagram boundaries to RFC 4571 length prefixes.
ICE checks, DTLS and SRTP still run end to end in aiortc and the relay.
"""

import asyncio
import ipaddress

from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc.sdp import candidate_from_sdp


def _candidates(sdp: str):
    for line in sdp.splitlines():
        if line.startswith("a=candidate:"):
            yield candidate_from_sdp(line[len("a=candidate:") :])


def _relay_targets(sdp: str) -> list[str]:
    hosts = []
    for candidate in _candidates(sdp):
        if (
            candidate.protocol.lower() != "tcp"
            or candidate.tcpType != "passive"
            or candidate.port != 8189
        ):
            continue

        try:
            address = ipaddress.ip_address(candidate.ip)
        except ValueError:
            continue

        if address.is_global and not address.is_multicast and str(address) not in hosts:
            hosts.append(str(address))

    return hosts


class _Framer(asyncio.DatagramProtocol):
    """Relay only the offering peer's packets, with bounded buffering."""

    def __init__(self, writer, *, allowed):
        self._allowed = allowed
        self._writer = writer
        self._sender = None

    def datagram_received(self, data, addr):
        if self._sender is None and addr in self._allowed:
            self._sender = addr

        if addr != self._sender or self._writer.is_closing():
            return

        if self._writer.transport.get_write_buffer_size() > 256 * 1024:
            return

        self._writer.write(len(data).to_bytes(2, "big") + data)

    async def _receive(self, reader, *, transport):
        try:
            while True:
                size = int.from_bytes(await reader.readexactly(2), "big")
                if size > 65507:
                    break

                packet = await reader.readexactly(size)
                if self._sender and size:
                    transport.sendto(packet, self._sender)
        except (EOFError, OSError):
            pass
        finally:
            transport.close()
            self._writer.close()


class _MediaPeer(RTCPeerConnection):
    """Own both transports for the lifetime of one WHIP or WHEP peer."""

    _bridge = None

    async def _answer(self, sdp: str) -> None:
        for host in _relay_targets(sdp):
            try:
                reader, writer = await asyncio.wait_for(
                    asyncio.open_connection(host, 8189), timeout=4
                )
            except OSError:
                continue

            try:
                allowed = {
                    (c.ip, c.port)
                    for c in _candidates(self.localDescription.sdp)
                    if c.protocol.lower() == "udp"
                }
                framer = _Framer(writer, allowed=allowed)
                (
                    transport,
                    _,
                ) = await asyncio.get_running_loop().create_datagram_endpoint(
                    lambda: framer, local_addr=("127.0.0.1", 0)
                )
            except BaseException:
                writer.close()
                raise

            task = asyncio.create_task(framer._receive(reader, transport=transport))
            self._bridge = (transport, writer, task)
            port = transport.get_extra_info("sockname")[1]
            # The SDK creates one video-only, RTCP-multiplexed media section.
            lines = [
                line
                for line in sdp.splitlines()
                if not line.startswith(("a=candidate:", "a=end-of-candidates"))
            ]
            lines.extend(
                [
                    f"a=candidate:1 1 udp 2130706431 127.0.0.1 {port} typ host",
                    "a=end-of-candidates",
                    "",
                ]
            )
            sdp = "\r\n".join(lines)
            break

        await self.setRemoteDescription(RTCSessionDescription(sdp=sdp, type="answer"))

    async def close(self) -> None:
        """Close the media peer and any local datagram framing resources."""
        try:
            await super().close()
        finally:
            if self._bridge is not None:
                transport, writer, task = self._bridge
                self._bridge = None
                transport.close()
                writer.close()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
