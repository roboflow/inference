"""Short-lived media peers for Cloud Streaming. Imported only for video I/O."""

import asyncio
from urllib.parse import urlsplit

import aiohttp
from aiortc import RTCConfiguration, RTCRtpSender
from yarl import URL

from inference_sdk._cloud_ice import _MediaPeer
from inference_sdk.cloud_streaming import (
    CloudStreamingError,
    _Disconnected,
    _proxy_options,
)


async def _negotiate(peer: _MediaPeer, url: str) -> None:
    """Exchange a complete ICE offer using only the short-lived media grant."""
    try:
        target = urlsplit(url)
        if (
            target.scheme != "https"
            or not target.hostname
            or target.username is not None
        ):
            raise ValueError
    except (ValueError, TypeError):
        raise CloudStreamingError("Invalid media grant URL") from None

    try:
        async with asyncio.timeout(20):
            await peer.setLocalDescription(await peer.createOffer())
            async with aiohttp.request(
                "POST",
                URL(url, encoded=True),
                data=peer.localDescription.sdp,
                headers={"Content-Type": "application/sdp"},
                allow_redirects=False,
                **await _proxy_options(url),
            ) as response:
                if response.status not in (200, 201):
                    raise CloudStreamingError(
                        f"Media negotiation failed (HTTP {response.status})",
                        status_code=response.status,
                    )

                answer = await response.text()

            await peer._answer(answer)
    except CloudStreamingError:
        raise
    except (aiohttp.ClientError, OSError):
        # Transport exceptions can contain the signed grant URL.
        raise _Disconnected("Media negotiation interrupted") from None
    except Exception:
        raise CloudStreamingError("Media negotiation failed") from None


def _peer() -> _MediaPeer:
    peer = _MediaPeer(RTCConfiguration(iceServers=[]))
    return peer


async def _publish(peer: _MediaPeer, source, url: str) -> None:
    await source.configure_peer_connection(peer)
    video = peer.getTransceivers()[0]
    video.direction = "sendonly"
    codecs = RTCRtpSender.getCapabilities("video").codecs
    video.setCodecPreferences(
        sorted(codecs, key=lambda c: c.mimeType.lower() != "video/h264")
    )
    await _negotiate(peer, url)


async def _play(peer: _MediaPeer, url: str):
    video = peer.addTransceiver("video", direction="recvonly")
    await _negotiate(peer, url)
    track = video.receiver.track
    if track is None:
        raise CloudStreamingError("No output video track was negotiated")

    return track


async def _connected(peer: _MediaPeer) -> None:
    try:
        async with asyncio.timeout(25):
            while peer.connectionState not in ("connected", "closed", "failed"):
                await asyncio.sleep(0.1)
    except TimeoutError:
        raise CloudStreamingError("Webcam publisher connection timed out") from None

    if peer.connectionState != "connected":
        raise CloudStreamingError("Webcam publisher failed to connect")


async def _monitor(peer: _MediaPeer) -> None:
    while peer.connectionState == "connected":
        # aiortc can clear the sender track before the next monitor tick.
        if not any(
            sender.track is not None and sender.track.readyState == "live"
            for sender in peer.getSenders()
        ):
            raise CloudStreamingError("Webcam capture ended")

        await asyncio.sleep(1)

    raise CloudStreamingError("Webcam publisher disconnected")
