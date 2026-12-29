import asyncio
import os
import re
import socket
from multiprocessing.connection import Connection
from typing import Optional

from inference.core import logger
from inference.core.env import WEBRTC_MODAL_WATCHDOG_TIMEMOUT
from inference.core.interfaces.webrtc_worker.entities import (
    WebRTCWorkerRequest,
    WebRTCWorkerResult,
)
from inference.core.interfaces.webrtc_worker.watchdog import Watchdog
from inference.core.interfaces.webrtc_worker.webrtc import (
    init_rtc_peer_connection_with_loop,
)

# The computer that runs the container, as Docker Desktop names it.
DOCKER_HOST_NAME = "host.docker.internal"

# Some resolvers take many seconds to say that they don't know a name.
ADDRESS_LOOKUP_TIMEOUT_SECONDS = 1.0

# Without camera permission, a browser offers a random name instead of its address.
NAMED_CANDIDATE = re.compile(r"a=candidate:(?:\S+ ){4}([\da-f-]{36}\.local) .*")


async def _look_up_address(name: str) -> Optional[str]:
    """Return the IPv4 address the system's resolver has for a name, if any."""
    lookup = asyncio.get_running_loop().getaddrinfo(name, None, family=socket.AF_INET)
    try:
        results = await asyncio.wait_for(lookup, timeout=ADDRESS_LOOKUP_TIMEOUT_SECONDS)
    except OSError:  # includes an unknown name and the timeout
        return None

    address = results[0][4][0]

    return address


async def _add_browser_addresses(sdp: str) -> str:
    """Add the browser's address next to each candidate that only has a name.

    aioice looks the names up by multicast, which doesn't leave a container's network.
    Docker Desktop's resolver knows them, and a browser on the computer that runs the
    container also answers at the Docker host's address.
    """
    browser_names = set(NAMED_CANDIDATE.findall(sdp))
    if not browser_names:
        return sdp

    names = [DOCKER_HOST_NAME, *browser_names]
    addresses = dict(zip(names, await asyncio.gather(*map(_look_up_address, names))))

    def add_addresses(candidate: re.Match) -> str:
        line, name = candidate.group(0, 1)
        known = filter(None, (addresses[name], addresses[DOCKER_HOST_NAME]))
        lines = "\n".join([line, *(line.replace(name, address) for address in known)])

        return lines

    extended_sdp = NAMED_CANDIDATE.sub(add_addresses, sdp)

    return extended_sdp


def rtc_peer_connection_process(
    webrtc_request: WebRTCWorkerRequest,
    answer_conn: Connection,
):
    def send_answer(obj: WebRTCWorkerResult):
        answer_conn.send(obj)
        answer_conn.close()

    watchdog = Watchdog(
        api_key=webrtc_request.api_key,
        timeout_seconds=WEBRTC_MODAL_WATCHDOG_TIMEMOUT,
    )

    async def run_session():
        offer = webrtc_request.webrtc_offer
        offer.sdp = await _add_browser_addresses(offer.sdp)

        await init_rtc_peer_connection_with_loop(
            webrtc_request=webrtc_request,
            send_answer=send_answer,
            heartbeat_callback=watchdog.heartbeat,
        )

    try:
        asyncio.run(run_session())
        logger.info("WebRTC process terminated")
    except Exception:
        logger.exception("WebRTC worker process failed")
        answer_conn.close()
    finally:
        # Skip Python interpreter cleanup to avoid onnxruntime crash
        # on ARM64/Jetson during garbage collection at exit
        os._exit(0)
