import asyncio
import os
import re
import socket
from concurrent.futures import Executor, ThreadPoolExecutor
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

# A browser has one name per network address, but an offer can hold any number of them.
MAX_BROWSER_NAMES = 8

# Without camera permission, a browser offers a random name instead of its address.
# The tokens before it are foundation, component, transport and priority, and aioice
# accepts the same names. `^` keeps the search fast on a long malformed line, and `.*`
# keeps the \r of a line that ends in CRLF.
NAMED_CANDIDATE = re.compile(
    r"^a=candidate:(?:\S+ ){4}([a-zA-Z0-9-]{1,63}\.local) .*$", re.MULTILINE
)


async def _look_up_address(name: str, *, executor: Executor) -> Optional[str]:
    """Return the IPv4 address the system's resolver has for a name, if any."""
    loop = asyncio.get_running_loop()
    lookup = loop.run_in_executor(executor, socket.gethostbyname, name)
    try:
        address = await asyncio.wait_for(lookup, timeout=ADDRESS_LOOKUP_TIMEOUT_SECONDS)
    except OSError:  # includes an unknown name and the timeout
        return None

    return address


async def _add_browser_addresses(sdp: str) -> str:
    """Add the browser's address next to each candidate that only has a name.

    This is a workaround for a local server in Docker Desktop on a Mac. aioice looks the
    names up by multicast, which doesn't leave a container's network. Docker Desktop's
    resolver knows them, and a browser on the computer that runs the container also
    answers at the Docker host's address. Hosted sessions don't run it.
    """
    browser_names = list(dict.fromkeys(NAMED_CANDIDATE.findall(sdp)))
    if not browser_names:
        return sdp

    # A slow resolver holds a thread long after the timeout. The loop's own threads
    # process the frames, and the loop waits for them when the session ends.
    names = [DOCKER_HOST_NAME, *browser_names[:MAX_BROWSER_NAMES]]
    executor = ThreadPoolExecutor(max_workers=len(names))
    lookups = [_look_up_address(name, executor=executor) for name in names]
    docker_host, *found = await asyncio.gather(*lookups)
    executor.shutdown(wait=False)

    addresses = dict(zip(browser_names, found))
    logger.info(
        "Browser names in the offer: %s, addresses found: %s, Docker host found: %s",
        len(browser_names),
        len(found) - found.count(None),
        docker_host is not None,
    )

    def add_addresses(candidate: re.Match) -> str:
        line, name = candidate.group(0, 1)
        known = dict.fromkeys(filter(None, (addresses.get(name), docker_host)))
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
        if (webrtc_request.api_key or "").startswith("wfgr_"):
            # A spawned CPU worker initializes its own queue and Redis client.
            from inference.usage_tracking.collector import usage_collector

            if not usage_collector.can_report_workflow_usage():
                send_answer(
                    WebRTCWorkerResult(
                        exception_type="WorkflowUsageReportingUnavailable",
                        error_message="Workflow usage reporting unavailable",
                    )
                )
                return
        asyncio.run(run_session())
        logger.info("WebRTC process terminated")
    except Exception:
        logger.exception("WebRTC worker process failed")
        answer_conn.close()
    finally:
        # Skip Python interpreter cleanup to avoid onnxruntime crash
        # on ARM64/Jetson during garbage collection at exit
        os._exit(0)
