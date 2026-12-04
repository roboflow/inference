"""Bound asynchronous teardown and abort only a peer's owned ICE transports."""

import asyncio
from typing import Any, Awaitable, Callable, Optional

from inference_sdk.utils.logging import get_logger

logger = get_logger("webrtc.cleanup")


def _abort_peer_transports(peer: Any) -> None:
    """Abort unique transports reachable through this peer's ICE connections.

    aiortc exposes the SCTP/transceiver transports publicly, but aioice exposes
    protocols only through its connection. A TURN wrapper owns a UDP or TCP
    carrier rather than exposing abort itself. Keep those private compatibility
    boundaries here; never search a loop or the process for unrelated sockets.
    """
    try:
        from aioice.turn import (
            TurnClientTcpProtocol,
            TurnClientUdpProtocol,
            TurnTransport,
        )
    except ImportError:
        logger.warning(
            "WebRTC ICE transport abort is unavailable with this aioice version",
            exc_info=True,
        )
        return

    sctp = getattr(peer, "sctp", None)
    dtls_transports = [getattr(sctp, "transport", None)]

    get_transceivers = getattr(peer, "getTransceivers", None)
    if callable(get_transceivers):
        for transceiver in get_transceivers():
            receiver = getattr(transceiver, "receiver", None)
            dtls_transports.append(getattr(receiver, "transport", None))

    seen = set()
    for dtls in dtls_transports:
        ice = getattr(dtls, "transport", None)
        connection = getattr(ice, "_connection", None)
        protocols = getattr(connection, "_protocols", None) or ()
        for protocol in tuple(protocols):
            transport = getattr(protocol, "transport", None)
            if transport is None:
                continue
            try:
                if isinstance(transport, TurnTransport):
                    inner = getattr(transport, "_TurnTransport__inner_protocol", None)
                    if not isinstance(
                        inner, (TurnClientUdpProtocol, TurnClientTcpProtocol)
                    ):
                        logger.warning("Unsupported WebRTC TURN transport layout")
                        continue
                    transport = inner.transport
                if id(transport) in seen:
                    continue
                seen.add(id(transport))
                transport.abort()
            except Exception:
                # One failing socket must not strand the rest of this peer.
                logger.warning("Failed to abort a WebRTC ICE transport", exc_info=True)


def _remember_cleanup_error(
    first: Optional[BaseException], error: BaseException, *, phase: str
) -> BaseException:
    """Retain the first failure and log later failures without replacing it."""
    if first is None:
        return error
    logger.error(
        "Additional WebRTC %s cleanup failure",
        phase,
        exc_info=(type(error), error, error.__traceback__),
    )
    return first


async def _await_cleanup(
    operation: Awaitable[None],
    *,
    timeout: float,
    cancel_timeout: float,
    phase: str,
    on_timeout: Optional[Callable[[], None]] = None,
    raise_task_error: bool = True,
) -> None:
    """Bound the wait and let the operation's owner report its result when asked."""
    task = asyncio.ensure_future(operation)
    try:
        done, _ = await asyncio.wait({task}, timeout=timeout)
        if not done and on_timeout is not None:
            logger.warning(
                "WebRTC %s exceeded cleanup grace; aborting owned ICE", phase
            )
            on_timeout()
            # Let real connection_lost callbacks finish the existing close task.
            # Cancelling it first can poison aiortc's shared close future.
            done, _ = await asyncio.wait({task}, timeout=cancel_timeout)

        if not done:
            raise TimeoutError(f"WebRTC {phase} cleanup timed out")

        if raise_task_error:
            task.result()
        elif not task.cancelled():
            task.exception()
    finally:
        if not task.done():
            task.cancel()
            done, _ = await asyncio.wait({task}, timeout=cancel_timeout)
            if not done:
                logger.error("WebRTC %s task did not respond to cancellation", phase)
            elif not task.cancelled():
                # Retrieve any secondary error without masking the primary one.
                error = task.exception()
                if error is not None:
                    logger.error(
                        "WebRTC %s task failed during cancellation",
                        phase,
                        exc_info=(type(error), error, error.__traceback__),
                    )
