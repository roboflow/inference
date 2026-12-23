# SAM video tracking episodes

SAM 2 Video and SAM 3 Video each keep an independent tracking episode for every
source. Tracker IDs are local to an episode. Use the source ID, episode ID and
tracker ID together when correlating objects across frames.

Subscribe to a step such as `$steps.sam_video.events.session_exhausted` and
bind `$event.episode_id` in the handler. Each event carries `source_id`,
`episode_id`, `reason` (strings) and `episode_frame` (a one-based integer
count of successful backend frames). The member index identifies the frame
that caused the change, even for interleaved streams in one batch.

| Shared contract | When emitted | Episode reported |
| --- | --- | --- |
| `sam_video/session_reset@v1` | A successful frame replaces or clears an existing episode | Previous episode and its final frame count |
| `sam_video/session_started@v1` | First successful backend frame after seeding | New episode, frame 1 |
| `sam_video/session_exhausted@v1` | Last successful frame allowed by a finite budget | Current episode, frame equal to the budget |

Events occur in table order per member. A one-frame episode can start and
exhaust its budget on the same frame. The exhaustion reason is
`max_session_frames`. A reset reason is `reset_source`, `connection_generation`,
`session_limit`, `configuration`, `resolution`, `frame_rollback` or `reprompt`.
A start uses the reset reason when it occurs on that frame, otherwise `seed`.
Unseeded sources emit no start. Out-of-band cleanup and failed frames emit
no lifecycle notifications.

The default `error` policy refuses the next frame that would exceed the
budget. A scheduled visual re-prompt can start a fresh episode. With
`restart`, concept prompts can seed immediately. Visual mode returns empty
predictions until it gets new prompts. An asynchronous handler can finish
after the next frame arrives. Use `restart` for uninterrupted processing
when that delay is possible.

A changed connection generation on the matching source sample invalidates
only that source's SAM history, including a stopped or expired episode.
An absent generation leaves existing history intact. Explicit
`reset_source=true` takes precedence. Neither operation clears engine-managed
state or the model cache.
