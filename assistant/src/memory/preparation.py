"""Join request-local CPU recall and physical model loading before first inference."""
import asyncio


async def prepare_turn(ctx, load, recall):
    # Neither worker acquires the other's lock. Never leave a loading worker
    # alive after releasing the logical generation slot, even if cancelled.
    jobs = [asyncio.create_task(asyncio.to_thread(fn)) for fn in (load, recall)]
    joined = asyncio.gather(*jobs, return_exceptions=True)
    try:
        loaded, memory = await asyncio.shield(joined)
    except asyncio.CancelledError:
        ctx.cancel_event.set()
        await joined
        raise
    if ctx.cancel_event.is_set():
        return None
    if isinstance(loaded, BaseException):
        raise loaded
    if isinstance(memory, BaseException):
        raise memory
    return memory


def recall_skip_reason(ctx):
    if ctx.cancel_event.is_set():
        return "cancelled"
    if not ctx.extended_rag:
        return "extended_rag_disabled"
    return None
