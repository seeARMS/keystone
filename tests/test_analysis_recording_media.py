"""Local FFmpeg integration for video clock freshness and recovery."""

import asyncio
import os
import shutil
import signal
import sys
from types import SimpleNamespace

import pytest

from keystone.aiport_flv import FlvStreamRelay, _finish_flv_process


@pytest.mark.skipif(not shutil.which("ffmpeg") or not hasattr(signal, "SIGSTOP"), reason="requires FFmpeg and POSIX")
async def test_real_ffmpeg_pause_and_resume_invalidates_clock(monkeypatch):
    launch = asyncio.create_subprocess_exec
    processes = []

    async def synthetic(*_args, **kwargs):
        proc = await launch(
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-re", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=5",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-threads", "1",
            "-preset", "ultrafast", "-tune", "zerolatency", "-g", "5",
            "-c:a", "aac", "-f", "flv", "pipe:1", **kwargs,
        )
        processes.append(proc)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", synthetic)
    relay = FlvStreamRelay(ffmpeg_path="ffmpeg", device_id="SYNTHETIC", rtsp_url="rtsp://127.0.0.1/test")
    relay.subscribe_local()
    stopped = False
    try:
        async with asyncio.timeout(15):
            while relay.fresh_video_clocks() is None:
                await asyncio.sleep(.05)
        proc = processes[0]
        generation = relay.media_generation
        os.kill(proc.pid, signal.SIGSTOP)
        stopped = True
        await asyncio.sleep(4.0)
        assert relay.fresh_video_clocks() is None
        os.kill(proc.pid, signal.SIGCONT)
        stopped = False
        async with asyncio.timeout(10):
            while relay.fresh_video_clocks() is None:
                await asyncio.sleep(.05)
        assert relay.media_generation > generation
    finally:
        if stopped and processes and processes[0].returncode is None:
            os.kill(processes[0].pid, signal.SIGCONT)
        await relay.stop()
        assert all(proc.returncode is not None for proc in processes)


@pytest.mark.parametrize("already_exited", [False, True])
async def test_flv_process_cleanup_drains_pipes(already_exited):
    size = 4096 if already_exited else 4 * 1024 * 1024
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-c",
        f"import os; os.write(1, b'x' * {size}); os.write(2, b'finished')",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    assert await proc.stdout.read(1) == b"x"
    if already_exited:
        await asyncio.wait_for(proc.wait(), 5)
    stderr_task = asyncio.create_task(proc.stderr.read())
    await asyncio.wait_for(_finish_flv_process(proc, stderr_task), 6)
    assert proc.returncode is not None
    assert proc.stdout.at_eof() and proc.stderr.at_eof()
    assert proc._transport.is_closing()


async def test_flv_cleanup_propagates_cancellation_after_reaping():
    waiting = asyncio.Event()
    transport = SimpleNamespace(closed=False)

    def close():
        transport.closed = True

    transport.close = close

    class Process:
        stdout = None
        returncode = None
        _transport = transport

        def terminate(self):
            pass

        def kill(self):
            self.returncode = -9

        async def wait(self):
            waiting.set()
            if self.returncode is None:
                await asyncio.Event().wait()
            return self.returncode

    proc = Process()
    stderr = asyncio.create_task(asyncio.sleep(0))
    cleanup = asyncio.create_task(_finish_flv_process(proc, stderr))
    await asyncio.wait_for(waiting.wait(), 2)
    cleanup.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cleanup
    assert proc.returncode == -9
    assert transport.closed
    assert stderr.done()
