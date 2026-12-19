import os
import subprocess
import time

import cv2

from export import ffplay_executable
from models import parse_float, safe_nonnegative_int, timed_interval_due


class PlaybackMixin:
    def toggle_play(self):
        if self.capture is None:
            return
        self.playing = not self.playing
        if self.playing:
            if self.is_at_playback_end():
                self._seek_and_read(0)
            self.playback_start_frame = safe_nonnegative_int(self.current_frame_index)
            self.playback_started_at = time.monotonic()
            self.start_preview_audio()
            self._tick_playback()
            self.status_var.set("正在播放。")
        else:
            self.stop_playback()
            self.status_var.set("已暂停。")

    def stop_playback(self, reset=False):
        self.playing = False
        self.playback_started_at = None
        self.stop_preview_audio()
        if self.after_job is not None:
            try:
                self.after_cancel(self.after_job)
            except Exception:
                pass
        self.after_job = None
        if reset and self.capture is not None:
            self._seek_and_read(0, run_ocr=False)
            self._sync_slider()
            self.redraw()

    def is_at_playback_end(self):
        frame_count = safe_nonnegative_int(self.frame_count)
        if frame_count <= 0:
            return False
        return safe_nonnegative_int(self.current_frame_index) >= frame_count - 1

    def start_preview_audio(self):
        self.stop_preview_audio()
        if not self.video_path:
            return False
        player = ffplay_executable()
        if not player:
            return False
        command = [
            player,
            "-nodisp",
            "-autoexit",
            "-loglevel",
            "quiet",
            "-ss",
            f"{max(0.0, self.current_time_sec()):.6f}",
            "-i",
            self.video_path,
        ]
        try:
            creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            self.audio_process = subprocess.Popen(
                command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
            )
            return True
        except Exception:
            self.audio_process = None
            return False

    def stop_preview_audio(self):
        process = getattr(self, "audio_process", None)
        self.audio_process = None
        if process is None:
            return
        try:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=0.5)
                except Exception:
                    process.kill()
        except Exception:
            pass

    def _tick_playback(self):
        if not self.playing or self.capture is None:
            return
        fps = max(1.0, parse_float(self.fps, 1.0) or 1.0)
        frame_count = safe_nonnegative_int(self.frame_count)
        if frame_count and self.current_frame_index + 1 >= frame_count:
            self.stop_playback()
            self.status_var.set("播放结束。再次点击播放会从头开始。")
            return

        if self.playback_started_at is None:
            self.playback_started_at = time.monotonic()
            self.playback_start_frame = safe_nonnegative_int(self.current_frame_index)
        elapsed = max(0.0, time.monotonic() - self.playback_started_at)
        low_latency = self.preview_mode_var.get() != "平滑画面"
        target_frame = self.current_frame_index + 1
        if low_latency:
            target_frame = self.playback_start_frame + max(1, int(round(elapsed * fps)))
            if frame_count > 0:
                target_frame = min(target_frame, frame_count - 1)
        if low_latency and target_frame > self.current_frame_index + 1:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
            next_index = target_frame
        else:
            next_index = self.current_frame_index + 1

        ok, frame = self.capture.read()
        if not ok or frame is None:
            self.stop_playback()
            self.status_var.set("播放结束。再次点击播放会从头开始。")
            return

        self.current_frame_index = next_index
        self.current_frame_bgr = frame
        if not self.sync_market_from_current_frame_lightweight(force=True):
            self.sync_market_from_current_frame_realtime(force=True, sync_axis=True)
        self.frame_var.set(f"{self.format_time(self.current_time_sec())} / {self.format_time(self.duration_sec)}")
        if self.current_frame_index % max(1, int(fps // 10)) == 0:
            self._sync_slider()
            self.refresh_calc_check()
            self.refresh_selected_label()
            self.refresh_line_list()
        self.redraw()
        current_video_time = self.current_frame_index / fps
        target_elapsed = max(0.0, current_video_time - (self.playback_start_frame / fps))
        if low_latency:
            delay = max(1, int((target_elapsed - elapsed) * 1000))
        else:
            delay = max(1, int(1000 / fps))
        delay = min(delay, max(1, int(1000 / fps)))
        self.after_job = self.after(delay, self._tick_playback)
