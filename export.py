import os
import shutil
import subprocess
import sys
import tempfile
import time

from models import *
from settings import *


def same_export_path(first, second):
    """Match normalized names, links and (where available) filesystem identities."""
    if not first or not second:
        return False
    if os.path.normcase(os.path.realpath(first)) == os.path.normcase(os.path.realpath(second)):
        return True
    try:
        return os.path.samefile(first, second)
    except FileNotFoundError:
        return False


def check_export_paths(source, final, video_only=None):
    if same_export_path(source, final):
        raise ValueError("导出位置不能覆盖当前导入的原视频，请另存为新文件。")
    if os.path.isdir(final):
        raise IsADirectoryError(f"导出位置是目录：{final}")
    if video_only is not None:
        if not video_only or same_export_path(source, video_only) or same_export_path(final, video_only):
            raise ValueError("临时视频路径必须与原视频和导出位置分开。")


def _new_temp(final_path, prefix):
    directory = os.path.dirname(os.path.abspath(final_path))
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"保存目录不存在：{directory}")
    fd, path = tempfile.mkstemp(prefix=prefix, suffix=".mp4", dir=directory)
    os.close(fd)
    return path


def export_temp_path(final_path):
    return _new_temp(final_path, "mt5_overlay_")


def remove_export_temp(path):
    if path:
        try:
            os.remove(path)
        except OSError:
            pass


def _require_video(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"临时视频不存在：{path}")
    if not os.path.getsize(path):
        raise ValueError(f"临时视频为空：{path}")


def finalize_export_file(temp_path, final_path):
    _require_video(temp_path)
    if not same_export_path(temp_path, final_path):
        # Both temporary files live beside the output. Never unlink the old file first.
        os.replace(temp_path, final_path)
    return final_path


def ffmpeg_executable():
    candidates = []
    bundled_dir = getattr(sys, "_MEIPASS", None)
    if bundled_dir:
        candidates.append(os.path.join(bundled_dir, "ffmpeg.exe" if os.name == "nt" else "ffmpeg"))
    exe_dir = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else None
    if exe_dir:
        candidates.append(os.path.join(exe_dir, "ffmpeg.exe" if os.name == "nt" else "ffmpeg"))
    env_path = shutil.which("ffmpeg")
    if env_path:
        candidates.append(env_path)
    try:
        import imageio_ffmpeg

        candidates.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


def ffplay_executable():
    name = "ffplay.exe" if os.name == "nt" else "ffplay"
    candidates = []
    bundled_dir = getattr(sys, "_MEIPASS", None)
    if bundled_dir:
        candidates.append(os.path.join(bundled_dir, name))
    if getattr(sys, "frozen", False):
        candidates.append(os.path.join(os.path.dirname(sys.executable), name))
    candidates.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), name))
    env_path = shutil.which("ffplay")
    if env_path:
        candidates.append(env_path)
    ffmpeg = ffmpeg_executable()
    if ffmpeg:
        candidates.append(os.path.join(os.path.dirname(ffmpeg), name))
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


def _ffmpeg_run(args, timeout_sec=20):
    ffmpeg = ffmpeg_executable()
    if not ffmpeg:
        return None
    command = [ffmpeg] + list(args)
    try:
        return subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False, timeout=timeout_sec)
    except Exception:
        return None


def available_ffmpeg_encoders():
    cache = getattr(available_ffmpeg_encoders, "_cache", None)
    if cache is not None:
        return cache
    result = _ffmpeg_run(["-hide_banner", "-encoders"])
    encoders = set()
    if result and result.returncode == 0:
        for line in (result.stdout or "").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0][:1] in {"V", "A", "S", "."}:
                name = parts[1].strip()
                if name:
                    encoders.add(name)
    available_ffmpeg_encoders._cache = encoders
    return encoders


def choose_export_video_encoder():
    encoders = available_ffmpeg_encoders()
    if not encoders:
        return None
    for encoder in EXPORT_ENCODER_PRIORITY:
        if encoder in encoders:
            if encoder != "libx264" and not EXPORT_GPU_PREFERRED:
                continue
            return encoder
    return None


def build_video_encode_args(video_encoder):
    encoder = str(video_encoder or "").strip()
    if not encoder:
        return ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium"]
    if encoder == "h264_nvenc":
        return [
            "-c:v",
            "h264_nvenc",
            "-preset",
            str(EXPORT_NVENC_PRESET),
            "-tune",
            str(EXPORT_NVENC_TUNE),
            "-rc",
            "constqp",
            "-qp",
            str(EXPORT_NVENC_QP),
            "-zerolatency",
            "1",
            "-pix_fmt",
            "yuv420p",
        ]
    if encoder == "h264_amf":
        return ["-c:v", "h264_amf", "-quality", "quality", "-pix_fmt", "yuv420p"]
    if encoder == "h264_qsv":
        return ["-c:v", "h264_qsv", "-preset", "medium", "-pix_fmt", "yuv420p"]
    return ["-c:v", encoder, "-pix_fmt", "yuv420p", "-preset", "medium"]


def export_runtime_info():
    encoder = choose_export_video_encoder()
    return {
        "ffmpeg": ffmpeg_executable(),
        "encoders": sorted(available_ffmpeg_encoders()),
        "selected_encoder": encoder or "cv2_mp4v",
        "gpu_preferred": bool(EXPORT_GPU_PREFERRED),
    }


class FFMpegVideoWriter:
    def __init__(self, output_path, fps, size, video_encoder=None):
        self.output_path = os.path.abspath(str(output_path or ""))
        self.fps = float(parse_float(fps, 30.0) or 30.0)
        width, height = size
        self.size = (int(width), int(height))
        self.video_encoder = video_encoder or choose_export_video_encoder()
        self.process = None
        self.stderr_text = ""
        self._open()

    def _open(self):
        ffmpeg = ffmpeg_executable()
        if not ffmpeg:
            raise FileNotFoundError("未找到 ffmpeg，无法使用硬件编码导出。")
        width, height = self.size
        command = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{self.fps:.6f}",
            "-i",
            "-",
        ]
        command.extend(build_video_encode_args(self.video_encoder))
        command.extend(
            [
                "-movflags",
                "+faststart",
                self.output_path,
            ]
        )
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=max(0, int(EXPORT_FFMPEG_STDIN_BUFSIZE)),
        )

    def isOpened(self):
        return self.process is not None and self.process.stdin is not None and self.process.poll() is None

    def write(self, frame):
        if not self.isOpened():
            raise RuntimeError("FFmpeg 视频写入器没有处于可写状态。")
        height, width = frame.shape[:2]
        if (width, height) != self.size:
            raise ValueError(f"写入帧尺寸不匹配：期望 {self.size}，实际 {(width, height)}")
        try:
            self.process.stdin.write(frame.tobytes())
        except Exception as exc:
            raise RuntimeError("向 FFmpeg 写入视频帧失败。") from exc

    def release(self):
        process = self.process
        if process is None:
            return
        self.process = None
        try:
            # communicate flushes and closes stdin itself. Closing it first can
            # cause a flush of a closed handle and kill a healthy encoder.
            try:
                _, stderr = process.communicate(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                _, stderr = process.communicate()
            self.stderr_text = stderr.decode("utf-8", errors="replace") if isinstance(stderr, bytes) else (stderr or "")
        finally:
            self.returncode = process.returncode


def ffprobe_executable():
    name = "ffprobe.exe" if os.name == "nt" else "ffprobe"
    candidates = []
    bundled_dir = getattr(sys, "_MEIPASS", None)
    if bundled_dir:
        candidates.append(os.path.join(bundled_dir, name))
    if getattr(sys, "frozen", False):
        candidates.append(os.path.join(os.path.dirname(sys.executable), name))
    env_path = shutil.which("ffprobe")
    if env_path:
        candidates.append(env_path)
    ffmpeg = ffmpeg_executable()
    if ffmpeg:
        candidates.append(os.path.join(os.path.dirname(ffmpeg), name))
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


def source_has_audio_stream(source_video_path):
    source_video_path = os.path.abspath(str(source_video_path or ""))
    if not os.path.exists(source_video_path):
        return False
    ffprobe = ffprobe_executable()
    if not ffprobe:
        return None
    command = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_type",
        "-of",
        "csv=p=0",
        source_video_path,
    ]
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False, timeout=20)
    except Exception:
        return None
    if result.returncode != 0:
        return None
    stdout = getattr(result, "stdout", None)
    if stdout is None:
        return None
    return "audio" in (stdout or "").lower()


def _run_audio_mux(command, on_wait, should_cancel):
    if on_wait is None and should_cancel is None:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        return result.returncode, result.stderr

    # Polling a pipe without reading stderr can block ffmpeg indefinitely.
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=errors)
        try:
            while process.poll() is None:
                if (on_wait and on_wait() is False) or (should_cancel and should_cancel()):
                    return None, ""
                time.sleep(0.1)
            errors.seek(0)
            return process.returncode, errors.read().decode("utf-8", errors="replace")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


def mux_original_audio(
    video_only_path,
    source_video_path,
    final_path,
    start_sec=0.0,
    duration_sec=None,
    on_wait=None,
    should_cancel=None,
):
    video_only_path = os.path.abspath(video_only_path)
    source_video_path = os.path.abspath(source_video_path) if source_video_path else ""
    final_path = os.path.abspath(final_path)
    check_export_paths(source_video_path, final_path, video_only_path)
    _require_video(video_only_path)

    def silent(reason):
        check_export_paths(source_video_path, final_path, video_only_path)
        finalize_export_file(video_only_path, final_path)
        return False, f"{reason}，已导出无声视频。"

    if should_cancel and should_cancel():
        return silent("音频合并已取消")
    if not os.path.isfile(source_video_path):
        return silent("原视频不存在")
    ffmpeg = ffmpeg_executable()
    if not ffmpeg:
        return silent("未找到 ffmpeg")
    has_audio = source_has_audio_stream(source_video_path)
    if has_audio is False:
        return silent("原视频没有音轨")

    mux_path = None
    try:
        # Keep all file commits outside this catch: a failed replace must leave
        # the original silent render available for recovery.
        try:
            mux_path = _new_temp(final_path, "mt5_overlay_audio_")
            command = [
                ffmpeg, "-y", "-loglevel", "error", "-i", video_only_path,
                "-ss", f"{max(0.0, parse_float(start_sec, 0.0) or 0.0):.6f}",
                "-i", source_video_path,
            ]
            duration = parse_float(duration_sec)
            if duration is not None and duration > 0:
                command.extend(["-t", f"{duration:.6f}"])
            # Without ffprobe, require audio so a missing track triggers fallback.
            # Avoid -shortest: AAC can end slightly before the last video frame.
            command.extend([
                "-map", "0:v:0", "-map", "1:a:0?" if has_audio else "1:a:0",
                "-c:v", "copy", "-c:a", "aac", mux_path,
            ])
            code, error = _run_audio_mux(command, on_wait, should_cancel)
            if code == 0:
                _require_video(mux_path)
        except Exception as exc:
            return silent(f"音频合并失败：{exc}")
        if code is None or (should_cancel and should_cancel()):
            return silent("音频合并已取消")
        if code != 0:
            return silent(f"音频合并失败：{(error or '').strip()}")
        check_export_paths(source_video_path, final_path, video_only_path)
        finalize_export_file(mux_path, final_path)
        remove_export_temp(video_only_path)
        return True, ""
    finally:
        remove_export_temp(mux_path)


def normalize_export_path(path):
    root, ext = os.path.splitext(str(path))
    if not ext:
        return f"{path}.mp4"
    if ext.lower() != ".mp4":
        return f"{root}.mp4"
    return str(path)

