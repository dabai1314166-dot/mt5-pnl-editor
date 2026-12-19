"""Video export lifecycle. The editor passes its current writer and mux hooks."""

import os
from contextlib import ExitStack

import cv2

from export import check_export_paths, remove_export_temp
from models import capture_metadata


def _read_first(cap, start_frame):
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    ok, frame = cap.read()
    return frame if ok else None


def _render(app, source, temp, capture, resources, choose_encoder, ffmpeg_writer, ocr_info):
    meta = capture_metadata(capture, fallback_fps=app.fps, fallback_frame_count=app.frame_count)
    fps, count = meta["fps"], meta["frame_count"]
    duration = meta["duration_sec"] or app.duration_sec
    start, end = app.export_time_range(duration)
    if end <= start:
        raise ValueError("导出结束时间必须大于开始时间。")
    first = round(start * fps)
    total = round(end * fps) - first
    frame = _read_first(capture, first)
    if frame is None or total <= 0:
        return 0, start, 0
    size = int(frame.shape[1]), int(frame.shape[0])
    if min(size) <= 0:
        raise ValueError("视频尺寸读取失败，无法创建导出视频。")

    try:
        app.export_ocr_provider = str(ocr_info().get("provider") or "")
    except Exception:
        app.export_ocr_provider = ""

    app.fill_missing_item_keyframes_from_global(refresh=False)
    app.fill_missing_activation_keyframes_for_export(start, end, fps, count, duration)
    app.prepare_export_item_activation_times(duration)

    def write_frames(writer):
        try:
            return app._run_export_frame_loop(capture, writer, frame, first, count, total, fps, size)
        finally:
            writer.release()

    def write_mp4v():
        app.export_video_encoder = "mp4v"
        writer = cv2.VideoWriter(temp, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not writer.isOpened():
            writer.release()
            message = "无法创建导出视频。请确认保存目录可写。"
            if encoder_error:
                message += f"\n\n硬件编码失败：{encoder_error}"
            raise OSError(message)
        return write_frames(writer)

    writer = None
    encoder_error = ""
    try:
        encoder = choose_encoder()
        if encoder:
            writer = ffmpeg_writer(temp, fps, size, video_encoder=encoder)
            app.export_video_encoder = encoder
    except Exception as exc:
        encoder_error = str(exc)

    if writer is not None:
        try:
            written = write_frames(writer)
            if written and getattr(writer, "returncode", 0):
                raise RuntimeError(getattr(writer, "stderr_text", "") or "FFmpeg 编码失败。")
            return written, start, written / fps
        except Exception as exc:
            if app.export_cancel_requested:
                raise
            encoder_error = str(exc)
        app.status_var.set("硬件编码写入失败，正在切换兼容模式重试...")
        if app.pump_export_ui() is False or app.export_cancel_requested:
            app.export_cancel_requested = True
            return 0, start, 0
        resources.close()
        capture = cv2.VideoCapture(source)
        resources.callback(capture.release)
        if not capture.isOpened():
            raise OSError("无法重新打开视频。")
        frame = _read_first(capture, first)
        if frame is None:
            return 0, start, 0
        frame = app._ensure_export_frame_size(frame, size)

    written = write_mp4v()
    return written, start, written / fps


def _save(app, temp, source, final, start, duration, mux, finalize):
    check_export_paths(source, final, temp)
    app.status_var.set("正在合并原视频声音...")
    if app.pump_export_ui() is False:
        app.export_cancel_requested = True
    try:
        _, note = mux(
            temp, source, final, start_sec=start, duration_sec=duration,
            on_wait=app.pump_export_ui, should_cancel=lambda: app.export_cancel_requested,
        )
        return note
    except (OSError, ValueError):
        # The mux helper already handles ffmpeg errors. Preserve the render
        # on a path conflict or a failed commit, including during cancellation.
        raise
    except Exception as exc:
        check_export_paths(source, final, temp)
        finalize(temp, final)
        return f"音频合并失败，已导出无声视频。{exc}"


def run_export_job(app, source, final, *, dialogs, temp_path, choose_encoder,
                   ffmpeg_writer, ocr_info, mux, finalize):
    temp = None
    app.is_exporting = True
    app.export_cancel_requested = False
    try:
        with ExitStack() as resources:
            capture = cv2.VideoCapture(source)
            resources.callback(capture.release)
            if not capture.isOpened():
                raise OSError("无法重新打开视频。")
            try:
                candidate = temp_path(final)
            except OSError as exc:
                raise OSError(f"无法创建临时导出文件。\n{exc}") from exc
            # Only take cleanup ownership once the path is known to be separate.
            check_export_paths(source, final, candidate)
            temp = candidate
            written, start, duration = _render(
                app, source, temp, capture, resources, choose_encoder, ffmpeg_writer, ocr_info,
            )

        if not written:
            if app.export_cancel_requested:
                message = "导出已取消，没有生成有效视频。"
                app.status_var.set(message)
                dialogs.showinfo("导出已取消", message)
                return
            raise ValueError("没有读取到有效视频帧，请检查导出范围或视频文件。")

        cancelled = app.export_cancel_requested
        # Rendering can be stopped independently of muxing the completed frames.
        app.export_cancel_requested = False
        try:
            note = _save(app, temp, source, final, start, duration, mux, finalize)
        except Exception as exc:
            if not os.path.isfile(temp) or (isinstance(exc, ValueError) and not os.path.getsize(temp)):
                raise
            retained, temp = temp, None
            app.status_var.set(f"移动文件失败，已保留临时视频：{retained}")
            dialogs.showerror("移动文件失败", f"已保留临时视频：\n{retained}\n\n{exc}")
            return

        name = os.path.basename(final)
        if cancelled or app.export_cancel_requested:
            title = "导出已取消"
            app.status_var.set(f"导出已取消，已保存前 {written} 帧：{name}")
            message = f"已保存前 {written} 帧：\n{final}"
        else:
            title = "导出完成"
            encoder = app.export_video_encoder or "mp4v"
            ocr = app.export_ocr_provider or "未知"
            app.status_var.set(note or f"导出完成：{name} | 编码：{encoder} | OCR：{ocr}")
            message = f"已保存：\n{final}"
            if not note:
                message += f"\n\n视频编码：{encoder}\nOCR：{ocr}"
        audit = getattr(app, "_export_audit", None)
        if audit is not None:
            try:
                report = audit.save(final, source, cancelled or app.export_cancel_requested)
                message += f"\n自检报告 {report}"
                if audit.counts:
                    message += f"\n请核对 {audit.counts}"
            except Exception as exc:
                message += f"\n自检未完成 {exc}"
        dialogs.showinfo(title, message + (f"\n\n{note}" if note else ""))
    except Exception as exc:
        app.status_var.set(f"导出失败：{exc}")
        dialogs.showerror("导出失败", f"导出过程中出错。\n{exc}")
    finally:
        for item in getattr(app, "items", ()) if isinstance(getattr(app, "items", None), list) else ():
            vars(item).pop("_export_index", None)
            if getattr(item, "_live_current_price_authoritative", False):
                for name in ("_live_current_price_authoritative", "_live_current_price", "_live_bid", "_live_ask"):
                    vars(item).pop(name, None)
        remove_export_temp(temp)
        app.is_exporting = False
        app.export_cancel_requested = False
        app._close_after_task_if_requested()
