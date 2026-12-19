"""Export regressions with local files and no Tk window."""

import os
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import export
import mt5_video_overlay_editor as editor


@pytest.fixture
def paths(tmp_path):
    source = tmp_path / "原视频.mp4"
    temp = tmp_path / "render.mp4"
    final = tmp_path / "成片.mp4"
    source.write_bytes(b"source")
    temp.write_bytes(b"render")
    final.write_bytes(b"old")
    return source, temp, final


def test_atomic_replace_failure_preserves_both_files(paths, monkeypatch):
    _, temp, final = paths
    monkeypatch.setattr(os, "replace", Mock(side_effect=PermissionError("locked")))
    with pytest.raises(PermissionError):
        export.finalize_export_file(temp, final)
    assert temp.read_bytes() == b"render"
    assert final.read_bytes() == b"old"


def test_alias_guard_precedes_all_audio_fallbacks(paths, monkeypatch):
    source, temp, final = paths
    alias = source.with_name("link.mp4")
    os.link(source, alias)
    monkeypatch.setattr(export, "ffmpeg_executable", lambda: None)
    for video, target in [(temp, source), (temp, alias), (alias, final), (temp, temp)]:
        with pytest.raises(ValueError):
            export.mux_original_audio(video, source, target)
    assert source.read_bytes() == alias.read_bytes() == b"source"
    assert temp.read_bytes() == b"render"
    assert final.read_bytes() == b"old"


@pytest.mark.parametrize("failure", ["launch", "empty", "missing", "exit"])
def test_audio_failure_publishes_silent_and_cleans_mux(paths, monkeypatch, failure):
    source, temp, final = paths

    def run(command, **kwargs):
        path = Path(command[-1])
        if failure == "launch":
            raise FileNotFoundError("ffmpeg")
        if failure == "missing":
            path.unlink()
        if failure == "exit":
            path.write_bytes(b"partial")
        return Mock(returncode=int(failure == "exit"), stderr="failed")

    monkeypatch.setattr(export, "ffmpeg_executable", lambda: "ffmpeg")
    monkeypatch.setattr(export, "source_has_audio_stream", lambda _: True)
    monkeypatch.setattr(export.subprocess, "run", run)
    ok, note = export.mux_original_audio(temp, source, final)
    assert not ok and "无声视频" in note
    assert final.read_bytes() == b"render"
    assert source.read_bytes() == b"source"
    assert set(final.parent.iterdir()) == {source, final}


@pytest.fixture
def job(paths, monkeypatch):
    source, temp, final = paths
    app = Mock(is_exporting=False, video_path=str(source), fps=10, frame_count=20)
    app.export_time_range.return_value = (0.5, 2)
    app.pump_export_ui.return_value = True
    cap = Mock()
    cap.get.return_value = 0
    cap.read.return_value = True, np.zeros((60, 100, 3), dtype=np.uint8)
    writer = Mock()
    monkeypatch.setattr(editor.cv2, "VideoCapture", Mock(return_value=cap))
    monkeypatch.setattr(editor.cv2, "VideoWriter", Mock(return_value=writer))
    monkeypatch.setattr(editor, "messagebox", Mock())
    monkeypatch.setattr(editor.filedialog, "asksaveasfilename", Mock(return_value=str(final)))
    monkeypatch.setattr(editor, "export_temp_path", lambda _: str(temp))
    monkeypatch.setattr(editor, "choose_export_video_encoder", lambda: None)
    monkeypatch.setattr(editor, "ocr_runtime_info", lambda: {})
    monkeypatch.setattr(export, "ffmpeg_executable", lambda: None)

    def render(*args):
        app.export_cancel_requested = True
        return 3

    app._run_export_frame_loop.side_effect = render
    return app


def test_normalized_source_rejected_before_render(job, paths):
    source, _, _ = paths
    dialog = editor.filedialog.asksaveasfilename
    dialog.return_value = str(source.with_suffix(".avi"))
    editor.VideoOverlayEditor.export_video(job)
    assert dialog.call_args.kwargs["initialdir"] == str(source.parent)
    editor.cv2.VideoCapture.assert_not_called()
    editor.messagebox.showerror.assert_called_once()
    assert source.read_bytes() == b"source"


@pytest.mark.parametrize("index", [0, 2])
def test_unsafe_temp_is_never_owned_or_removed(job, paths, monkeypatch, index):
    monkeypatch.setattr(editor, "export_temp_path", lambda _: str(paths[index]))
    editor.VideoOverlayEditor.export_video(job)
    editor.cv2.VideoWriter.assert_not_called()
    assert paths[0].read_bytes() == b"source"
    assert paths[2].read_bytes() == b"old"


def test_cancel_keeps_completed_frames_and_audio_range(job, paths, monkeypatch):
    _, temp, final = paths
    mux = Mock(wraps=export.mux_original_audio)
    monkeypatch.setattr(editor, "mux_original_audio", mux)
    editor.VideoOverlayEditor.export_video(job)
    assert mux.call_args.kwargs["start_sec"] == 0.5
    assert mux.call_args.kwargs["duration_sec"] == 0.3
    assert final.read_bytes() == b"render" and not temp.exists()
    title, message = editor.messagebox.showinfo.call_args.args
    assert title == "导出已取消" and "3 帧" in message and "无声视频" in message
    assert not job.is_exporting and not job.export_cancel_requested


@pytest.mark.parametrize("unexpected_mux_error", [True, False])
def test_cancel_and_move_failure_retains_only_recoverable_render(job, paths, monkeypatch, unexpected_mux_error):
    _, temp, final = paths
    if unexpected_mux_error:
        monkeypatch.setattr(editor, "mux_original_audio", Mock(side_effect=RuntimeError("mux")))
    monkeypatch.setattr(os, "replace", Mock(side_effect=PermissionError("locked")))
    editor.VideoOverlayEditor.export_video(job)
    assert final.read_bytes() == b"old" and temp.read_bytes() == b"render"
    assert str(temp) in editor.messagebox.showerror.call_args.args[1]
    editor.messagebox.showinfo.assert_not_called()
    assert not job.is_exporting and not job.export_cancel_requested
    job._close_after_task_if_requested.assert_called_once()


@pytest.mark.parametrize("empty", [True, False])
def test_no_render_does_not_report_success_or_touch_existing_target(job, paths, empty):
    _, temp, final = paths
    if empty:
        temp.write_bytes(b"")
    else:
        temp.unlink()
    editor.VideoOverlayEditor.export_video(job)
    assert not temp.exists() and final.read_bytes() == b"old"
    editor.messagebox.showinfo.assert_not_called()
    editor.messagebox.showerror.assert_called_once()
    job._close_after_task_if_requested.assert_called_once()


def test_normalized_target_requires_overwrite_confirmation(job, paths):
    _, _, final = paths
    editor.filedialog.asksaveasfilename.return_value = str(final.with_suffix(".avi"))
    editor.messagebox.askyesno.return_value = False
    editor.VideoOverlayEditor.export_video(job)
    editor.messagebox.askyesno.assert_called_once()
    editor.cv2.VideoCapture.assert_not_called()
    assert final.read_bytes() == b"old"
