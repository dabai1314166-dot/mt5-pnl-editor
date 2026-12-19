"""Isolate Tk from the decoding/OCR worker and allow cancellation."""
from copy import copy
from threading import Event, Thread
from types import SimpleNamespace, MethodType
from pricing import KeyframeIndex


def run_scan(editor, args):
    symbol = editor.symbol_var.get()
    stop = Event()
    # Do not copy Tk, the preview capture, or any Tk variables into this job.
    worker = SimpleNamespace(
        symbol_var=SimpleNamespace(get=lambda: symbol),
        items=[copy(item) for item in editor.items],
        duration_sec=editor.duration_sec,
        video_path=editor.video_path,
        chart_bounds_norm=tuple(editor.chart_bounds_norm),
        stopped=stop.is_set, completed=0,
    )
    for item in worker.items:
        item._scan_quotes = KeyframeIndex(item.price_keyframes)
    for name in ("_order_item_export_anchor_price", "valid_locked_order_price",
                 "_chart_frame_rect", "guard_axis_fit_against_large_jump",
                 "price_inside_axis_view", "_stabilize_export_y_series",
                 "_stabilize_export_live_price_series"):
        setattr(worker, name, MethodType(getattr(type(editor), name), worker))

    def compute():
        try:
            worker.result = type(editor)._prepare_export_order_line_trajectories(worker, *args)
        except Exception as error:
            worker.error = error

    task = Thread(target=compute, name="MT5-axis-scan", daemon=True)
    task.start()
    try:
        while task.is_alive():
            task.join(.08)
            if not editor.pump_export_ui() or editor.export_cancel_requested:
                stop.set()
                editor.export_cancel_requested = True
            elif task.is_alive():
                editor.status_var.set(f"正在分析价格轴和现价 {worker.completed}/{args[1]} 帧，可取消")
    finally:
        stop.set()
        task.join()
    if hasattr(worker, "error"):
        raise worker.error
    for name in ("_export_order_line_y_trajectories", "_export_live_price_trajectory",
                 "_export_trajectory_start_frame", "_marker_mask"):
        setattr(editor, name, getattr(worker, name, None))
    return worker.result



def scan_batches(cap, count, symbol, stopped, stride):
    from vision import fit_symbol_price_axis_from_right_ocr_batch
    for start in range(0, count, 4):
        if stopped():
            return
        group = []
        for i in range(start, min(start+4, count)):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            group.append(frame)
        if not group:
            return
        fits = None
        if stride == 1:
            try:
                fits = fit_symbol_price_axis_from_right_ocr_batch(group, symbol)
            except Exception:
                pass  # Retry one at a time in the scanner.
        for j, frame in enumerate(group):
            if stopped():
                return
            yield start+j, frame, fits[j] if fits else None
        if len(group) < min(4, count-start):
            return
