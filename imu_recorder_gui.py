import csv
import os
import time
import threading
import queue
from datetime import datetime
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import serial

#THE BEEPER MACHINE
try:
    import winsound
    def beep(freq=1000, dur=150):
        winsound.Beep(freq, dur)
except Exception:
    def beep(*args, **kwargs):
        pass


def parse_csv_floats(line: str):
    line = line.strip().replace("\r", "")
    if not line:
        return None

    parts = [p.strip() for p in line.split(",") if p.strip() != ""]
    if len(parts) == 6:
        try:
            ax, ay, az, gx, gy, gz = map(float, parts)
            return (ax, ay, az, gx, gy, gz)
        except ValueError:
            return None
    elif len(parts) == 7:
        try:
            _, ax, ay, az, gx, gy, gz = map(float, parts)
            return (ax, ay, az, gx, gy, gz)
        except ValueError:
            return None
    return None


class RecorderApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("IMU Trick Recorder")
        self.geometry("640x420")
        self.minsize(640, 420)

        self.worker_thread = None
        self.stop_flag = threading.Event()
        self.ui_queue = queue.Queue()

        self.port_var = tk.StringVar(value="COM8")
        self.baud_var = tk.IntVar(value=115200)
        self.duration_var = tk.DoubleVar(value=7.0)
        self.countdown_var = tk.IntVar(value=3)
        self.label_var = tk.StringVar(value="kickflip_pls")
        self.out_dir_var = tk.StringVar(value=".")

        self.state_var = tk.StringVar(value="READY")
        self.info_var = tk.StringVar(value="Set options, then press Start Countdown.")
        self.time_left_var = tk.StringVar(value="—")
        self.samples_var = tk.StringVar(value="0")
        self.bad_var = tk.StringVar(value="0")
        self.rate_var = tk.StringVar(value="0.0 Hz")
        self.file_var = tk.StringVar(value="—")

        self._build_ui()
        self.after(50, self._poll_queue)

    def _build_ui(self):
        pad = {"padx": 10, "pady": 6}

        top = ttk.Frame(self)
        top.pack(fill="x", **pad)

        # Config grid
        cfg = ttk.LabelFrame(top, text="Config")
        cfg.pack(fill="x")

        def row(r, label, widget):
            ttk.Label(cfg, text=label).grid(row=r, column=0, sticky="w", padx=8, pady=6)
            widget.grid(row=r, column=1, sticky="ew", padx=8, pady=6)

        cfg.columnconfigure(1, weight=1)

        row(0, "Port", ttk.Entry(cfg, textvariable=self.port_var))
        row(1, "Baud", ttk.Entry(cfg, textvariable=self.baud_var))
        row(2, "Label", ttk.Entry(cfg, textvariable=self.label_var))

        dur_frame = ttk.Frame(cfg)
        ttk.Entry(dur_frame, textvariable=self.duration_var, width=10).pack(side="left")
        ttk.Label(dur_frame, text="seconds").pack(side="left", padx=6)
        row(3, "Duration", dur_frame)

        cd_frame = ttk.Frame(cfg)
        ttk.Entry(cd_frame, textvariable=self.countdown_var, width=10).pack(side="left")
        ttk.Label(cd_frame, text="seconds lead-in").pack(side="left", padx=6)
        row(4, "Countdown", cd_frame)

        out_frame = ttk.Frame(cfg)
        ttk.Entry(out_frame, textvariable=self.out_dir_var).pack(side="left", fill="x", expand=True)
        ttk.Button(out_frame, text="Browse…", command=self._browse_out).pack(side="left", padx=6)
        row(5, "Output folder", out_frame)

        # Status panel
        mid = ttk.Frame(self)
        mid.pack(fill="both", expand=True, **pad)

        status = ttk.LabelFrame(mid, text="Status")
        status.pack(fill="both", expand=True)

        big = ttk.Label(status, textvariable=self.state_var, anchor="center")
        big.configure(font=("Segoe UI", 28, "bold"))
        big.pack(fill="x", padx=12, pady=(14, 4))

        info = ttk.Label(status, textvariable=self.info_var, anchor="center")
        info.configure(font=("Segoe UI", 12))
        info.pack(fill="x", padx=12, pady=(0, 10))

        # Time left
        tframe = ttk.Frame(status)
        tframe.pack(fill="x", padx=12, pady=8)

        ttk.Label(tframe, text="Time left:", width=10).pack(side="left")
        tleft = ttk.Label(tframe, textvariable=self.time_left_var)
        tleft.configure(font=("Segoe UI", 18, "bold"))
        tleft.pack(side="left")

        # Metrics
        mframe = ttk.Frame(status)
        mframe.pack(fill="x", padx=12, pady=8)

        def metric(label, var):
            box = ttk.Frame(mframe)
            ttk.Label(box, text=label).pack(anchor="w")
            ttk.Label(box, textvariable=var, font=("Segoe UI", 12, "bold")).pack(anchor="w")
            return box

        metric("Samples", self.samples_var).pack(side="left", padx=10)
        metric("Bad lines", self.bad_var).pack(side="left", padx=10)
        metric("Rate", self.rate_var).pack(side="left", padx=10)

        # File
        fframe = ttk.Frame(status)
        fframe.pack(fill="x", padx=12, pady=(6, 12))
        ttk.Label(fframe, text="Last file:", width=10).pack(side="left")
        ttk.Label(fframe, textvariable=self.file_var).pack(side="left", fill="x", expand=True)

        # Buttons
        bottom = ttk.Frame(self)
        bottom.pack(fill="x", **pad)

        self.start_btn = ttk.Button(bottom, text="Start Countdown", command=self.start_countdown)
        self.start_btn.pack(side="left", padx=6)

        self.stop_btn = ttk.Button(bottom, text="Stop", command=self.stop_recording, state="disabled")
        self.stop_btn.pack(side="left", padx=6)

        ttk.Button(bottom, text="Quit", command=self.destroy).pack(side="right", padx=6)

    def _browse_out(self):
        d = filedialog.askdirectory(initialdir=self.out_dir_var.get() or ".")
        if d:
            self.out_dir_var.set(d)

    def start_countdown(self):
        if self.worker_thread and self.worker_thread.is_alive():
            return

        # Basic validation
        try:
            duration = float(self.duration_var.get())
            countdown = int(self.countdown_var.get())
            baud = int(self.baud_var.get())
        except Exception:
            messagebox.showerror("Invalid input", "Check duration/countdown/baud.")
            return

        if duration <= 0:
            messagebox.showerror("Invalid input", "Duration must be > 0.")
            return
        if countdown < 0:
            messagebox.showerror("Invalid input", "Countdown must be >= 0.")
            return

        self.stop_flag.clear()
        self._reset_metrics()

        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")

        port = self.port_var.get().strip()
        label = self.label_var.get().strip() or "unlabeled"
        out_dir = self.out_dir_var.get().strip() or "."

        self.worker_thread = threading.Thread(
            target=self._worker,
            args=(port, baud, duration, countdown, label, out_dir),
            daemon=True,
        )
        self.worker_thread.start()

    def stop_recording(self):
        self.stop_flag.set()
        self.info_var.set("Stopping…")

    def _reset_metrics(self):
        self.samples_var.set("0")
        self.bad_var.set("0")
        self.rate_var.set("0.0 Hz")
        self.time_left_var.set("—")
        self.file_var.set("—")
        self.state_var.set("READY")
        self.info_var.set("Set options, then press Start Countdown.")

    def _worker(self, port, baud, duration, countdown, label, out_dir):
        # Countdown phase
        for remaining in range(countdown, 0, -1):
            if self.stop_flag.is_set():
                self.ui_queue.put(("state", "READY", "Stopped before recording."))
                self.ui_queue.put(("buttons_done",))
                return
            self.ui_queue.put(("state", "COUNTDOWN", f"Recording starts in {remaining}…"))
            self.ui_queue.put(("time_left", f"{remaining}s"))
            beep(800, 80)
            time.sleep(1.0)

        if self.stop_flag.is_set():
            self.ui_queue.put(("state", "READY", "Stopped before recording."))
            self.ui_queue.put(("buttons_done",))
            return

        # Setup file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        os.makedirs(out_dir, exist_ok=True)
        filename = os.path.join(out_dir, f"{label}_{timestamp}.csv")

        samples = 0
        bad_lines = 0
        bytes_rx = 0

        try:
            with serial.Serial(port, baud, timeout=0.05, dsrdtr=False, rtscts=False) as ser, \
                 open(filename, "w", newline="") as f:

                ser.dtr = False
                ser.rts = False

                writer = csv.writer(f)
                writer.writerow(["pc_time", "t", "ax", "ay", "az", "gx", "gy", "gz", "label"])

                time.sleep(0.5)
                ser.reset_input_buffer()

                beep(1200, 180)
                self.ui_queue.put(("file", filename))
                self.ui_queue.put(("state", "RECORDING", f"Perform now! Recording for {duration:.1f}s"))

                t_start = time.time()
                buf = ""
                last_ui = 0.0

                while True:
                    if self.stop_flag.is_set():
                        break

                    now = time.time()
                    elapsed = now - t_start
                    if elapsed >= duration:
                        break

                    # UI update throttling
                    if now - last_ui > 0.05:
                        left = max(0.0, duration - elapsed)
                        self.ui_queue.put(("time_left", f"{left:0.2f}s"))
                        last_ui = now

                    n = ser.in_waiting
                    if not n:
                        time.sleep(0.005)
                        continue

                    chunk = ser.read(n).decode("utf-8", errors="ignore")
                    bytes_rx += len(chunk)
                    buf += chunk.replace("\r\n", "\n").replace("\r", "\n")

                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        imu = parse_csv_floats(line)
                        if imu is None:
                            if "," in line:
                                bad_lines += 1
                            continue

                        ax, ay, az, gx, gy, gz = imu
                        pc_t = time.time()
                        writer.writerow([pc_t, pc_t - t_start, ax, ay, az, gx, gy, gz, label])
                        samples += 1

                        if samples % 50 == 0:
                            elapsed2 = time.time() - t_start
                            rate = samples / elapsed2 if elapsed2 > 0 else 0.0
                            self.ui_queue.put(("metrics", samples, bad_lines, rate))

                f.flush()

            duration_actual = max(1e-9, time.time() - t_start)
            rate = samples / duration_actual
            beep(900, 120)
            beep(700, 120)

            if self.stop_flag.is_set():
                self.ui_queue.put(("state", "DONE", "Stopped early — file saved."))
            else:
                self.ui_queue.put(("state", "DONE", "Finished — file saved."))

            self.ui_queue.put(("metrics", samples, bad_lines, rate))
            self.ui_queue.put(("time_left", "0.00s"))

        except serial.SerialException as e:
            self.ui_queue.put(("state", "ERROR", f"Serial error: {e}"))
        except Exception as e:
            self.ui_queue.put(("state", "ERROR", f"Error: {e}"))
        finally:
            self.ui_queue.put(("buttons_done",))

    def _poll_queue(self):
        try:
            while True:
                msg = self.ui_queue.get_nowait()
                kind = msg[0]

                if kind == "state":
                    _, state, info = msg
                    self.state_var.set(state)
                    self.info_var.set(info)

                elif kind == "time_left":
                    self.time_left_var.set(msg[1])

                elif kind == "metrics":
                    _, samples, bad_lines, rate = msg
                    self.samples_var.set(str(samples))
                    self.bad_var.set(str(bad_lines))
                    self.rate_var.set(f"{rate:.1f} Hz")

                elif kind == "file":
                    self.file_var.set(msg[1])

                elif kind == "buttons_done":
                    self.start_btn.configure(state="normal")
                    self.stop_btn.configure(state="disabled")

        except queue.Empty:
            pass

        self.after(50, self._poll_queue)


if __name__ == "__main__":
    app = RecorderApp()
    app.mainloop()