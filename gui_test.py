import threading
import json
import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from tkinter.scrolledtext import ScrolledText

from deepfake_detector.inference.predict_video import predict_video


class GUIApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Deepfake Detector - GUI Test")
        self.geometry("720x480")

        self.video_path = tk.StringVar()
        self.model_path = tk.StringVar()
        self.use_dummy = tk.BooleanVar(value=False)
        self.frame_step = tk.IntVar(value=5)
        self.face_size = tk.IntVar(value=224)
        self.threshold = tk.DoubleVar(value=0.5)
        self.output_json = tk.StringVar(value="results_gui.json")

        self._build()

    def _build(self):
        frm = ttk.Frame(self, padding=10)
        frm.pack(fill=tk.BOTH, expand=True)

        # Video
        row = 0
        ttk.Label(frm, text="Video:").grid(column=0, row=row, sticky=tk.W)
        video_entry = ttk.Entry(frm, textvariable=self.video_path, width=60)
        video_entry.grid(column=1, row=row, sticky=tk.W)
        ttk.Button(frm, text="Browse", command=self.browse_video).grid(column=2, row=row)

        # Model
        row += 1
        ttk.Label(frm, text="Model (optional):").grid(column=0, row=row, sticky=tk.W)
        model_entry = ttk.Entry(frm, textvariable=self.model_path, width=60)
        model_entry.grid(column=1, row=row, sticky=tk.W)
        ttk.Button(frm, text="Browse", command=self.browse_model).grid(column=2, row=row)

        # Dummy
        row += 1
        ttk.Checkbutton(frm, text="Use dummy mode (no model)", variable=self.use_dummy, command=self.on_toggle_dummy).grid(column=1, row=row, sticky=tk.W)

        # Options
        row += 1
        opts = ttk.Frame(frm)
        opts.grid(column=1, row=row, sticky=tk.W)
        ttk.Label(opts, text="Frame step:").grid(column=0, row=0)
        ttk.Entry(opts, textvariable=self.frame_step, width=6).grid(column=1, row=0)
        ttk.Label(opts, text="Face size:").grid(column=2, row=0, padx=(10, 0))
        ttk.Entry(opts, textvariable=self.face_size, width=6).grid(column=3, row=0)
        ttk.Label(opts, text="Threshold:").grid(column=4, row=0, padx=(10, 0))
        ttk.Entry(opts, textvariable=self.threshold, width=6).grid(column=5, row=0)

        # Output JSON
        row += 1
        ttk.Label(frm, text="Output JSON:").grid(column=0, row=row, sticky=tk.W)
        ttk.Entry(frm, textvariable=self.output_json, width=60).grid(column=1, row=row, sticky=tk.W)

        # Buttons
        row += 1
        btn_frame = ttk.Frame(frm)
        btn_frame.grid(column=1, row=row, sticky=tk.W, pady=(10, 10))
        self.run_btn = ttk.Button(btn_frame, text="Run Inference", command=self.run_inference)
        self.run_btn.grid(column=0, row=0)
        ttk.Button(btn_frame, text="Open JSON", command=self.open_json).grid(column=1, row=0, padx=(10, 0))

        # Status / log
        row += 1
        ttk.Label(frm, text="Log:").grid(column=0, row=row, sticky=tk.NW)
        self.log = ScrolledText(frm, height=15)
        self.log.grid(column=1, row=row, columnspan=2, sticky=tk.EW)

        for i in range(3):
            frm.columnconfigure(i, weight=1)

    def browse_video(self):
        p = filedialog.askopenfilename(title="Select video file", filetypes=[("Video files", "*.mp4;*.mov;*.avi;*.mkv"), ("All files", "*")])
        if p:
            self.video_path.set(p)

    def browse_model(self):
        p = filedialog.askopenfilename(title="Select model file", filetypes=[("PyTorch model", "*.pt;*.pth"), ("All files", "*")])
        if p:
            self.model_path.set(p)

    def on_toggle_dummy(self):
        if self.use_dummy.get():
            # disable model entry
            self.model_path.set("")

    def append_log(self, text: str):
        self.log.insert(tk.END, text + "\n")
        self.log.see(tk.END)

    def open_json(self):
        p = self.output_json.get()
        if not os.path.exists(p):
            messagebox.showinfo("Not found", f"JSON file not found: {p}")
            return
        os.startfile(p)

    def run_inference(self):
        video = self.video_path.get().strip()
        model = self.model_path.get().strip() or None
        if not video or not os.path.exists(video):
            messagebox.showerror("Error", "Please select a valid video file.")
            return
        if not self.use_dummy.get() and not model:
            messagebox.showerror("Error", "Please select a model file or enable dummy mode.")
            return

        out_json = self.output_json.get() or "results_gui.json"

        # disable UI
        self.run_btn.config(state=tk.DISABLED)
        self.append_log("Starting inference...")

        def target():
            try:
                results = predict_video(
                    video_path=video,
                    model_path=model,
                    device=None,
                    frame_step=int(self.frame_step.get()),
                    face_size=int(self.face_size.get()),
                    threshold=float(self.threshold.get()),
                    use_dummy=bool(self.use_dummy.get()),
                )
                with open(out_json, "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=2)

                self.append_log(f"Done. Final label: {results.get('final_label')} | Avg fake prob: {results.get('average_fake_prob')}")
                self.append_log(f"Wrote JSON to {out_json}")
            except Exception as e:
                self.append_log(f"Error: {e}")
            finally:
                self.run_btn.config(state=tk.NORMAL)

        t = threading.Thread(target=target, daemon=True)
        t.start()


if __name__ == "__main__":
    app = GUIApp()
    app.mainloop()
