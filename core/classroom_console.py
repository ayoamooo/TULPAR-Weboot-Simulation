"""Optional desktop text input, polled on the Webots controller thread."""


class ClassroomConsole:
    def __init__(self, controller):
        self.c = controller
        self.window = None
        self.last = None

    def open(self):
        if self.window is not None:
            self.window.lift()
            self.entry.focus_set()
            return
        try:
            import tkinter as tk

            root = tk.Tk()
        except (ImportError, RuntimeError):
            self.c.say("The optional text console needs Python with Tk support.")
            return
        except tk.TclError:
            self.c.say("The desktop text console is unavailable.")
            return
        self.window = root
        root.title("TULPAR  /  Aktobe")
        root.minsize(460, 235)
        root.attributes("-topmost", True)
        root.protocol("WM_DELETE_WINDOW", self.close)
        navy, ice, white = "#10283d", "#88e7df", "#f4f8fc"
        root.configure(bg=navy)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)

        def label(row, colour, size, **kwargs):
            widget = tk.Label(
                root,
                bg=navy,
                fg=colour,
                font=("Segoe UI", size),
                anchor="w",
                justify="left",
                **kwargs,
            )
            widget.grid(row=row, columnspan=2, padx=18, pady=(12, 0), sticky="ew")
            return widget

        self.state = label(0, ice, 10)
        self.reply = label(1, white, 12, wraplength=440)
        self.entry = tk.Entry(
            root, bg=white, fg=navy, font=("Segoe UI", 12), width=36, relief="flat"
        )
        self.entry.grid(row=2, column=0, padx=(18, 8), pady=12, sticky="ew", ipady=6)
        tk.Button(
            root,
            text="Send",
            command=self.submit,
            bg=ice,
            fg=navy,
            relief="flat",
            width=9,
            font=("Segoe UI", 11, "bold"),
        ).grid(row=2, column=1, padx=(0, 18), sticky="ns", pady=12)
        tk.Button(
            root,
            text="Stop   ·   Esc",
            command=self.stop,
            bg="#ad3245",
            fg=white,
            relief="flat",
            font=("Segoe UI", 10, "bold"),
        ).grid(row=3, columnspan=2, padx=18, pady=(0, 15), sticky="ew", ipady=3)
        self.entry.bind("<Return>", self.submit)
        root.bind("<Escape>", self.stop)
        self.entry.focus_set()
        self.last = None

    def stop(self, event=None):
        self.entry.delete(0, "end")
        self.c.command("stop")

    def submit(self, event=None):
        phrase = self.entry.get().strip()
        if not phrase:
            return
        if len(phrase) > 500:
            self.c.say("Please shorten that request.")
            return
        self.entry.delete(0, "end")
        self.c.dispatch_spoken_text(phrase, keyboard=True)
        self.entry.focus_set()

    def update(self):
        if self.window is None:
            return
        c = self.c
        state = (
            "tracks locked"
            if c.emergency_stop
            else "thinking"
            if c.dialogue_pending_epoch is not None
            else "confirm destination"
            if c.room.proposed
            else "which desk?"
            if c.room.clarify
            else c.room.current or "ready"
        )
        pair = (state, c.last_utterance)
        if self.last != pair:
            self.state.configure(text="TULPAR    /    " + state.upper().replace("_", " "))
            self.reply.configure(
                text=c.last_utterance or "Type an English request and press Enter."
            )
            self.last = pair
        self.window.update()

    def close(self):
        if self.window is not None:
            self.window.destroy()
            self.window = None
