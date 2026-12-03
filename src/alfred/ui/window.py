"""ALFRED desktop window: animated avatar, chat, chat history and a resources panel.

Everything heavy runs in the Bridge's core thread. This file only draws and sends requests."""
from __future__ import annotations

import html
import math
import time

from PySide6.QtCore import QPoint, Qt, QTimer, QRectF
from PySide6.QtGui import QColor, QImage, QPainter, QRadialGradient, QPen, QTextCursor
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QMainWindow, QPushButton, QScrollArea, QTextBrowser, QVBoxLayout,
                               QWidget, QFrame, QCheckBox)

from alfred.ui import resources
from alfred.ui.resources import WebLink

STYLE = """
QMainWindow, QWidget#root { background: #0f1420; color: #e6ebf5; }
QLabel { color: #e6ebf5; }
QLabel#muted { color: #7d8ba6; font-size: 12px; }
QLabel#head { font-size: 15px; font-weight: 600; color: #cfe0ff; }
QListWidget { background: #151c2c; border: none; color: #c9d4ea; padding: 4px; }
QListWidget::item { padding: 8px; border-radius: 6px; }
QListWidget::item:selected { background: #22304d; }
QTextBrowser { background: #111829; border: 1px solid #22304d; border-radius: 10px;
               padding: 10px; font-size: 14px; color: #e6ebf5; }
QLineEdit { background: #151c2c; border: 1px solid #2a3a5c; border-radius: 8px; padding: 9px;
            font-size: 14px; color: #e6ebf5; }
QPushButton { background: #22304d; border: none; border-radius: 8px; padding: 8px 12px;
              color: #e6ebf5; }
QPushButton:hover { background: #2d4068; }
QPushButton#primary { background: #3b6fd8; font-weight: 600; }
QPushButton#danger { background: #7a2f3c; }
QFrame#card { background: #151c2c; border: 1px solid #22304d; border-radius: 10px; }
QCheckBox { color: #c9d4ea; }
QScrollArea, QScrollArea > QWidget > QWidget { background: #0f1420; border: none; }
"""

STATE_TEXT = {
    "idle": "Ready", "listening": "Listening…", "thinking": "Thinking…", "speaking": "Speaking…",
}
STATE_COLOUR = {
    "idle": QColor("#4f7ad9"), "listening": QColor("#3fbf9f"),
    "thinking": QColor("#e0b04a"), "speaking": QColor("#8f6fe0"),
}


class Avatar(QWidget):
    """ALFRED's figure: a soft orb that breathes when idle, pulses while listening, spins while
    thinking and ripples while speaking."""

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(190, 190)
        self.state = "idle"
        self._t0 = time.monotonic()
        self._timer = QTimer(self, interval=33)
        self._timer.timeout.connect(self.update)
        self._timer.start()

    def set_state(self, state: str) -> None:
        self.state = state

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        cx, cy = w / 2, h / 2
        t = time.monotonic() - self._t0
        base = min(w, h) * 0.26
        colour = STATE_COLOUR.get(self.state, STATE_COLOUR["idle"])

        if self.state == "idle":
            scale = 1 + 0.04 * math.sin(t * 1.6)
        elif self.state == "listening":
            scale = 1 + 0.06 * math.sin(t * 5)
        elif self.state == "thinking":
            scale = 1 + 0.02 * math.sin(t * 3)
        else:  # speaking
            scale = 1 + 0.08 * abs(math.sin(t * 7))

        # ripple rings
        rings = {"listening": 2, "speaking": 3, "thinking": 0}.get(self.state, 1)
        for i in range(rings):
            phase = ((t * 0.6) + i / max(rings, 1)) % 1.0
            r = base * (1.0 + 1.1 * phase) * scale
            c = QColor(colour)
            c.setAlphaF(0.35 * (1 - phase))
            p.setPen(QPen(c, 2))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(QRectF(cx - r, cy - r, 2 * r, 2 * r))

        # orb
        r = base * scale
        grad = QRadialGradient(cx - r * 0.3, cy - r * 0.3, r * 1.4)
        grad.setColorAt(0, QColor("#ffffff"))
        grad.setColorAt(0.25, colour.lighter(130))
        grad.setColorAt(1, colour.darker(180))
        p.setPen(Qt.NoPen)
        p.setBrush(grad)
        p.drawEllipse(QRectF(cx - r, cy - r, 2 * r, 2 * r))

        # thinking: orbiting dots
        if self.state == "thinking":
            for k in range(3):
                a = t * 3 + k * 2.094
                x, y = cx + math.cos(a) * (base + 16), cy + math.sin(a) * (base + 16)
                p.setBrush(colour.lighter(150))
                p.drawEllipse(QRectF(x - 4, y - 4, 8, 8))
        p.end()


class FrameView(QWidget):
    """The live preview or a captured still. After a capture you can drag a box around the object."""

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(316, 237)
        self.setMaximumHeight(260)
        self._image: QImage | None = None
        self._size = (0, 0)
        self._text = "Camera is off"
        self._selectable = False
        self._drag: tuple[QPoint, QPoint] | None = None
        self._box: tuple[int, int, int, int] | None = None   # x, y, w, h in image pixels

    def set_frame(self, bgr) -> None:
        import cv2
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape
        self._image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self._size = (w, h)
        self.update()

    def set_text(self, text: str) -> None:
        self._image = None
        self._text = text
        self._box = None
        self.update()

    def set_selectable(self, on: bool) -> None:
        self._selectable = on
        self._box = None
        self._drag = None
        self.update()

    def selection(self):
        return self._box

    def _geometry(self):
        if self._image is None:
            return None
        W, H = self.width(), self.height()
        w, h = self._size
        scale = min(W / w, H / h)
        dw, dh = w * scale, h * scale
        return (W - dw) / 2, (H - dh) / 2, scale

    def _to_image(self, p: QPoint) -> tuple[int, int]:
        ox, oy, scale = self._geometry()
        w, h = self._size
        x = min(max(0, (p.x() - ox) / scale), w)
        y = min(max(0, (p.y() - oy) / scale), h)
        return int(x), int(y)

    def mousePressEvent(self, event) -> None:
        if self._selectable and self._image is not None:
            self._drag = (event.position().toPoint(), event.position().toPoint())
            self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._drag is not None:
            self._drag = (self._drag[0], event.position().toPoint())
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag is None:
            return
        a, b = self._to_image(self._drag[0]), self._to_image(event.position().toPoint())
        x, y = min(a[0], b[0]), min(a[1], b[1])
        w, h = abs(a[0] - b[0]), abs(a[1] - b[1])
        self._box = (x, y, w, h) if w >= 8 and h >= 8 else None
        self._drag = None
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#05070d"))
        geo = self._geometry()
        if self._image is None or geo is None:
            p.setPen(QColor("#5f6e8a"))
            p.drawText(self.rect(), Qt.AlignCenter, self._text)
            p.end()
            return
        ox, oy, scale = geo
        w, h = self._size
        target = QRectF(ox, oy, w * scale, h * scale)
        p.drawImage(target, self._image)
        rect = None
        if self._drag is not None:
            rect = QRectF(self._drag[0], self._drag[1]).normalized()
        elif self._box is not None:
            x, y, bw, bh = self._box
            rect = QRectF(ox + x * scale, oy + y * scale, bw * scale, bh * scale)
        if rect is not None:
            p.setPen(QPen(QColor("#ffd38a"), 2))
            p.setBrush(QColor(255, 211, 138, 40))
            p.drawRect(rect)
        p.end()


class ResourceCard(QFrame):
    def __init__(self, link, open_fn) -> None:
        super().__init__()
        self.setObjectName("card")
        row = QHBoxLayout(self)
        row.setContentsMargins(10, 8, 10, 8)
        text = QLabel(f"<b>{html.escape(link.name)}</b><br><span class='muted'>"
                      f"{html.escape(link.topic)}</span>")
        text.setTextFormat(Qt.RichText)
        row.addWidget(text, 1)
        for browser in ("chrome", "brave"):
            btn = QPushButton(browser.capitalize())
            btn.setToolTip(f"Open this search in {browser.capitalize()}")
            btn.clicked.connect(lambda _=False, b=browser, u=link.url: open_fn(b, u))
            row.addWidget(btn)


class Window(QMainWindow):
    def __init__(self, bridge, use_mic: bool) -> None:
        super().__init__()
        self.bridge = bridge
        self.setWindowTitle("ALFRED")
        self.resize(1280, 800)
        self.setStyleSheet(STYLE)
        self._reply_open = False
        self._viewing_history = False
        self._still_shown = False

        root = QWidget(objectName="root")
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(12)

        # ---- left: chat history ---------------------------------------------------
        left = QVBoxLayout()
        left.addWidget(QLabel("Chats", objectName="head"))
        new_btn = QPushButton("+ New chat", objectName="primary")
        new_btn.clicked.connect(self.new_chat)
        left.addWidget(new_btn)
        self.history = QListWidget()
        self.history.itemClicked.connect(self._open_history)
        left.addWidget(self.history, 1)
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self.refresh_history)
        left.addWidget(refresh)
        side = QWidget()
        side.setLayout(left)
        side.setFixedWidth(230)
        outer.addWidget(side)

        # ---- centre: avatar, chat, input ------------------------------------------
        centre = QVBoxLayout()
        top = QHBoxLayout()
        self.avatar = Avatar()
        top.addWidget(self.avatar)
        status = QVBoxLayout()
        self.title = QLabel("ALFRED", objectName="head")
        self.status = QLabel("Starting… loading models", objectName="muted")
        self.mic_label = QLabel("", objectName="muted")
        self.speak_box = QCheckBox("Speak replies")
        self.speak_box.setChecked(True)
        self.speak_box.toggled.connect(bridge.set_speak)
        status.addWidget(self.title)
        status.addWidget(self.status)
        status.addWidget(self.mic_label)
        status.addWidget(self.speak_box)
        status.addStretch(1)
        top.addLayout(status, 1)
        centre.addLayout(top)

        self.chat = QTextBrowser()
        self.chat.setOpenExternalLinks(False)
        centre.addWidget(self.chat, 1)

        row = QHBoxLayout()
        self.input = QLineEdit()
        self.input.setPlaceholderText('Ask ALFRED… (or say "hello alfred")')
        self.input.returnPressed.connect(self.send)
        self.send_btn = QPushButton("Send", objectName="primary")
        self.send_btn.clicked.connect(self.send)
        self.stop_btn = QPushButton("Stop", objectName="danger")
        self.stop_btn.clicked.connect(bridge.stop)
        row.addWidget(self.input, 1)
        row.addWidget(self.send_btn)
        row.addWidget(self.stop_btn)
        centre.addLayout(row)
        centre_w = QWidget()
        centre_w.setLayout(centre)
        outer.addWidget(centre_w, 1)

        # ---- right: resources -------------------------------------------------------
        right = QVBoxLayout()
        self.frame_view = FrameView()
        self.frame_view.set_text("Camera is off")
        right.addWidget(self.frame_view)
        cam_row = QHBoxLayout()
        self.camera_btn = QPushButton("Open camera")
        self.camera_btn.setCheckable(True)
        self.camera_btn.setToolTip("Turns the camera on for a live preview.")
        self.camera_btn.toggled.connect(self.on_camera_toggled)
        self.capture_btn = QPushButton("Capture")
        self.capture_btn.setToolTip("Take one still and turn the camera off.")
        self.capture_btn.setEnabled(False)
        self.capture_btn.clicked.connect(bridge.capture)
        cam_row.addWidget(self.camera_btn)
        cam_row.addWidget(self.capture_btn)
        right.addLayout(cam_row)
        id_row = QHBoxLayout()
        self.identify_btn = QPushButton("Identify selection", objectName="primary")
        self.identify_btn.setToolTip("Identify the box you drew on the still. Without a box, the whole still.")
        self.identify_btn.setEnabled(False)
        self.identify_btn.clicked.connect(lambda: bridge.identify(self.frame_view.selection()))
        id_row.addWidget(self.identify_btn)
        right.addLayout(id_row)
        self.hint = QLabel("Open the camera, capture, then drag a box around the object.", objectName="muted")
        self.hint.setWordWrap(True)
        right.addWidget(self.hint)
        right.addWidget(QLabel("Resources", objectName="head"))
        self.topics = QLabel("Ask a question to see resources.", objectName="muted")
        self.topics.setWordWrap(True)
        right.addWidget(self.topics)
        self.passages = QLabel("", objectName="muted")
        self.passages.setWordWrap(True)
        right.addWidget(self.passages)
        self.res_scroll = QScrollArea()
        self.res_scroll.setWidgetResizable(True)
        self.res_body = QWidget()
        self.res_layout = QVBoxLayout(self.res_body)
        self.res_layout.setAlignment(Qt.AlignTop)
        self.res_scroll.setWidget(self.res_body)
        right.addWidget(self.res_scroll, 1)
        right_w = QWidget()
        right_w.setLayout(right)
        right_w.setFixedWidth(340)
        outer.addWidget(right_w)

        # ---- wiring ----------------------------------------------------------------
        bridge.state_changed.connect(self.on_state)
        bridge.user_said.connect(self.on_user)
        bridge.reply_piece.connect(self.on_piece)
        bridge.reply_done.connect(self.on_done)
        bridge.timing.connect(self.on_timing)
        bridge.resources_ready.connect(self.on_resources)
        bridge.vision_result.connect(self.on_vision)
        bridge.camera_state.connect(self.on_camera_state)
        bridge.preview.connect(self.on_preview)
        bridge.still.connect(self.on_still)
        bridge.models_ready.connect(self.on_models_ready)
        bridge.models_failed.connect(self.on_models_failed)
        bridge.mic_status.connect(lambda on, text: self.mic_label.setText(text))
        self.input.setEnabled(False)
        self.send_btn.setEnabled(False)
        self.refresh_history()

    # ---- user actions ----------------------------------------------------------------
    def send(self) -> None:
        text = self.input.text().strip()
        if not text:
            return
        self.input.clear()
        if self._viewing_history:
            self.new_chat()
        self.bridge.submit(text)

    def on_camera_toggled(self, on: bool) -> None:
        self.bridge.set_camera(on)

    def on_camera_state(self, on: bool, text: str) -> None:
        self.camera_btn.blockSignals(True)
        self.camera_btn.setChecked(on)
        self.camera_btn.blockSignals(False)
        self.camera_btn.setText("Close camera" if on else "Open camera")
        self.capture_btn.setEnabled(on)
        if on:
            self._still_shown = False          # a retake returns to the live preview
            self.frame_view.set_selectable(False)
            self.identify_btn.setEnabled(False)
            self.hint.setText("Camera on. Hold the object steady, then click Capture.")
        elif self.frame_view.selection() is None and not self._still_shown:
            self.frame_view.set_text("Camera is off")
        self.status.setText(text)

    def on_still(self, frame) -> None:
        self._still_shown = True
        self.frame_view.set_frame(frame)
        self.frame_view.set_selectable(True)
        self.identify_btn.setEnabled(True)
        self.hint.setText("Drag a box around the object, then click Identify selection. "
                          "Without a box, the whole picture is used.")

    def on_preview(self, frame) -> None:
        if not self._still_shown:
            self.frame_view.set_frame(frame)

    def on_vision(self, data: dict) -> None:
        if "error" in data:
            self.status.setText(data["error"])
            self.chat.append(f"<p style='color:#e0827a'>{html.escape(data['error'])}</p>")
            return
        sighting = data["sighting"]
        self.status.setText("Ready")
        if data.get("dark"):
            self.chat.append("<p style='color:#e0b04a'>The picture is very dark. Improve the light.</p>")
        if sighting.level == "confident":
            head = f"ALFRED sees: <b>{html.escape(sighting.best.label)}</b> ({sighting.best.probability:.0%})"
        elif sighting.level == "maybe":
            head = (f"Maybe a <b>{html.escape(sighting.best.label)}</b> "
                    f"({sighting.best.probability:.0%}). Not confident enough to look up.")
        else:
            head = "ALFRED is not sure what this is."
        self.chat.append(f"<p style='margin:8px 0 2px 0;color:#8fb3ff'>{head}</p>")
        for page in sighting.pages:
            self.chat.append(f"<p style='margin:4px 0 0 0'><b>{html.escape(page.title)}</b> "
                             f"<span style='color:#7d8ba6'>{html.escape(page.summary)}</span></p>")
        if sighting.searched:
            self.chat.append(f"<span style='color:#7d8ba6;font-size:12px'>Sent online: "
                             f"\"{html.escape(sighting.searched)}\" to Wikipedia. No picture was sent.</span>")
        if sighting.note:
            self.chat.append(f"<span style='color:#7d8ba6;font-size:12px'>{html.escape(sighting.note)}</span>")
        self._clear_resources()
        self.topics.setText("From the camera")
        for page in sighting.pages:
            self.res_layout.addWidget(ResourceCard(WebLink(page.title, page.url, "Wikipedia"), self._open))
        for link in sighting.links:
            self.res_layout.addWidget(ResourceCard(link, self._open))
        self.res_layout.addStretch(1)

    def new_chat(self) -> None:
        self._viewing_history = False
        self.chat.clear()
        self.bridge.new_chat()
        self._clear_resources()
        self.refresh_history()

    def refresh_history(self) -> None:
        self.history.clear()
        va = self.bridge.va
        if va is None:
            return
        for row in va.assistant.memory.conversation_previews(40):
            first = (row["first_user"] or "(no question)").strip().replace("\n", " ")
            when = time.strftime("%d %b %H:%M", time.localtime(_epoch(row["started_at"])))
            item = QListWidgetItem(f"{first[:40]}\n{when}")
            item.setData(Qt.UserRole, row["id"])
            self.history.addItem(item)

    def _open_history(self, item: QListWidgetItem) -> None:
        va = self.bridge.va
        if va is None:
            return
        self._viewing_history = True
        self.chat.clear()
        for m in va.assistant.memory.conversation_messages(item.data(Qt.UserRole)):
            who = "You" if m["role"] == "user" else "ALFRED"
            self._append_line(who, m["content"], m["role"] == "user")
        self.status.setText("Viewing a past chat. Send a message to start a new one.")

    # ---- events from the core thread (queued into the GUI thread) ---------------------
    def on_state(self, state: str, detail: str) -> None:
        self.avatar.set_state(state)
        if not self._viewing_history:
            self.status.setText(STATE_TEXT.get(state, state.capitalize()))

    def on_models_ready(self, text: str) -> None:
        self.status.setText(f"Ready · {text}")
        self.input.setEnabled(True)
        self.send_btn.setEnabled(True)
        self.input.setFocus()

    def on_models_failed(self, text: str) -> None:
        self.status.setText(f"Problem: {text}")
        self.chat.append(f"<p style='color:#e0827a'>{html.escape(text)}</p>")

    def on_user(self, text: str) -> None:
        self._viewing_history = False
        self._append_line("You", text, True)
        self._reply_open = False

    def on_piece(self, piece: str) -> None:
        if not self._reply_open:
            self._start_reply_block()
        cur = self.chat.textCursor()
        cur.movePosition(QTextCursor.End)
        cur.insertText(piece)
        self.chat.moveCursor(QTextCursor.End)

    def on_done(self, footer: str) -> None:
        if footer:
            self.chat.append(f"<span style='color:#7d8ba6;font-size:12px'>{html.escape(footer)}</span>")
        self._reply_open = False
        self.refresh_history()

    def on_timing(self, text: str) -> None:
        self.chat.append(f"<span style='color:#5f6e8a;font-size:11px'>[timing] {html.escape(text)}</span>")

    def on_resources(self, data: dict) -> None:
        self._clear_resources()
        topics = data.get("topics") or []
        self.topics.setText("Topics: " + (", ".join(t.capitalize() for t in topics) if topics
                                          else "general"))
        passages = data.get("passages") or []
        if passages:
            lines = [f"From your library: {h.title}, pp. {h.page_start}"
                     + (f"-{h.page_end}" if h.page_end != h.page_start else "") for h in passages[:4]]
            self.passages.setText("\n".join(lines))
        else:
            self.passages.setText("Not in your library. Showing general search pages.")
        for link in data.get("links") or []:
            self.res_layout.addWidget(ResourceCard(link, self._open))
        self.res_layout.addStretch(1)

    # ---- helpers ------------------------------------------------------------------------
    def _open(self, browser: str, url: str) -> None:
        ok, msg = resources.open_in_browser(browser, url)
        self.status.setText(msg)

    def _clear_resources(self) -> None:
        while self.res_layout.count():
            item = self.res_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.topics.setText("Ask a question to see resources.")
        self.passages.setText("")

    def _start_reply_block(self) -> None:
        self._reply_open = True
        self.chat.append("<p style='margin:8px 0 2px 0;color:#8fb3ff;font-weight:600'>ALFRED</p>")
        self.chat.append("")   # a fresh paragraph, so the streamed text starts on its own line

    def _append_line(self, who: str, text: str, is_user: bool) -> None:
        colour = "#cfe0ff" if is_user else "#8fb3ff"
        self.chat.append(
            f"<p style='margin:8px 0 2px 0;color:{colour};font-weight:600'>{who}</p>"
            f"<p style='margin:0'>{html.escape(text)}</p>")


def _epoch(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return time.time()
