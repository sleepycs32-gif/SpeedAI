"""SpeedAI desktop interface.

The UI intentionally stays small: one chat surface, one model status, and
latency feedback. Inference runs on a worker thread so the interface remains
responsive while a model is loading or generating.
"""

from __future__ import annotations

import sys
import math
from pathlib import Path

from PySide6.QtCore import QObject, QSettings, QThread, QTimer, Qt, Signal, Slot
from PySide6.QtGui import QBrush, QColor, QLinearGradient, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedLayout,
    QVBoxLayout,
    QWidget,
)

from .engine import LocalEngine
from .storage import ConversationStore


ACCENT = "#65E6A7"
MUTED = "#87968D"
PANEL = "#151A17"
PANEL_2 = "#1B231E"
BG = "#0B0F0C"


class GridBackdrop(QWidget):
    """Animated, lightweight neon grid inspired by the reference artwork."""

    def __init__(self) -> None:
        super().__init__()
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.phase = 0.0
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.advance)
        self.timer.start(33)

    @Slot()
    def advance(self) -> None:
        self.phase = (self.phase + 0.035) % (math.tau * 2)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API name
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        width = self.width()
        height = self.height()
        painter.fillRect(self.rect(), QColor(BG))

        glow_x = width * (0.56 + math.sin(self.phase * 0.42) * 0.035)
        glow_y = height * (0.94 + math.sin(self.phase * 0.31) * 0.025)
        glow = QRadialGradient(glow_x, glow_y, width * 0.72)
        glow.setColorAt(0.0, QColor(20, 150, 58, 72))
        glow.setColorAt(0.42, QColor(8, 64, 28, 28))
        glow.setColorAt(1.0, QColor(5, 8, 6, 0))
        painter.fillRect(self.rect(), QBrush(glow))

        horizon = height * (0.40 + math.sin(self.phase * 0.28) * 0.008)
        painter.setPen(QPen(QColor(57, 255, 136, 42), 1))
        for index in range(11):
            progress = index / 10
            wave = math.sin(self.phase * 1.5 + index * 0.7) * (1.4 + progress * 2.4)
            y = horizon + (height - horizon) * (progress**1.72) + wave
            painter.drawLine(0, int(y), width, int(y))

        vanishing_x = width * 0.56
        for x in range(-width, width * 2, 120):
            drift = math.sin(self.phase * 0.8 + x * 0.004) * 10
            painter.drawLine(int(vanishing_x + drift), int(horizon), x, height)

        scan_y = horizon + ((height - horizon) * ((self.phase * 0.12) % 1.0))
        scan = QLinearGradient(0, scan_y - 20, 0, scan_y + 20)
        scan.setColorAt(0.0, QColor(57, 255, 136, 0))
        scan.setColorAt(0.5, QColor(57, 255, 136, 34))
        scan.setColorAt(1.0, QColor(57, 255, 136, 0))
        painter.fillRect(0, int(scan_y - 20), width, 40, QBrush(scan))


class InferenceWorker(QObject):
    """Owns the model and performs all inference away from the UI thread."""

    model_loaded = Signal(str)
    token = Signal(str)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.engine: LocalEngine | None = None

    @Slot(str)
    def load_model(self, path: str) -> None:
        try:
            if self.engine is not None:
                self.engine.close()
            self.engine = LocalEngine(path)
            self.engine.load()
            self.model_loaded.emit(path)
        except (FileNotFoundError, RuntimeError) as exc:
            self.engine = None
            self.failed.emit(str(exc))
        except Exception as exc:  # noqa: BLE001 - surface backend-specific errors in the UI
            self.engine = None
            self.failed.emit(f"Model could not be loaded: {exc}")

    @Slot(str)
    def generate(self, messages: object) -> None:
        if self.engine is None:
            self.failed.emit("Choose a GGUF model before sending a message.")
            return
        try:
            if not isinstance(messages, list) or not messages:
                self.failed.emit("No conversation messages were provided.")
                return
            stream, metrics = self.engine.stream_chat(messages)
            for text in stream:
                self.token.emit(text)
            self.finished.emit(metrics)
        except Exception as exc:  # noqa: BLE001 - surface backend-specific errors in the UI
            self.failed.emit(str(exc))

    @Slot()
    def stop_generation(self) -> None:
        if self.engine is not None:
            self.engine.stop()


class MessageBubble(QFrame):
    def __init__(self, text: str, *, user: bool) -> None:
        super().__init__()
        self.setObjectName("userBubble" if user else "assistantBubble")
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        self.setMaximumWidth(760)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 13, 18, 15)
        layout.setSpacing(6)
        role = QLabel("YOU" if user else "SPEEDAI")
        role.setObjectName("messageRole")
        layout.addWidget(role)
        label = QLabel(text)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        label.setObjectName("messageText")
        layout.addWidget(label)
        self.label = label


class ChatView(QWidget):
    def __init__(self) -> None:
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.viewport().setStyleSheet("background: transparent;")

        self.content = QWidget()
        self.messages = QVBoxLayout(self.content)
        self.messages.setContentsMargins(4, 4, 16, 4)
        self.messages.setSpacing(12)
        self.messages.addStretch()
        self.scroll.setWidget(self.content)
        outer.addWidget(self.scroll)

    def add_message(self, text: str, *, user: bool) -> MessageBubble:
        bubble = MessageBubble(text, user=user)
        self.messages.insertWidget(
            self.messages.count() - 1,
            bubble,
            alignment=Qt.AlignmentFlag.AlignRight if user else Qt.AlignmentFlag.AlignLeft,
        )
        self.scroll_to_bottom()
        return bubble

    def scroll_to_bottom(self) -> None:
        bar = self.scroll.verticalScrollBar()
        bar.setValue(bar.maximum())


class MainWindow(QMainWindow):
    load_requested = Signal(str)
    generate_requested = Signal(object)
    stop_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("SpeedAI")
        self.resize(1360, 860)
        self.setMinimumSize(900, 640)
        self.current_model: Path | None = None
        self.current_assistant: MessageBubble | None = None
        self.current_conversation_id: int | None = None
        self.generating = False
        self.store = ConversationStore()
        self.settings = QSettings("SpeedAI", "SpeedAI")
        self.started_at_label = "Ready"

        self.thread = QThread(self)
        self.worker = InferenceWorker()
        self.worker.moveToThread(self.thread)
        self.load_requested.connect(self.worker.load_model)
        self.generate_requested.connect(self.worker.generate)
        self.stop_requested.connect(
            self.worker.stop_generation,
            Qt.ConnectionType.DirectConnection,
        )
        self.worker.model_loaded.connect(self.on_model_loaded)
        self.worker.token.connect(self.on_token)
        self.worker.finished.connect(self.on_finished)
        self.worker.failed.connect(self.on_error)
        self.thread.start()

        self.setStyleSheet(self.stylesheet())
        self.build_ui()
        self.refresh_recent()
        self.restore_last_model()

    def build_ui(self) -> None:
        foreground = QWidget()
        foreground.setObjectName("appForeground")
        foreground_layout = QHBoxLayout(foreground)
        foreground_layout.setContentsMargins(0, 0, 0, 0)
        foreground_layout.setSpacing(0)
        self.setCentralWidget(foreground)

        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(238)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(18, 20, 16, 16)
        side.setSpacing(12)

        brand = QHBoxLayout()
        brand.setContentsMargins(0, 0, 0, 0)
        brand.setSpacing(0)
        brand_speed = QLabel("Speed")
        brand_speed.setObjectName("brandSpeed")
        brand_ai = QLabel("AI")
        brand_ai.setObjectName("brandAi")
        brand.addWidget(brand_speed)
        brand.addWidget(brand_ai)
        side.addLayout(brand)

        new_chat = QPushButton("＋  New chat")
        new_chat.setObjectName("newChat")
        new_chat.clicked.connect(self.reset_chat)
        side.addWidget(new_chat)

        recent_label = QLabel("RECENT")
        recent_label.setObjectName("sectionLabel")
        side.addWidget(recent_label)

        recent_holder = QWidget()
        self.recent_list = QVBoxLayout(recent_holder)
        self.recent_list.setContentsMargins(0, 0, 0, 0)
        self.recent_list.setSpacing(2)
        self.recent_scroll = QScrollArea()
        self.recent_scroll.setObjectName("recentScroll")
        self.recent_scroll.setWidgetResizable(True)
        self.recent_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.recent_scroll.setWidget(recent_holder)
        self.recent_scroll.viewport().setStyleSheet("background: transparent;")
        side.addWidget(self.recent_scroll, 1)

        sidebar_footer = QVBoxLayout()
        sidebar_footer.setSpacing(6)
        footer_title = QLabel("LOCAL BY DESIGN")
        footer_title.setObjectName("sectionLabel")
        footer_copy = QLabel("Your model stays on this computer.")
        footer_copy.setObjectName("sidebarFooterCopy")
        sidebar_footer.addWidget(footer_title)
        sidebar_footer.addWidget(footer_copy)
        side.addLayout(sidebar_footer)

        foreground_layout.addWidget(sidebar)

        main = QWidget()
        main.setObjectName("mainWorkspace")
        main_layout = QVBoxLayout(main)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        header = QFrame()
        header.setObjectName("header")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(34, 18, 34, 16)
        header_layout.setSpacing(14)
        title = QLabel("Chat")
        title.setObjectName("screenTitle")
        header_layout.addWidget(title)
        header_layout.addStretch()
        fast_local = QLabel("NO MODEL")
        fast_local.setObjectName("fastLocal")
        self.local_badge = fast_local
        header_layout.addWidget(fast_local)
        self.model_button = QPushButton("Choose model  ›")
        self.model_button.setObjectName("modelButton")
        self.model_button.clicked.connect(self.choose_model)
        header_layout.addWidget(self.model_button)
        # Kept as an internal state label for generation logic; intentionally
        # not rendered in the minimal interface.
        self.status = QLabel()
        main_layout.addWidget(header)

        self.welcome = QWidget()
        self.welcome.setObjectName("welcome")
        welcome_layout = QVBoxLayout(self.welcome)
        welcome_layout.setContentsMargins(64, 52, 64, 36)
        welcome_layout.setSpacing(18)
        welcome_layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)

        signal = QHBoxLayout()
        signal.setSpacing(9)
        signal_bar = QLabel()
        signal_bar.setObjectName("signalBar")
        signal_bar.setFixedSize(28, 3)
        signal.addWidget(signal_bar)
        signal_label = QLabel("YOUR PRIVATE AI WORKSPACE")
        signal_label.setObjectName("signalLabel")
        signal.addWidget(signal_label)
        signal.addStretch()
        welcome_layout.addLayout(signal)

        headline = QLabel("What can I help\nyou think through?")
        headline.setObjectName("headline")
        subhead = QLabel("Fast, useful answers from a model running right here on your computer.")
        subhead.setObjectName("subhead")
        welcome_layout.addWidget(headline)
        welcome_layout.addWidget(subhead)

        quick_row = QHBoxLayout()
        quick_row.setSpacing(8)
        for text in ("Summarize notes", "Brainstorm ideas", "Explain a concept"):
            button = QPushButton(text)
            button.setObjectName("quickButton")
            button.setFixedHeight(36)
            button.clicked.connect(lambda _checked=False, value=text: self.set_prompt(value + ": "))
            quick_row.addWidget(button)
        quick_row.addStretch()
        welcome_layout.addSpacing(8)
        welcome_layout.addLayout(quick_row)

        welcome_layout.addSpacing(16)
        model_hint = QLabel("Choose a model above to start a conversation.")
        model_hint.setObjectName("modelHint")
        welcome_layout.addWidget(model_hint)
        main_layout.addWidget(self.welcome, 1)

        self.chat = ChatView()
        self.chat.setObjectName("chatView")
        self.chat.hide()
        main_layout.addWidget(self.chat, 1)

        composer = QFrame()
        composer.setObjectName("composer")
        composer_layout = QHBoxLayout(composer)
        composer_layout.setContentsMargins(14, 10, 10, 10)
        self.prompt = QLineEdit()
        self.prompt.setPlaceholderText("Message SpeedAI…")
        self.prompt.returnPressed.connect(self.send_message)
        composer_layout.addWidget(self.prompt)
        composer_layout.addStretch()
        keyboard_hint = QLabel("Enter to send")
        keyboard_hint.setObjectName("metrics")
        composer_layout.addWidget(keyboard_hint)
        self.send_button = QPushButton("Send  →")
        self.send_button.setObjectName("sendButton")
        self.send_button.clicked.connect(self.send_message)
        composer_layout.addWidget(self.send_button)
        main_layout.addWidget(composer)

        footer = QHBoxLayout()
        self.metrics = QLabel("Choose a model to begin")
        self.metrics.setObjectName("metrics")
        footer.addWidget(self.metrics)
        footer.addStretch()
        offline = QLabel("LOCAL MODEL  ·  PRIVATE BY DEFAULT")
        offline.setObjectName("metrics")
        footer.addWidget(offline)
        main_layout.addLayout(footer)
        foreground_layout.addWidget(main, 1)

    def choose_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose a GGUF model", "", "GGUF models (*.gguf)")
        if not path:
            return
        self.current_model = Path(path)
        self.local_badge.setText("LOADING MODEL")
        self.status.setText("LOCAL  •  LOADING")
        self.model_button.setText(f"{self.current_model.name}  ›")
        self.send_button.setEnabled(False)
        self.metrics.setText("Loading model…")
        self.load_requested.emit(path)

    def restore_last_model(self) -> None:
        saved_path = self.settings.value("last_model", "", str)
        if not saved_path or not Path(saved_path).is_file():
            return
        self.current_model = Path(saved_path)
        self.local_badge.setText("LOADING MODEL")
        self.model_button.setText(f"{self.current_model.name}  ›")
        self.send_button.setEnabled(False)
        self.metrics.setText("Loading last model…")
        self.load_requested.emit(saved_path)

    def refresh_recent(self) -> None:
        while self.recent_list.count():
            item = self.recent_list.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()

        conversations = self.store.list_conversations()
        if not conversations:
            empty = QLabel("No conversations yet")
            empty.setObjectName("mutedText")
            self.recent_list.addWidget(empty)
            return

        for summary in conversations:
            button = QPushButton(summary.title)
            button.setObjectName(
                "recentActive" if summary.id == self.current_conversation_id else "recentItem"
            )
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(
                lambda _checked=False, conversation_id=summary.id: self.load_conversation(conversation_id)
            )
            self.recent_list.addWidget(button)

    def clear_messages(self) -> None:
        while self.chat.messages.count() > 1:
            item = self.chat.messages.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()

    def load_conversation(self, conversation_id: int) -> None:
        summary = next(
            (item for item in self.store.list_conversations() if item.id == conversation_id),
            None,
        )
        if summary is None:
            return

        self.current_conversation_id = conversation_id
        self.clear_messages()
        for role, content in self.store.get_messages(conversation_id):
            self.chat.add_message(content, user=role == "user")
        self.welcome.hide()
        self.chat.show()
        self.metrics.setText(f"Loaded  •  {summary.title}")
        if summary.model_path and Path(summary.model_path).is_file():
            self.current_model = Path(summary.model_path)
            self.model_button.setText(f"{self.current_model.name}  ›")
            self.send_button.setEnabled(False)
            self.load_requested.emit(str(self.current_model))
        else:
            self.send_button.setEnabled(False)
        self.refresh_recent()

    @Slot(str)
    def on_model_loaded(self, path: str) -> None:
        self.local_badge.setText("MODEL READY")
        self.status.setText("LOCAL  •  READY")
        self.send_button.setEnabled(True)
        self.settings.setValue("last_model", path)
        self.metrics.setText(f"Ready  •  {Path(path).name}")

    @Slot(str)
    def on_error(self, message: str) -> None:
        self.generating = False
        self.local_badge.setText("MODEL ERROR")
        self.status.setText("LOCAL  •  ERROR")
        self.send_button.setEnabled(False)
        self.send_button.setText("Send  →")
        self.metrics.setText(f"Error  •  {message[:100]}")
        QMessageBox.warning(self, "SpeedAI", message)

    def set_prompt(self, text: str) -> None:
        self.prompt.setText(text)
        self.prompt.setFocus()

    def send_message(self) -> None:
        if self.generating:
            self.stop_requested.emit()
            self.metrics.setText("Stopping…")
            return
        text = self.prompt.text().strip()
        if not text or self.current_model is None or not self.send_button.isEnabled():
            return
        self.welcome.hide()
        self.chat.show()
        if self.current_conversation_id is None:
            self.current_conversation_id = self.store.create_conversation(
                text,
                str(self.current_model) if self.current_model else None,
            )
        self.store.save_message(self.current_conversation_id, "user", text)
        self.refresh_recent()
        self.chat.add_message(text, user=True)
        self.current_assistant = self.chat.add_message("", user=False)
        self.prompt.clear()
        self.generating = True
        self.local_badge.setText("GENERATING")
        self.send_button.setEnabled(True)
        self.send_button.setText("Stop  ■")
        self.status.setText("LOCAL  •  THINKING")
        self.metrics.setText("Generating…")
        history = [
            {"role": role, "content": content}
            for role, content in self.store.get_messages(self.current_conversation_id)
        ]
        self.generate_requested.emit(history)

    @Slot(str)
    def on_token(self, text: str) -> None:
        if self.current_assistant is None:
            return
        self.current_assistant.label.setText(self.current_assistant.label.text() + text)
        self.chat.scroll_to_bottom()

    @Slot(object)
    def on_finished(self, metrics: object) -> None:
        if self.current_assistant is not None and self.current_conversation_id is not None:
            self.store.save_message(
                self.current_conversation_id,
                "assistant",
                self.current_assistant.label.text(),
            )
            self.refresh_recent()
        self.generating = False
        self.local_badge.setText("MODEL READY")
        self.send_button.setEnabled(True)
        self.send_button.setText("Send  →")
        self.status.setText("LOCAL  •  READY")
        first = metrics.get("time_to_first_token") if isinstance(metrics, dict) else None
        total = metrics.get("total_seconds") if isinstance(metrics, dict) else None
        first_text = f"{float(first):.2f}s" if first is not None else "n/a"
        total_text = f"{float(total):.2f}s" if total is not None else "n/a"
        self.metrics.setText(f"First token {first_text}  •  Total {total_text}")
        self.current_assistant = None

    def reset_chat(self) -> None:
        if self.generating:
            self.stop_requested.emit()
            self.generating = False
        self.current_conversation_id = None
        self.clear_messages()
        self.chat.hide()
        self.welcome.show()
        self.metrics.setText("Ready")
        self.refresh_recent()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        self.thread.quit()
        self.thread.wait(2000)
        event.accept()

    @staticmethod
    def stylesheet() -> str:
        return f"""
            QWidget {{ color: #E6EEE8; font-family: Arial; font-size: 13px; }}
            QMainWindow {{ background: {BG}; }}
            #appForeground {{ background: {BG}; }}
            #mainWorkspace, #welcome, #chatView {{ background: transparent; }}
            #sidebar {{ background: #101512; border-right: 1px solid #202923; }}
            #brandSpeed, #brandAi {{ font-family: Arial; font-size: 23px; font-weight: 700; }}
            #brandSpeed {{ color: #EEF5EF; }}
            #brandAi {{ color: {ACCENT}; }}
            #newChat, #modelButton, #quickButton {{ background: {PANEL_2}; border: 1px solid #28332C; border-radius: 10px; padding: 10px 12px; color: #D6E3D9; text-align: left; }}
            #newChat:hover, #modelButton:hover, #quickButton:hover {{ border-color: {ACCENT}; background: #202A23; }}
            #sectionLabel {{ color: #829087; font-size: 10px; font-weight: 700; letter-spacing: 1.2px; }}
            #mutedText {{ color: {MUTED}; padding: 6px 0; }}
            #recentScroll {{ background: transparent; }}
            #recentActive, #recentItem {{ border: none; border-radius: 8px; padding: 10px 11px; text-align: left; font-size: 12px; }}
            #recentActive {{ background: #1D2821; color: #E5F0E8; border-left: 2px solid {ACCENT}; }}
            #recentItem {{ background: transparent; color: {MUTED}; }}
            #recentItem:hover {{ background: #1A211C; color: #E5F0E8; }}
            #activeDot {{ background: {ACCENT}; border-radius: 2px; }}
            #recentDot {{ background: #46534A; border-radius: 2px; }}
            #sidebarFooterCopy {{ color: {MUTED}; font-size: 11px; line-height: 17px; }}
            #header {{ background: #0F1411; border-bottom: 1px solid #202923; }}
            #screenTitle {{ font-size: 16px; font-weight: 650; color: #E8F0E9; }}
            #fastLocal, #signalLabel {{ color: {ACCENT}; font-size: 10px; font-weight: 700; letter-spacing: 1.1px; }}
            #signalBar {{ background: {ACCENT}; border-radius: 2px; }}
            #headline {{ color: #EEF5EF; font-size: 38px; font-weight: 650; }}
            #subhead {{ color: {MUTED}; font-size: 15px; padding-top: 6px; }}
            #quickButton {{ border-radius: 18px; padding: 9px 14px; color: #D6E3D9; font-size: 12px; }}
            #modelHint {{ color: #9BAAA0; font-size: 13px; padding: 8px 0; }}
            #composer {{ background: #151B17; border: 1px solid #303B33; border-radius: 14px; }}
            #composer:focus-within {{ border-color: {ACCENT}; }}
            QLineEdit {{ background: transparent; border: none; padding: 8px 6px; color: #F0F5F1; font-size: 14px; }}
            #sendButton {{ background: {ACCENT}; border: none; border-radius: 9px; color: #092016; font-weight: 700; padding: 10px 17px; }}
            #sendButton:hover {{ background: #7CEBB5; }}
            #sendButton:disabled {{ background: #30483A; color: #8CA497; }}
            #metrics, QLabel {{ color: {MUTED}; }}
            #userBubble {{ background: #202B23; border: 1px solid #35453A; border-radius: 15px; }}
            #assistantBubble {{ background: #121714; border: 1px solid #242E27; border-radius: 15px; }}
            #messageRole {{ color: {ACCENT}; font-size: 9px; font-weight: 700; letter-spacing: 1px; }}
            #messageText {{ color: #E0E9E2; font-size: 14px; }}
            QScrollBar:vertical {{ background: transparent; width: 7px; margin: 2px; }}
            QScrollBar::handle:vertical {{ background: #344138; border-radius: 3px; min-height: 28px; }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
        """


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("SpeedAI")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
