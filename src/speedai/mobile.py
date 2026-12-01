"""Phone-first SpeedAI interface built with Kivy.

The view delegates model work to a background worker and the shared inference
backend, which selects llama.cpp on Android and llama-cpp-python on desktop.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable

from kivy.app import App
from kivy.clock import Clock
from kivy.metrics import dp
from kivy.properties import BooleanProperty, StringProperty
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.filechooser import FileChooserListView
from kivy.uix.label import Label
from kivy.uix.modalview import ModalView
from kivy.uix.screenmanager import Screen, ScreenManager
from kivy.uix.scrollview import ScrollView
from kivy.uix.textinput import TextInput

from .backend import InferenceBackend, create_backend
from .storage import ConversationStore


BG = (0.02, 0.03, 0.025, 1)
PANEL = (0.055, 0.085, 0.065, 1)
PANEL_RAISED = (0.075, 0.12, 0.09, 1)
NEON = (0.22, 1, 0.53, 1)
TEXT = (0.9, 0.97, 0.92, 1)
SOFT = (0.78, 0.89, 0.8, 1)
MUTED = (0.48, 0.61, 0.53, 1)


class SpeedAIApp(App):
    """Compact mobile chat app with local model and conversation controls."""

    model_status = StringProperty("Choose a model to begin")
    model_name = StringProperty("No model selected")
    generating = BooleanProperty(False)

    def build(self) -> BoxLayout:
        self.title = "SpeedAI"
        self.store = ConversationStore(Path(self.user_data_dir) / "speedai.sqlite3")
        self.engine: InferenceBackend | None = None
        self.current_model: Path | None = None
        self.conversation_id: int | None = None
        self.assistant_label: Label | None = None
        self.messages_layout: BoxLayout | None = None
        self.chat_scroll: ScrollView | None = None

        root = BoxLayout(orientation="vertical", spacing=dp(8), padding=(dp(16), dp(12)))
        root.canvas.before.clear()
        with root.canvas.before:
            from kivy.graphics import Color, Rectangle

            Color(*BG)
            self._background = Rectangle(pos=root.pos, size=root.size)
        root.bind(pos=self._sync_background, size=self._sync_background)

        top = BoxLayout(size_hint_y=None, height=dp(42), spacing=dp(8))
        top.add_widget(self._label("SPEED", 16, TEXT, bold=True, font="RobotoMono-Regular.ttf"))
        top.add_widget(self._label("AI", 16, NEON, bold=True, font="RobotoMono-Regular.ttf", width=dp(24)))
        top.add_widget(Label())
        top.add_widget(self._button("●  LOCAL", self.show_model_picker, accent=True, width=dp(82)))
        root.add_widget(top)

        self.views = ScreenManager()
        home_screen = Screen(name="home")
        self.home = BoxLayout(orientation="vertical", spacing=dp(12), padding=(dp(8), dp(14)))
        self.home.add_widget(self._label("PRIVATE AI / READY", 10, NEON, mono=True, height=dp(20)))
        self.home.add_widget(self._label("Ask. Think.\nMove.", 36, TEXT, bold=True, height=dp(100)))
        self.home.add_widget(self._label("Fast answers from a model that stays on your device.", 14, MUTED, height=dp(46)))
        self.home.add_widget(self._status_card())
        self.home.add_widget(self._label("QUICK START", 10, MUTED, mono=True, height=dp(22)))

        actions = BoxLayout(spacing=dp(10), size_hint_y=None, height=dp(152))
        left = BoxLayout(orientation="vertical", spacing=dp(10))
        right = BoxLayout(orientation="vertical", spacing=dp(10))
        for title in ("Explain this", "Summarize"):
            left.add_widget(self._quick_button(title))
        for title in ("Brainstorm", "Draft a reply"):
            right.add_widget(self._quick_button(title))
        actions.add_widget(left)
        actions.add_widget(right)
        self.home.add_widget(actions)
        self.home.add_widget(Label())
        home_screen.add_widget(self.home)
        self.views.add_widget(home_screen)

        self.chat_scroll = ScrollView(size_hint=(1, 1), do_scroll_x=False)
        self.messages_layout = BoxLayout(orientation="vertical", spacing=dp(12), size_hint_y=None, padding=(0, dp(8)))
        self.messages_layout.bind(minimum_height=self.messages_layout.setter("height"))
        self.chat_scroll.add_widget(self.messages_layout)
        chat_screen = Screen(name="chat")
        chat_screen.add_widget(self.chat_scroll)
        self.views.add_widget(chat_screen)
        root.add_widget(self.views)

        composer = BoxLayout(size_hint_y=None, height=dp(62), spacing=dp(8), padding=(dp(12), dp(8)))
        self.prompt = TextInput(
            hint_text="Write a message…",
            multiline=True,
            size_hint=(1, 1),
            background_normal="",
            background_active="",
            background_color=PANEL_RAISED,
            foreground_color=TEXT,
            hint_text_color=MUTED,
            cursor_color=NEON,
            padding=(dp(8), dp(10)),
        )
        composer.add_widget(self.prompt)
        self.send_button = self._button("➤", self.send_or_stop, accent=True, width=dp(48))
        composer.add_widget(self.send_button)
        root.add_widget(composer)
        root.add_widget(self._label("WARM MODEL  •  OFFLINE", 9, MUTED, mono=True, height=dp(16)))

        nav = BoxLayout(size_hint_y=None, height=dp(48), spacing=dp(8))
        nav.add_widget(self._button("CHAT", self.new_chat, accent=True))
        nav.add_widget(self._button("MODELS", self.show_model_picker))
        nav.add_widget(self._button("HISTORY", self.show_history))
        root.add_widget(nav)
        self._restore_model()
        return root

    def _sync_background(self, widget: BoxLayout, _value: object) -> None:
        self._background.pos = widget.pos
        self._background.size = widget.size

    @staticmethod
    def _label(
        text: str,
        size: int,
        color: tuple[float, float, float, float],
        *,
        bold: bool = False,
        mono: bool = False,
        font: str | None = None,
        width: float | None = None,
        height: float | None = None,
    ) -> Label:
        label = Label(
            text=text,
            font_size=sp(size),
            color=color,
            bold=bold,
            font_name=font or ("RobotoMono-Regular.ttf" if mono else "Roboto"),
            halign="left",
            valign="middle",
            size_hint_x=None if width else 1,
            size_hint_y=None if height else 1,
            width=width or 0,
            height=height or 0,
        )
        label.bind(size=lambda obj, _: setattr(obj, "text_size", (obj.width, None)))
        return label

    @staticmethod
    def _button(text: str, callback: Callable, *, accent: bool = False, width: float | None = None) -> Button:
        button = Button(
            text=text,
            size_hint_x=None if width else 1,
            width=width or 0,
            background_normal="",
            background_down="",
            background_color=NEON if accent else PANEL,
            color=BG if accent else SOFT,
            font_size=sp(11),
            bold=accent,
        )
        button.bind(on_release=lambda *_: callback())
        return button

    def _quick_button(self, title: str) -> Button:
        button = self._button(title, lambda: self._use_quick_prompt(title))
        button.background_color = PANEL
        button.size_hint_y = 1
        return button

    def _status_card(self) -> Button:
        card = self._button("●  No model selected  ·  CHOOSE MODEL", self.show_model_picker)
        card.size_hint_y = None
        card.height = dp(46)
        card.background_color = PANEL_RAISED
        card.color = SOFT
        self.status_card = card
        return card

    def _restore_model(self) -> None:
        path = self.store.get_setting("last_model")
        if path and Path(path).is_file():
            self._load_model(Path(path))

    def show_model_picker(self) -> None:
        try:
            from plyer import filechooser

            filechooser.open_file(
                filters=[("GGUF models", "*.gguf")],
                on_selection=lambda selection: self._select_file(selection),
            )
        except (ImportError, NotImplementedError):
            picker = ModalView(size_hint=(0.94, 0.86), background_color=BG)
            content = BoxLayout(orientation="vertical", padding=dp(12), spacing=dp(8))
            chooser = FileChooserListView(filters=["*.gguf"], path=str(Path.home()))
            content.add_widget(chooser)
            content.add_widget(self._button("Load selected model", lambda: self._select_file(chooser.selection, picker), accent=True))
            picker.add_widget(content)
            picker.open()

    def _select_file(self, selection: object, modal: ModalView | None = None) -> None:
        paths = selection if isinstance(selection, (list, tuple)) else []
        if paths:
            if modal:
                modal.dismiss()
            self._load_model(Path(str(paths[0])))

    def _load_model(self, path: Path) -> None:
        self.current_model = path
        self.model_name = path.name
        self.model_status = "Loading model…"
        self.status_card.text = f"◌  {path.name}  ·  LOADING"
        self.send_button.disabled = True
        self.store.set_setting("last_model", str(path))

        def worker() -> None:
            try:
                if self.engine:
                    self.engine.close()
                engine = create_backend(path)
                engine.load()
                self.engine = engine
                Clock.schedule_once(lambda _dt: self._model_loaded(path), 0)
            except Exception as exc:  # backend-specific errors become visible UI state
                Clock.schedule_once(lambda _dt, message=str(exc): self._set_error(message), 0)

        threading.Thread(target=worker, daemon=True).start()

    def _model_loaded(self, path: Path) -> None:
        self.model_status = "Ready"
        self.status_card.text = f"●  {path.name}  ·  READY"
        self.status_card.color = NEON
        self.send_button.disabled = False

    def _set_error(self, message: str) -> None:
        self.model_status = message
        self.status_card.text = f"!  {message[:44]}"
        self.status_card.color = (1, 0.45, 0.38, 1)
        self.send_button.disabled = False

    def _use_quick_prompt(self, title: str) -> None:
        prompts = {
            "Explain this": "Explain this simply: ",
            "Brainstorm": "Help me brainstorm ideas for ",
            "Summarize": "Summarize this: ",
            "Draft a reply": "Draft a concise reply to: ",
        }
        self.prompt.text = prompts[title]
        self.prompt.focus = True

    def _show_chat(self) -> None:
        self.views.current = "chat"

    def _add_message(self, text: str, *, user: bool) -> Label:
        bubble = Label(
            text=text,
            size_hint_y=None,
            height=dp(48),
            padding=(dp(12), dp(10)),
            color=TEXT if user else SOFT,
            halign="right" if user else "left",
            valign="middle",
            text_size=(self.root.width * 0.84, None),
        )
        bubble.bind(texture_size=lambda obj, size: setattr(obj, "height", max(dp(42), size[1] + dp(18))))
        self.messages_layout.add_widget(bubble)
        self.chat_scroll.scroll_y = 0
        return bubble

    def send_or_stop(self) -> None:
        if self.generating:
            if self.engine:
                self.engine.stop()
            self.send_button.text = "Stopping"
            return
        prompt = self.prompt.text.strip()
        if not prompt:
            return
        if not self.engine:
            self._set_error("Choose a local GGUF model first")
            return

        self.prompt.text = ""
        self._show_chat()
        if self.conversation_id is None:
            self.conversation_id = self.store.create_conversation(prompt, str(self.current_model))
        self.store.save_message(self.conversation_id, "user", prompt)
        self._add_message(prompt, user=True)
        self.assistant_label = self._add_message("", user=False)
        history = [
            {"role": role, "content": content}
            for role, content in self.store.get_messages(self.conversation_id)
        ]
        self.generating = True
        self.send_button.text = "■"
        self.send_button.background_color = PANEL_RAISED

        def worker() -> None:
            try:
                stream, _metrics = self.engine.stream_chat(history)
                answer = ""
                for chunk in stream:
                    answer += chunk
                    Clock.schedule_once(lambda _dt, part=chunk: self._append_token(part), 0)
                Clock.schedule_once(lambda _dt, result=answer: self._generation_finished(result), 0)
            except Exception as exc:
                Clock.schedule_once(lambda _dt, message=str(exc): self._generation_failed(message), 0)

        threading.Thread(target=worker, daemon=True).start()

    def _append_token(self, token: str) -> None:
        if self.assistant_label:
            self.assistant_label.text += token

    def _generation_finished(self, answer: str) -> None:
        self.generating = False
        self.send_button.text = "➤"
        self.send_button.background_color = NEON
        if answer and self.conversation_id is not None:
            self.store.save_message(self.conversation_id, "assistant", answer)
        self.store.touch_conversation(self.conversation_id)

    def _generation_failed(self, message: str) -> None:
        self.generating = False
        self.send_button.text = "➤"
        self._set_error(message)

    def new_chat(self) -> None:
        if self.generating:
            return
        self.conversation_id = None
        self.messages_layout.clear_widgets()
        self.views.current = "home"

    def show_history(self) -> None:
        rows = self.store.list_conversations(limit=30)
        modal = ModalView(size_hint=(0.92, 0.8), background_color=BG)
        content = BoxLayout(orientation="vertical", padding=dp(14), spacing=dp(8))
        content.add_widget(self._label("RECENT CHATS", 12, NEON, mono=True, height=dp(30)))
        scroll = ScrollView()
        items = BoxLayout(orientation="vertical", size_hint_y=None, spacing=dp(6))
        items.bind(minimum_height=items.setter("height"))
        for conversation in rows:
            button = self._button(conversation.title, lambda row=conversation: self._open_conversation(row.id, modal))
            button.size_hint_y = None
            button.height = dp(48)
            items.add_widget(button)
        scroll.add_widget(items)
        content.add_widget(scroll)
        content.add_widget(self._button("Close", modal.dismiss))
        modal.add_widget(content)
        modal.open()

    def _open_conversation(self, conversation_id: int, modal: ModalView) -> None:
        self.conversation_id = conversation_id
        summary = next(
            (row for row in self.store.list_conversations(limit=100) if row.id == conversation_id),
            None,
        )
        if summary and summary.model_path:
            model_path = Path(summary.model_path)
            if model_path.is_file() and model_path != self.current_model:
                self._load_model(model_path)
        self.messages_layout.clear_widgets()
        for role, content in self.store.get_messages(conversation_id):
            self._add_message(content, user=role == "user")
        modal.dismiss()
        self._show_chat()


def sp(value: int) -> float:
    """Scale text sizes using Kivy's density-aware metrics."""
    return dp(value)


def main() -> None:
    SpeedAIApp().run()


if __name__ == "__main__":
    main()
