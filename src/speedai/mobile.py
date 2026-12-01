"""Phone-first SpeedAI interface built with Kivy.

The view delegates model work to a background worker and the shared inference
backend, which selects llama.cpp on Android and llama-cpp-python on desktop.
"""

from __future__ import annotations

import os
import json
import re
import shutil
import ssl
import sys
import threading
import time
from pathlib import Path
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.parse import quote, unquote, urlparse
from urllib.request import Request, urlopen

from kivy.app import App
from kivy.clock import Clock
from kivy.metrics import dp
from kivy.properties import BooleanProperty, StringProperty
from kivy.uix.anchorlayout import AnchorLayout
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.filechooser import FileChooserListView
from kivy.uix.gridlayout import GridLayout
from kivy.uix.label import Label
from kivy.uix.modalview import ModalView
from kivy.uix.screenmanager import Screen, ScreenManager
from kivy.uix.scrollview import ScrollView
from kivy.uix.textinput import TextInput
from kivy.uix.widget import Widget

from .backend import InferenceBackend, create_backend
from .storage import ConversationStore


BG = (11 / 255, 15 / 255, 12 / 255, 1)
PANEL = (21 / 255, 26 / 255, 23 / 255, 1)
PANEL_RAISED = (27 / 255, 35 / 255, 30 / 255, 1)
NEON = (101 / 255, 230 / 255, 167 / 255, 1)
TEXT = (0.9, 0.97, 0.92, 1)
SOFT = (0.78, 0.89, 0.8, 1)
MUTED = (0.53, 0.59, 0.55, 1)
LINE = (0.15, 0.19, 0.16, 1)


class SurfaceButton(Button):
    """Button with a clean rounded surface that looks consistent on Android."""

    def __init__(self, surface: tuple[float, float, float, float], **kwargs) -> None:
        from kivy.graphics import Color, RoundedRectangle

        super().__init__(background_normal="", background_down="", background_color=(0, 0, 0, 0), **kwargs)
        with self.canvas.before:
            self._surface_color = Color(*surface)
            self._surface_rect = RoundedRectangle(pos=self.pos, size=self.size, radius=[dp(13)])
        self.bind(pos=self._sync_surface, size=self._sync_surface)

    def _sync_surface(self, *_args: object) -> None:
        self._surface_rect.pos = self.pos
        self._surface_rect.size = self.size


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

        root = BoxLayout(orientation="vertical", spacing=0, padding=0)
        root.canvas.before.clear()
        with root.canvas.before:
            from kivy.graphics import Color, Line, Rectangle

            Color(*BG)
            self._background = Rectangle(pos=root.pos, size=root.size)
            Color(57 / 255, 255 / 255, 136 / 255, 0.12)
            self._grid_rows = [Line(points=(0, 0, 0, 0), width=dp(0.55)) for _ in range(11)]
            Color(57 / 255, 255 / 255, 136 / 255, 0.10)
            self._grid_rays = [Line(points=(0, 0, 0, 0), width=dp(0.55)) for _ in range(19)]
            Color(57 / 255, 255 / 255, 136 / 255, 0.035)
            self._scan_glow = Rectangle(pos=(0, 0), size=(0, dp(32)))
        self._background_phase = 0.0
        root.bind(pos=self._sync_background, size=self._sync_background)

        top = BoxLayout(size_hint_y=None, height=dp(54), spacing=dp(8), padding=(dp(12), dp(6)))
        self.sidebar_button = self._button("Menu", self.show_history, width=dp(52))
        top.add_widget(self.sidebar_button)
        self.model_button = self._button("SpeedAI", self.show_models)
        self.model_button.color = TEXT
        top.add_widget(self.model_button)
        self.new_chat_button = self._button("+", self.new_chat, width=dp(42))
        top.add_widget(self.new_chat_button)
        root.add_widget(top)

        self.views = ScreenManager()
        home_screen = Screen(name="home")
        self.home_scroll = ScrollView(do_scroll_x=False, bar_width=dp(2))
        self.home = BoxLayout(
            orientation="vertical",
            spacing=dp(14),
            padding=(dp(18), dp(24), dp(18), dp(18)),
            size_hint_y=None,
        )
        self.home.bind(minimum_height=self.home.setter("height"))
        self.home.add_widget(Label())
        self.home.add_widget(self._label("SPEEDAI  ·  ON DEVICE", 10, NEON, mono=True, height=dp(20)))
        self.home.add_widget(self._label("What can I help\nwith today?", 30, TEXT, bold=True, height=dp(84)))
        self.home.add_widget(self._label(
            "Private chat, powered by a model on your phone.",
            14, MUTED, height=dp(42),
        ))
        self.home.add_widget(self._label("TRY A STARTER", 10, MUTED, mono=True, height=dp(20)))

        actions = GridLayout(cols=2, spacing=dp(9), size_hint_y=None, height=dp(112))
        for title in ("Explain", "Summarize", "Brainstorm", "Write a reply"):
            actions.add_widget(self._quick_button(title))
        self.home.add_widget(actions)
        self.home.add_widget(self._label(
            "Choose a model from the title above to start chatting.",
            12, MUTED, height=dp(38),
        ))
        self.home.add_widget(Label())
        self.home_scroll.add_widget(self.home)
        home_screen.add_widget(self.home_scroll)
        self.views.add_widget(home_screen)

        self.chat_scroll = ScrollView(size_hint=(1, 1), do_scroll_x=False)
        self.messages_layout = BoxLayout(orientation="vertical", spacing=dp(12), size_hint_y=None, padding=(0, dp(12)))
        self.messages_layout.bind(minimum_height=self.messages_layout.setter("height"))
        self.chat_scroll.add_widget(self.messages_layout)
        chat_screen = Screen(name="chat")
        chat_screen.add_widget(self.chat_scroll)
        self.views.add_widget(chat_screen)

        models_screen = Screen(name="models")
        self.models_scroll = ScrollView(do_scroll_x=False, bar_width=dp(2))
        self.models_content = BoxLayout(
            orientation="vertical",
            spacing=dp(12),
            padding=(dp(18), dp(20), dp(18), dp(18)),
            size_hint_y=None,
        )
        self.models_content.bind(minimum_height=self.models_content.setter("height"))
        self.models_content.add_widget(self._label("MODELS", 11, NEON, bold=True, mono=True, height=dp(20)))
        self.models_content.add_widget(self._label("Your local library", 24, TEXT, bold=True, height=dp(38)))
        self.models_content.add_widget(self._label(
            "Models stay on this device. Import a GGUF file or download one from Hugging Face.",
            13, MUTED, height=dp(48),
        ))
        self.models_content.add_widget(self._status_card())
        local_button = self._button("Choose a model from this phone", self.show_model_picker)
        local_button.size_hint_y = None
        local_button.height = dp(48)
        self.models_content.add_widget(local_button)
        self.huggingface_button = self._button(
            "Get a model from Hugging Face", self.show_huggingface_import, accent=True,
        )
        self.huggingface_button.size_hint_y = None
        self.huggingface_button.height = dp(48)
        self.models_content.add_widget(self.huggingface_button)
        self.models_content.add_widget(self._label("ON THIS PHONE", 10, MUTED, mono=True, height=dp(20)))
        self.models_list = BoxLayout(orientation="vertical", spacing=dp(7), size_hint_y=None)
        self.models_list.bind(minimum_height=self.models_list.setter("height"))
        self.models_content.add_widget(self.models_list)
        self.models_scroll.add_widget(self.models_content)
        models_screen.add_widget(self.models_scroll)
        self.views.add_widget(models_screen)
        root.add_widget(self.views)

        self.composer = BoxLayout(size_hint_y=None, height=dp(62), spacing=dp(7), padding=(dp(12), dp(7)))
        with self.composer.canvas.before:
            from kivy.graphics import Color, RoundedRectangle

            Color(*PANEL)
            self._composer_surface = RoundedRectangle(pos=self.composer.pos, size=self.composer.size, radius=[dp(22)])
        self.composer.bind(pos=lambda obj, _v: setattr(self._composer_surface, "pos", obj.pos))
        self.composer.bind(size=lambda obj, _v: setattr(self._composer_surface, "size", obj.size))
        self.prompt = TextInput(
            hint_text="Message SpeedAI",
            multiline=False,
            size_hint=(1, 1),
            background_normal="",
            background_active="",
            background_color=(0, 0, 0, 0),
            foreground_color=TEXT,
            hint_text_color=MUTED,
            cursor_color=NEON,
            padding=(dp(13), dp(12)),
            font_size=sp(15),
        )
        self.prompt.bind(on_text_validate=lambda *_: self.send_or_stop())
        self.composer.add_widget(self.prompt)
        self.send_button = self._button("Send", self.send_or_stop, accent=True, width=dp(58))
        self.send_button.disabled = True
        self.composer.add_widget(self.send_button)
        root.add_widget(self.composer)
        self.footer_status = self._label("Choose a model to start", 9, MUTED, height=dp(16))
        self.footer_status.halign = "center"
        root.add_widget(self.footer_status)

        self.bottom_nav = BoxLayout(size_hint_y=None, height=dp(54), spacing=dp(8), padding=(dp(12), dp(5)))
        self.home_tab = self._button("Home", self._go_home)
        self.models_tab = self._button("Models", self.show_models)
        self.bottom_nav.add_widget(self.home_tab)
        self.bottom_nav.add_widget(self.models_tab)
        root.add_widget(self.bottom_nav)
        self.safe_bottom_inset = Widget(size_hint_y=None, height=0)
        root.add_widget(self.safe_bottom_inset)
        self.views.bind(current=self._screen_changed)
        self._screen_changed(self.views, "home")
        self._refresh_models_screen()
        self._restore_model()
        if sys.platform == "android" or "ANDROID_ARGUMENT" in os.environ:
            Clock.schedule_once(self._apply_android_bottom_inset, 1)
        self._background_animation = Clock.schedule_interval(self._animate_background, 1 / 20)
        return root

    def _animate_background(self, dt: float) -> None:
        """Draw the same low-contrast moving neon grid used by the desktop UI."""
        if not self.root:
            return
        self._background_phase = (self._background_phase + dt * 1.05) % (4 * 3.14159265)
        width, height = self.root.size
        if width <= 0 or height <= 0:
            return

        import math

        phase = self._background_phase
        horizon = height * (0.40 + math.sin(phase * 0.28) * 0.008)
        for index, line in enumerate(self._grid_rows):
            progress = index / (len(self._grid_rows) - 1)
            wave = math.sin(phase * 1.5 + index * 0.7) * dp(1.4 + progress * 2.4)
            y = horizon + (height - horizon) * (progress**1.72) + wave
            line.points = (0, y, width, y)

        vanishing_x = width * 0.56
        for index, line in enumerate(self._grid_rays):
            end_x = -width + (3 * width * index / (len(self._grid_rays) - 1))
            drift = math.sin(phase * 0.8 + end_x * 0.004) * dp(10)
            line.points = (vanishing_x + drift, horizon, end_x, height)

        scan_progress = (phase * 0.12) % 1.0
        scan_y = horizon + (height - horizon) * scan_progress
        self._scan_glow.pos = (0, scan_y - dp(16))
        self._scan_glow.size = (width, dp(32))

    def _apply_android_bottom_inset(self, _dt: float) -> None:
        """Keep the bottom tabs clear of Android 15's edge-to-edge nav bar."""
        try:
            from jnius import autoclass
            from android import mActivity

            decor = mActivity.getWindow().getDecorView()
            insets = decor.getRootWindowInsets()
            if insets is None:
                return
            sdk = autoclass("android.os.Build$VERSION").SDK_INT
            if sdk >= 30:
                inset_type = autoclass("android.view.WindowInsets$Type")
                pixels = insets.getInsets(inset_type.navigationBars()).bottom
            else:
                resources = mActivity.getResources()
                resource_id = resources.getIdentifier("navigation_bar_height", "dimen", "android")
                pixels = resources.getDimensionPixelSize(resource_id) if resource_id else 0
            density = mActivity.getResources().getDisplayMetrics().density
            self.safe_bottom_inset.height = dp(pixels / density) if density else 0
        except Exception:
            # Leave the default layout intact on Android versions without inset APIs.
            return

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
        button = SurfaceButton(
            NEON if accent else PANEL,
            text=text,
            size_hint_x=None if width else 1,
            width=width or 0,
            color=BG if accent else SOFT,
            font_size=sp(12),
            bold=accent,
        )
        button.bind(on_release=lambda *_: callback())
        return button

    def _quick_button(self, title: str) -> Button:
        button = self._button(title, lambda: self._use_quick_prompt(title))
        button._surface_color.rgba = PANEL_RAISED
        button.color = TEXT
        button.size_hint_y = 1
        return button

    def _status_card(self) -> Button:
        card = self._button("No model selected   ·   Choose a model", self.show_model_picker)
        card.size_hint_y = None
        card.height = dp(58)
        card._surface_color.rgba = PANEL
        card.color = SOFT
        card.halign = "left"
        card.padding = (dp(14), 0)
        self.status_card = card
        return card

    def _restore_model(self) -> None:
        path = self.store.get_setting("last_model")
        if path and Path(path).is_file():
            self._load_model(Path(path))

    def show_model_picker(self) -> None:
        if sys.platform == "android" or "ANDROID_ARGUMENT" in os.environ:
            self._show_android_model_picker()
            return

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

    def _show_android_model_picker(self) -> None:
        """Use Android's Storage Access Framework, then import into app storage."""
        try:
            from android import activity, mActivity
            from jnius import autoclass

            Intent = autoclass("android.content.Intent")
            self._android_picker_request = 4817
            if not hasattr(self, "_android_picker_handler"):
                self._android_picker_activity = activity
                self._android_picker_handler = self._on_android_model_selected
                activity.bind(on_activity_result=self._android_picker_handler)

            intent = Intent(Intent.ACTION_OPEN_DOCUMENT)
            intent.addCategory(Intent.CATEGORY_OPENABLE)
            intent.setType("*/*")
            intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            intent.addFlags(Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION)
            mActivity.startActivityForResult(intent, self._android_picker_request)
            self.footer_status.text = "CHOOSE A GGUF MODEL FILE"
        except Exception as exc:
            self._set_error(f"Could not open Android file picker: {exc}")

    def _on_android_model_selected(self, request_code: int, result_code: int, data: object) -> None:
        if request_code != getattr(self, "_android_picker_request", None):
            return
        if data is None:
            return

        try:
            from android import mActivity
            from jnius import autoclass

            Activity = autoclass("android.app.Activity")
            Intent = autoclass("android.content.Intent")
            if result_code != Activity.RESULT_OK:
                return
            uri = data.getData()
            if uri is None:
                self._set_error("Android did not return a model file.")
                return

            resolver = mActivity.getContentResolver()
            grant_flags = data.getFlags() & Intent.FLAG_GRANT_READ_URI_PERMISSION
            try:
                resolver.takePersistableUriPermission(uri, grant_flags)
            except Exception:
                # We copy the document immediately, so a non-persistable grant is fine.
                pass

            self.model_button.disabled = True
            self.status_card.text = "Importing model into SpeedAI…"
            self.footer_status.text = "COPYING MODEL  ·  KEEP SPEEDAI OPEN"
            threading.Thread(
                target=self._import_android_document,
                args=(resolver, uri),
                daemon=True,
            ).start()
        except Exception as exc:
            self._set_error(f"Could not access selected file: {exc}")

    def _import_android_document(self, resolver: object, uri: object) -> None:
        """Copy a SAF document to a normal path readable by the native backend."""
        temporary_path: Path | None = None
        try:
            from jnius import autoclass

            OpenableColumns = autoclass("android.provider.OpenableColumns")
            cursor = resolver.query(uri, [OpenableColumns.DISPLAY_NAME], None, None, None)
            if cursor is None:
                raise OSError("Android could not read the selected file details.")
            try:
                name_index = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                if name_index < 0 or not cursor.moveToFirst():
                    raise OSError("Android could not determine the selected filename.")
                display_name = str(cursor.getString(name_index))
            finally:
                cursor.close()

            filename = display_name.replace("\\", "/").rsplit("/", 1)[-1].strip()
            if not filename.lower().endswith(".gguf"):
                raise ValueError("Choose a .gguf model file.")

            model_dir = Path(self.user_data_dir) / "models"
            model_dir.mkdir(parents=True, exist_ok=True)
            destination = model_dir / filename
            temporary_path = destination.with_name(destination.name + ".partial")

            descriptor = resolver.openFileDescriptor(uri, "r")
            if descriptor is None:
                raise OSError("Android could not open this model file.")
            file_descriptor = descriptor.detachFd()
            with os.fdopen(file_descriptor, "rb") as source, temporary_path.open("wb") as target:
                shutil.copyfileobj(source, target, length=4 * 1024 * 1024)
            temporary_path.replace(destination)
            Clock.schedule_once(lambda _dt, path=destination: self._finish_android_import(path), 0)
        except Exception as exc:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            message = str(exc)
            Clock.schedule_once(lambda _dt, error=message: self._android_import_failed(error), 0)

    def _finish_android_import(self, path: Path) -> None:
        self.model_button.disabled = False
        self._refresh_models_screen()
        self._load_model(path)

    def _android_import_failed(self, message: str) -> None:
        self.model_button.disabled = False
        self._set_error(f"Model import failed: {message}")

    def _select_file(self, selection: object, modal: ModalView | None = None) -> None:
        paths = selection if isinstance(selection, (list, tuple)) else []
        if paths:
            if modal:
                modal.dismiss()
            self._load_model(Path(str(paths[0])))

    def show_huggingface_import(self) -> None:
        modal = ModalView(size_hint=(0.94, 0.9), background_color=BG)
        content = BoxLayout(orientation="vertical", padding=dp(14), spacing=dp(9))
        content.add_widget(self._label("GET A MODEL", 14, NEON, bold=True, mono=True, height=dp(28)))
        content.add_widget(self._label(
            "Enter a Hugging Face model repository. Choose one GGUF file to download.",
            12, MUTED, height=dp(42),
        ))

        self.hf_repo_input = TextInput(
            hint_text="owner/repository or huggingface.co URL",
            multiline=False,
            size_hint_y=None,
            height=dp(46),
            background_normal="",
            background_active="",
            background_color=PANEL_RAISED,
            foreground_color=TEXT,
            hint_text_color=MUTED,
            cursor_color=NEON,
            padding=(dp(12), dp(11)),
        )
        content.add_widget(self.hf_repo_input)
        self.hf_revision_input = TextInput(
            text="main",
            hint_text="Branch or revision",
            multiline=False,
            size_hint_y=None,
            height=dp(42),
            background_normal="",
            background_active="",
            background_color=PANEL_RAISED,
            foreground_color=TEXT,
            hint_text_color=MUTED,
            cursor_color=NEON,
            padding=(dp(12), dp(9)),
        )
        content.add_widget(self.hf_revision_input)
        self.hf_status = self._label("Public repositories are supported.", 11, MUTED, height=dp(28))
        content.add_widget(self.hf_status)

        self.hf_files = BoxLayout(orientation="vertical", size_hint_y=None, spacing=dp(7))
        self.hf_files.bind(minimum_height=self.hf_files.setter("height"))
        files_scroll = ScrollView(do_scroll_x=False, bar_width=dp(2))
        files_scroll.add_widget(self.hf_files)
        content.add_widget(files_scroll)

        find_button = self._button(
            "Find GGUF files",
            lambda: self._find_huggingface_files(
                modal, self.hf_repo_input.text, self.hf_revision_input.text,
            ),
            accent=True,
        )
        find_button.size_hint_y = None
        find_button.height = dp(44)
        content.add_widget(find_button)
        actions = BoxLayout(size_hint_y=None, height=dp(40), spacing=dp(8))
        self.hf_cancel_button = self._button("Cancel download", self._cancel_hf_download)
        self.hf_cancel_button.disabled = True
        close_button = self._button("Close", self._close_huggingface_import)
        actions.add_widget(self.hf_cancel_button)
        actions.add_widget(close_button)
        content.add_widget(actions)
        modal.add_widget(content)
        self.hf_modal = modal
        modal.open()

    @staticmethod
    def _parse_huggingface_repo(value: str, revision: str) -> tuple[str, str]:
        value = value.strip()
        if not value:
            raise ValueError("Enter a Hugging Face repository or URL.")
        if value.startswith(("http://", "https://")):
            parsed = urlparse(value)
            if parsed.netloc.lower() not in ("huggingface.co", "www.huggingface.co"):
                raise ValueError("Use a URL from huggingface.co.")
            parts = [unquote(part) for part in parsed.path.strip("/").split("/") if part]
            if len(parts) >= 2 and parts[2:3] == ["tree"]:
                revision = "/".join(parts[3:]) or revision
            elif len(parts) >= 2 and parts[2:3] == ["resolve"]:
                revision = "/".join(parts[3:]) or revision
            value = "/".join(parts[:2])
        repo_id = value.strip("/")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo_id):
            raise ValueError("Use a repository ID in owner/name format.")
        revision = revision.strip() or "main"
        if ".." in revision or revision.startswith("/"):
            raise ValueError("That repository revision is invalid.")
        return repo_id, revision

    def _find_huggingface_files(self, modal: ModalView, repo_input: str, revision_input: str) -> None:
        try:
            repo_id, revision = self._parse_huggingface_repo(repo_input, revision_input)
        except ValueError as exc:
            self.hf_status.text = str(exc)
            return

        self.hf_repo_id = repo_id
        self.hf_revision = revision
        self.hf_status.text = "Looking for GGUF files…"
        self.hf_files.clear_widgets()

        def worker() -> None:
            try:
                files = self._fetch_huggingface_gguf_files(repo_id, revision)
                Clock.schedule_once(lambda _dt, found=files: self._show_huggingface_files(found), 0)
            except Exception as exc:
                message = str(exc)
                Clock.schedule_once(lambda _dt, error=message: setattr(self.hf_status, "text", error), 0)

        threading.Thread(target=worker, daemon=True).start()

    @staticmethod
    def _fetch_huggingface_gguf_files(repo_id: str, revision: str) -> list[dict[str, object]]:
        repo_path = quote(repo_id, safe="/")
        revision_path = quote(revision, safe="/")
        next_url = (
            f"https://huggingface.co/api/models/{repo_path}/tree/{revision_path}"
            "?recursive=true&expand=true&limit=50"
        )
        files: list[dict[str, object]] = []
        import certifi

        context = ssl.create_default_context(cafile=certifi.where())
        while next_url:
            request = Request(next_url, headers={"User-Agent": "SpeedAI/0.1", "Accept": "application/json"})
            try:
                with urlopen(request, timeout=30, context=context) as response:
                    entries = json.loads(response.read().decode("utf-8"))
                    link_header = response.headers.get("Link", "")
            except HTTPError as exc:
                if exc.code in (401, 403):
                    raise RuntimeError("Hugging Face requires access approval or a login for this repository.") from exc
                if exc.code == 404:
                    raise RuntimeError("Repository or revision not found. Check its Hugging Face URL.") from exc
                raise RuntimeError(f"Hugging Face returned HTTP {exc.code}.") from exc
            except URLError as exc:
                raise RuntimeError(f"Could not reach Hugging Face: {exc.reason}") from exc

            for entry in entries:
                path = str(entry.get("path", ""))
                if not path.lower().endswith(".gguf"):
                    continue
                size = entry.get("size")
                if size is None and isinstance(entry.get("lfs"), dict):
                    size = entry["lfs"].get("size")
                files.append({"path": path, "size": int(size) if size is not None else None})
            next_match = re.search(r'<([^>]+)>\s*;\s*rel="next"', link_header)
            next_url = next_match.group(1) if next_match else ""

        if not files:
            raise RuntimeError("No .gguf files were found in that repository revision.")
        files.sort(key=lambda item: item["size"] if item["size"] is not None else float("inf"))
        return files

    def _show_huggingface_files(self, files: list[dict[str, object]]) -> None:
        self.hf_status.text = f"Found {len(files)} GGUF file(s). Choose one to download."
        for file_info in files:
            path = str(file_info["path"])
            size = file_info.get("size")
            size_text = self._format_bytes(size) if isinstance(size, int) else "size unknown"
            button = self._button(
                f"{path}\n{size_text}",
                lambda selected=file_info: self._download_huggingface_file(selected),
            )
            button.size_hint_y = None
            button.height = dp(58)
            button.font_size = sp(11)
            button.halign = "left"
            button.padding = (dp(12), dp(4))
            self.hf_files.add_widget(button)

    @staticmethod
    def _format_bytes(value: int | float | None) -> str:
        if value is None:
            return "Unknown size"
        size = float(value)
        for unit in ("B", "KB", "MB", "GB", "TB"):
            if size < 1024 or unit == "TB":
                return f"{size:.1f} {unit}"
            size /= 1024
        return f"{size:.1f} TB"

    def _download_huggingface_file(self, file_info: dict[str, object]) -> None:
        if getattr(self, "_hf_download_active", False):
            self.hf_status.text = "A model download is already running."
            return
        repo_id = self.hf_repo_id
        revision = self.hf_revision
        remote_path = str(file_info["path"])
        expected_size = file_info.get("size")
        repo_parts = repo_id.split("/")
        safe_revision = re.sub(r"[^A-Za-z0-9_.-]+", "_", revision).strip("._") or "main"
        remote_parts = remote_path.split("/")
        if any(part in ("", ".", "..") for part in remote_parts):
            self.hf_status.text = "The repository returned an invalid file path."
            return

        models_root = Path(self.user_data_dir) / "models" / "huggingface"
        destination = models_root.joinpath(*repo_parts, safe_revision, *remote_parts)
        temporary_path = destination.with_name(destination.name + ".partial")
        self._hf_download_cancel = threading.Event()
        self._hf_download_active = True
        for button in self.hf_files.children:
            button.disabled = True
        self.hf_cancel_button.disabled = False
        self.hf_status.text = "Preparing download…"

        def worker() -> None:
            try:
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.is_file() and isinstance(expected_size, int) and destination.stat().st_size == expected_size:
                    Clock.schedule_once(lambda _dt: self._huggingface_download_finished(destination), 0)
                    return
                free_bytes = shutil.disk_usage(destination.parent).free
                if isinstance(expected_size, int) and free_bytes < expected_size:
                    raise OSError(f"Not enough free space. This file needs {self._format_bytes(expected_size)}.")

                repo_path = quote(repo_id, safe="/")
                revision_path = quote(revision, safe="/")
                file_path = quote(remote_path, safe="/")
                url = f"https://huggingface.co/{repo_path}/resolve/{revision_path}/{file_path}?download=true"
                request = Request(url, headers={"User-Agent": "SpeedAI/0.1"})
                import certifi

                context = ssl.create_default_context(cafile=certifi.where())
                with urlopen(request, timeout=60, context=context) as response:
                    total = int(response.headers.get("Content-Length") or expected_size or 0)
                    downloaded = 0
                    last_update = 0.0
                    with temporary_path.open("wb") as output:
                        while True:
                            if self._hf_download_cancel.is_set():
                                raise InterruptedError("Download canceled.")
                            chunk = response.read(1024 * 1024)
                            if not chunk:
                                break
                            output.write(chunk)
                            downloaded += len(chunk)
                            now = time.monotonic()
                            if now - last_update >= 0.5 and total:
                                percent = min(100, int(downloaded * 100 / total))
                                message = (
                                    f"Downloading {Path(remote_path).name} · {percent}%\n"
                                    f"{self._format_bytes(downloaded)} of {self._format_bytes(total)}"
                                )
                                Clock.schedule_once(lambda _dt, text=message: setattr(self.hf_status, "text", text), 0)
                                last_update = now
                if isinstance(expected_size, int) and downloaded != expected_size:
                    raise OSError(
                        f"Download size did not match. Expected {self._format_bytes(expected_size)}, "
                        f"received {self._format_bytes(downloaded)}."
                    )
                temporary_path.replace(destination)
                Clock.schedule_once(lambda _dt: self._huggingface_download_finished(destination), 0)
            except InterruptedError:
                temporary_path.unlink(missing_ok=True)
                Clock.schedule_once(lambda _dt: self._huggingface_download_canceled(), 0)
            except Exception as exc:
                temporary_path.unlink(missing_ok=True)
                message = str(exc)
                Clock.schedule_once(lambda _dt, error=message: self._huggingface_download_failed(error), 0)

        threading.Thread(target=worker, daemon=True).start()

    def _cancel_hf_download(self) -> None:
        cancel_event = getattr(self, "_hf_download_cancel", None)
        if cancel_event is not None:
            cancel_event.set()
            self.hf_cancel_button.disabled = True
            self.hf_status.text = "Canceling download…"

    def _close_huggingface_import(self) -> None:
        cancel_event = getattr(self, "_hf_download_cancel", None)
        if cancel_event is not None:
            cancel_event.set()
        self.hf_modal.dismiss()

    def _huggingface_download_finished(self, path: Path) -> None:
        self._hf_download_active = False
        self.hf_cancel_button.disabled = True
        self.hf_modal.dismiss()
        self._load_model(path)

    def _huggingface_download_canceled(self) -> None:
        self._hf_download_active = False
        self.hf_cancel_button.disabled = True
        for button in self.hf_files.children:
            button.disabled = False
        self.hf_status.text = "Download canceled."

    def _huggingface_download_failed(self, message: str) -> None:
        self._hf_download_active = False
        self.hf_cancel_button.disabled = True
        for button in self.hf_files.children:
            button.disabled = False
        self.hf_status.text = f"Download failed: {message[:140]}"

    def _load_model(self, path: Path) -> None:
        self.current_model = path
        self.model_name = path.name
        self.model_status = "Loading model…"
        self.status_card.text = f"Loading model   ·   {path.name}"
        self.model_button.text = "SpeedAI  ▾"
        self.footer_status.text = "LOADING MODEL  ·  PLEASE WAIT"
        self.send_button.disabled = True
        self.store.set_setting("last_model", str(path))
        self._refresh_models_screen()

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
        self.status_card.text = f"Model ready   ·   {path.name}"
        self.status_card.color = NEON
        self.model_button.text = "SpeedAI  ▾"
        self.footer_status.text = "Model ready on this phone"
        self.send_button.disabled = False
        self._refresh_models_screen()

    def _set_error(self, message: str) -> None:
        self.model_status = message
        self.status_card.text = f"Model issue   ·   {message[:42]}"
        self.status_card.color = (1, 0.45, 0.38, 1)
        self.footer_status.text = "Model needs attention"
        self.send_button.disabled = self.engine is None
        self._refresh_models_screen()

    def _use_quick_prompt(self, title: str) -> None:
        prompts = {
            "Explain": "Explain this simply: ",
            "Brainstorm": "Help me brainstorm ideas for ",
            "Summarize": "Summarize this: ",
            "Write a reply": "Draft a concise reply to: ",
        }
        self.prompt.text = prompts[title]
        self._show_chat()
        self.prompt.focus = True

    def _show_chat(self) -> None:
        self.views.current = "chat"

    def _go_home(self) -> None:
        self.views.current = "home"

    def _screen_changed(self, _manager: ScreenManager, name: str) -> None:
        show_composer = name in ("home", "chat")
        self.composer.height = dp(62) if show_composer else 0
        self.composer.opacity = 1 if show_composer else 0
        self.composer.disabled = not show_composer
        self.footer_status.height = dp(16) if show_composer else 0
        self.home_tab._surface_color.rgba = NEON if name in ("home", "chat") else PANEL
        self.home_tab.color = BG if name in ("home", "chat") else SOFT
        self.models_tab._surface_color.rgba = NEON if name == "models" else PANEL
        self.models_tab.color = BG if name == "models" else SOFT
        if name == "models":
            self._refresh_models_screen()

    def show_models(self) -> None:
        self._refresh_models_screen()
        self.views.current = "models"

    def _refresh_models_screen(self) -> None:
        if not hasattr(self, "models_list"):
            return
        self.models_list.clear_widgets()
        paths = {path for path in (Path(self.user_data_dir) / "models").rglob("*.gguf") if path.is_file()}
        if self.current_model and self.current_model.is_file():
            paths.add(self.current_model)
        if not paths:
            self.models_list.add_widget(self._label("No models imported yet.", 13, MUTED, height=dp(42)))
            return
        for path in sorted(paths, key=lambda item: item.name.lower()):
            try:
                size_text = self._format_bytes(path.stat().st_size)
            except OSError:
                size_text = "Size unavailable"
            title = f"{path.name}\n{size_text}  ·  {'LOADED' if path == self.current_model and self.engine else 'Tap to load'}"
            button = self._button(title, lambda model_path=path: self._load_model(model_path))
            button.size_hint_y = None
            button.height = dp(62)
            button.halign = "left"
            button.padding = (dp(12), dp(4))
            self.models_list.add_widget(button)

    def _add_message(self, text: str, *, user: bool) -> Label:
        from kivy.graphics import Color, RoundedRectangle

        anchor = AnchorLayout(
            anchor_x="right" if user else "left",
            size_hint=(1, None),
            height=dp(48),
            padding=(dp(2), dp(2)),
        )
        bubble = Label(
            text=text,
            size_hint=(0.86 if user else 0.96, None),
            height=dp(44),
            padding=(dp(14), dp(11)),
            color=TEXT if user else SOFT,
            halign="left",
            valign="middle",
        )
        bubble.text_size = (self.root.width * 0.78, None)
        if user:
            with bubble.canvas.before:
                Color(*PANEL_RAISED)
                shape = RoundedRectangle(pos=bubble.pos, size=bubble.size, radius=[dp(18)])
            bubble.bind(pos=lambda obj, _v: setattr(shape, "pos", obj.pos))
            bubble.bind(size=lambda obj, _v: setattr(shape, "size", obj.size))

        def resize_message(_label: Label, texture_size: tuple[float, float]) -> None:
            bubble.height = max(dp(44), texture_size[1] + dp(22))
            anchor.height = bubble.height + dp(4)

        bubble.bind(texture_size=resize_message)
        bubble.bind(size=lambda obj, _v: setattr(obj, "text_size", (obj.width - dp(28), None)))
        anchor.add_widget(bubble)
        bubble._speedai_anchor = anchor
        self.messages_layout.add_widget(anchor)
        self.chat_scroll.scroll_y = 0
        return bubble

    def _add_assistant_actions(self, bubble: Label, *, can_regenerate: bool) -> None:
        actions = BoxLayout(
            size_hint=(1, None),
            height=dp(32),
            spacing=dp(7),
            padding=(dp(5), 0, 0, 0),
        )
        copy_button = self._button("Copy", lambda: self._copy_message(bubble.text), width=dp(62))
        copy_button.size_hint_y = None
        copy_button.height = dp(28)
        actions.add_widget(copy_button)
        if can_regenerate:
            again_button = self._button("Regenerate", lambda: self._regenerate(bubble), width=dp(92))
            again_button.size_hint_y = None
            again_button.height = dp(28)
            actions.add_widget(again_button)
        actions.add_widget(Label())
        self.messages_layout.add_widget(actions)
        bubble._speedai_actions = actions

    def _copy_message(self, text: str) -> None:
        try:
            from kivy.core.clipboard import Clipboard

            Clipboard.copy(text)
            self.footer_status.text = "RESPONSE COPIED"
        except Exception as exc:
            self.footer_status.text = f"COPY FAILED  ·  {str(exc)[:50]}"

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
        history = [
            {"role": role, "content": content}
            for role, content in self.store.get_messages(self.conversation_id)
        ]
        self._start_generation(history)

    def _start_generation(self, history: list[dict[str, str]]) -> None:
        if self.engine is None:
            return
        self.assistant_label = self._add_message("", user=False)
        self.generating = True
        self.send_button.text = "Stop"
        self.send_button.background_color = PANEL_RAISED
        self.footer_status.text = "GENERATING  ·  ON DEVICE"
        engine = self.engine

        def worker() -> None:
            try:
                stream, metrics = engine.stream_chat(history)
                answer = ""
                for chunk in stream:
                    answer += chunk
                    Clock.schedule_once(lambda _dt, part=chunk: self._append_token(part), 0)
                Clock.schedule_once(
                    lambda _dt, result=answer, stats=dict(metrics): self._generation_finished(result, stats),
                    0,
                )
            except Exception as exc:
                Clock.schedule_once(lambda _dt, message=str(exc): self._generation_failed(message), 0)

        threading.Thread(target=worker, daemon=True).start()

    def _append_token(self, token: str) -> None:
        if self.assistant_label:
            self.assistant_label.text += token

    def _generation_finished(self, answer: str, metrics: dict[str, float | int | None]) -> None:
        self.generating = False
        self.send_button.text = "Send"
        self.send_button.background_color = NEON
        first_token = metrics.get("time_to_first_token")
        total = metrics.get("total_seconds")
        token_count = int(metrics.get("completion_tokens") or 0)
        rate = token_count / float(total) if total and float(total) > 0 else 0.0
        first_text = f"{float(first_token):.2f}s" if first_token is not None else "—"
        self.footer_status.text = f"First token {first_text}  ·  {rate:.1f} tokens/s"
        if answer and self.conversation_id is not None:
            self.store.save_message(self.conversation_id, "assistant", answer)
            if self.assistant_label is not None:
                self._add_assistant_actions(self.assistant_label, can_regenerate=True)
        self.store.touch_conversation(self.conversation_id)

    def _generation_failed(self, message: str) -> None:
        self.generating = False
        self.send_button.text = "Send"
        self._set_error(message)

    def _regenerate(self, bubble: Label) -> None:
        if self.generating or self.conversation_id is None or self.engine is None:
            return
        messages = self.store.get_messages(self.conversation_id)
        if not messages or messages[-1][0] != "assistant" or messages[-1][1] != bubble.text:
            self.footer_status.text = "ONLY THE LATEST RESPONSE CAN BE REGENERATED"
            return
        if not self.store.delete_latest_message(self.conversation_id, "assistant"):
            return

        for widget in (getattr(bubble, "_speedai_actions", None), getattr(bubble, "_speedai_anchor", None)):
            if widget is not None and widget.parent is not None:
                widget.parent.remove_widget(widget)
        self._start_generation(
            [{"role": role, "content": content} for role, content in messages[:-1]]
        )

    def new_chat(self) -> None:
        if self.generating:
            return
        self.conversation_id = None
        self.messages_layout.clear_widgets()
        self.views.current = "chat"
        self.prompt.text = ""
        self.prompt.focus = True

    def show_history(self) -> None:
        rows = self.store.list_conversations(limit=100)
        modal = ModalView(size_hint=(1, 1), background_color=(0, 0, 0, 0.56))
        shell = BoxLayout(spacing=0)
        drawer = BoxLayout(
            orientation="vertical",
            size_hint_x=0.86,
            padding=(dp(16), dp(22), dp(12), dp(14)),
            spacing=dp(10),
        )
        with drawer.canvas.before:
            from kivy.graphics import Color, Rectangle

            Color(*BG)
            background = Rectangle(pos=drawer.pos, size=drawer.size)
        drawer.bind(pos=lambda obj, _v: setattr(background, "pos", obj.pos))
        drawer.bind(size=lambda obj, _v: setattr(background, "size", obj.size))
        new_chat_button = self._button("＋   New chat", lambda: self._new_chat_from_drawer(modal))
        new_chat_button.size_hint_y = None
        new_chat_button.height = dp(48)
        drawer.add_widget(new_chat_button)
        search = TextInput(
            hint_text="Search chats",
            multiline=False,
            size_hint_y=None,
            height=dp(44),
            background_normal="",
            background_active="",
            background_color=PANEL,
            foreground_color=TEXT,
            hint_text_color=MUTED,
            cursor_color=NEON,
            padding=(dp(12), dp(10)),
        )
        drawer.add_widget(search)
        drawer.add_widget(self._label("RECENTS", 10, MUTED, bold=True, mono=True, height=dp(22)))
        scroll = ScrollView(do_scroll_x=False, bar_width=dp(2))
        items = BoxLayout(orientation="vertical", size_hint_y=None, spacing=dp(3))
        items.bind(minimum_height=items.setter("height"))

        searchable = [
            (conversation, " ".join(content for _role, content in self.store.get_messages(conversation.id)).lower())
            for conversation in rows
        ]

        def populate(query: str = "") -> None:
            items.clear_widgets()
            needle = query.strip().lower()
            matches = [
                conversation
                for conversation, text in searchable
                if not needle or needle in conversation.title.lower() or needle in text
            ]
            if not matches:
                items.add_widget(self._label("No matching chats", 12, MUTED, height=dp(38)))
            for conversation in matches:
                button = self._button(
                    conversation.title,
                    lambda row=conversation: self._open_conversation(row.id, modal),
                )
                button.size_hint_y = None
                button.height = dp(44)
                button.halign = "left"
                button.padding = (dp(10), 0)
                items.add_widget(button)

        populate()
        search.bind(text=lambda _input, value: populate(value))
        scroll.add_widget(items)
        drawer.add_widget(scroll)
        dismiss_area = Button(
            text="",
            size_hint_x=0.14,
            background_normal="",
            background_down="",
            background_color=(0, 0, 0, 0),
        )
        dismiss_area.bind(on_release=lambda *_: modal.dismiss())
        shell.add_widget(drawer)
        shell.add_widget(dismiss_area)
        modal.add_widget(shell)
        modal.open()

    def _new_chat_from_drawer(self, modal: ModalView) -> None:
        modal.dismiss()
        self.new_chat()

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
        messages = self.store.get_messages(conversation_id)
        for index, (role, content) in enumerate(messages):
            bubble = self._add_message(content, user=role == "user")
            if role == "assistant":
                self._add_assistant_actions(
                    bubble,
                    can_regenerate=index == len(messages) - 1,
                )
        modal.dismiss()
        self._show_chat()


def sp(value: int) -> float:
    """Scale text sizes using Kivy's density-aware metrics."""
    return dp(value)


def main() -> None:
    SpeedAIApp().run()


if __name__ == "__main__":
    main()
