"""Streamlit app regression tests for uploader session-state handling."""

from pathlib import Path
from unittest import TestCase

from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestStreamlitUploaderState(TestCase):
    """Verify Clear session rotates the widget key instead of mutating it."""

    def test_clear_session_creates_fresh_uploader_without_exception(self) -> None:
        app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.file_uploader), 1)
        self.assertEqual(app.file_uploader[0].key, "document_uploader_0")
        self.assertEqual(app.session_state["uploader_reset_id"], 0)

        app.file_uploader[0].upload(
            "uploaded.txt",
            b"An uploaded document for the reset test.",
            "text/plain",
        )
        app.run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.metric[0].value, "1")

        next(button for button in app.button if "Clear session" in button.label).click().run(timeout=30)

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.file_uploader[0].key, "document_uploader_1")
        self.assertEqual(app.session_state["uploader_reset_id"], 1)

    def test_multiple_uploads_still_index_successfully(self) -> None:
        app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)

        app.file_uploader[0].upload(
            "first.txt",
            b"The first document contains retrieval information.",
            "text/plain",
        )
        app.file_uploader[0].upload(
            "second.txt",
            b"The second document contains cosine similarity information.",
            "text/plain",
        )
        app.run(timeout=30)

        self.assertEqual(len(app.exception), 0)
        self.assertEqual([metric.value for metric in app.metric[:2]], ["2", "2"])

    def test_theme_toggle_persists_selected_theme_in_session(self) -> None:
        app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.session_state["theme_mode"], "dark")
        theme_button = next(button for button in app.button if button.key == "theme_toggle_button")
        self.assertEqual(theme_button.label, "☼  Light mode")

        theme_button.click().run(timeout=30)

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.session_state["theme_mode"], "light")

    def test_upload_chat_and_clear_work_after_switching_to_light_theme(self) -> None:
        app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)

        app.file_uploader[0].upload(
            "theme.txt",
            b"TF-IDF retrieval supports document search.",
            "text/plain",
        )
        app.run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual([metric.value for metric in app.metric[:2]], ["1", "1"])

        next(button for button in app.button if button.key == "theme_toggle_button").click().run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.session_state["theme_mode"], "light")
        self.assertEqual([metric.value for metric in app.metric[:2]], ["1", "1"])

        app.chat_input[0].set_value("What does retrieval support?").run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.session_state["questions_asked"], 1)
        self.assertEqual(len(app.session_state["messages"]), 1)

        next(button for button in app.button if "Clear session" in button.label).click().run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.session_state["theme_mode"], "light")
        self.assertEqual([metric.value for metric in app.metric[:2]], ["0", "0"])
        theme_button = next(button for button in app.button if button.key == "theme_toggle_button")
        self.assertEqual(theme_button.label, "☾  Dark mode")

        theme_button.click().run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.session_state["theme_mode"], "dark")

        theme_button = next(button for button in app.button if button.key == "theme_toggle_button")
        theme_button.click().run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.session_state["theme_mode"], "light")
