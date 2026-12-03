"""
Login screens, patient dashboard, charts, reports and admin pages for the Sign Language app.
Developed by Muhammad Talha.
"""
from __future__ import annotations

import csv
import os
import time
from datetime import date, datetime
from typing import Callable, Dict, List, Optional

from PySide6.QtCore import QDate, QEvent, QObject, QPointF, QRectF, QSizeF, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (QColor, QFont, QIcon, QImage, QPageSize, QPainter, QPainterPath, QPdfWriter, QPen,
                           QTextDocument)
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDateEdit, QDialog, QFileDialog, QFormLayout, QFrame,
    QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMenu,
    QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy, QStackedWidget, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

import database as dbm
import sign_engine as se
from database import AuthError, ValidationError, can

APP_TITLE = "Sign Language Recognition"
ACCENT = "#ff8c00"
GOOD = "#4cd18a"
WARN = "#f0b429"
BAD = "#f05a5a"
MUTED = "#9a9aab"
REPORT_DIR = os.path.join(se.OUTPUT_DIR, "reports")

EXTRA_STYLE = f"""
QLineEdit, QDateEdit {{ background: #1f2029; border: 1px solid #2f3040; border-radius: 8px; padding: 7px; }}
QLineEdit:focus, QDateEdit:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
QLineEdit[invalid="true"] {{ border-color: {BAD}; }}
QListWidget {{ background: #1f2029; border: 1px solid #2f3040; border-radius: 8px; padding: 4px; }}
QLabel#error {{ color: {BAD}; }}
QLabel#ok {{ color: {GOOD}; }}
QLabel#h1 {{ font-size: 20pt; font-weight: bold; }}
QLabel#h2 {{ font-size: 13pt; font-weight: bold; color: {ACCENT}; }}
QLabel#statvalue {{ font-size: 20pt; font-weight: bold; background: transparent; }}
QLabel#statlabel {{ color: {MUTED}; background: transparent; }}
QLabel#badge {{ background: #2a2b38; border-radius: 9px; padding: 3px 10px; color: #dcdce6; }}
QLabel#code {{ font-family: Consolas, 'Courier New', monospace; font-size: 26pt; font-weight: bold; color: {ACCENT};
               background: #0f1015; border: 1px dashed {ACCENT}; border-radius: 10px; padding: 12px; }}
QPushButton#link {{ background: transparent; border: none; color: {ACCENT}; text-decoration: underline; padding: 2px; }}
QPushButton#danger {{ background: #5a1d1d; border-color: #7a2a2a; }}
QPushButton#danger:hover {{ background: #6e2424; }}
QDialog {{ background: #15161c; }}
"""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def fmt_dt(value: Optional[datetime], with_time: bool = True) -> str:
    if not value:
        return "never"
    return value.strftime("%d %b %Y %H:%M" if with_time else "%d %b %Y")


def fmt_pct(value: Optional[float]) -> str:
    return "–" if value is None else f"{value:.0%}"


def fmt_minutes(minutes: float) -> str:
    minutes = int(round(minutes))
    return f"{minutes // 60} h {minutes % 60} min" if minutes >= 60 else f"{minutes} min"


def pct_color(value: Optional[float]) -> str:
    if value is None:
        return MUTED
    return GOOD if value >= dbm.MASTERED_ACCURACY else WARN if value >= 0.5 else BAD


def label(text: str = "", name: str = "", wrap: bool = False) -> QLabel:
    lab = QLabel(text)
    if name:
        lab.setObjectName(name)
    lab.setWordWrap(wrap)
    return lab


def button(text: str, fn: Callable, name: str = "") -> QPushButton:
    b = QPushButton(text)
    if name:
        b.setObjectName(name)
    b.clicked.connect(fn)
    return b


def card() -> QFrame:
    f = QFrame()
    f.setObjectName("card")
    return f


def _eye_icon() -> QIcon:
    from PySide6.QtGui import QPixmap
    pm = QPixmap(40, 40)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(QColor(MUTED), 3))
    path = QPainterPath()
    path.moveTo(4, 20)
    path.quadTo(20, 4, 36, 20)
    path.quadTo(20, 36, 4, 20)
    p.drawPath(path)
    p.setBrush(QColor(MUTED))
    p.drawEllipse(QPointF(20, 20), 6, 6)
    p.end()
    return QIcon(pm)


def password_edit(placeholder: str) -> QLineEdit:
    e = QLineEdit()
    e.setEchoMode(QLineEdit.EchoMode.Password)
    e.setPlaceholderText(placeholder)
    e.setMaxLength(128)
    show = e.addAction(_eye_icon(), QLineEdit.ActionPosition.TrailingPosition)
    show.setToolTip("Show / hide password")
    show.triggered.connect(lambda: e.setEchoMode(
        QLineEdit.EchoMode.Normal if e.echoMode() == QLineEdit.EchoMode.Password else QLineEdit.EchoMode.Password))
    return e


def mark(widget: QWidget, invalid: bool) -> None:
    widget.setProperty("invalid", "true" if invalid else "false")
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def make_table(headers: List[str], stretch: int = 0) -> QTableWidget:
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    t.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    t.setAlternatingRowColors(False)
    h = t.horizontalHeader()
    h.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    h.setSectionResizeMode(stretch, QHeaderView.ResizeMode.Stretch)
    return t


def set_row(table: QTableWidget, row: int, values: List, data=None, colors: Optional[Dict[int, str]] = None) -> None:
    for col, value in enumerate(values):
        item = QTableWidgetItem(str(value))
        if col == 0 and data is not None:
            item.setData(Qt.ItemDataRole.UserRole, data)
        if colors and col in colors:
            item.setForeground(QColor(colors[col]))
        table.setItem(row, col, item)


def selected_data(table: QTableWidget):
    row = table.currentRow()
    if row < 0 or table.item(row, 0) is None:
        return None
    return table.item(row, 0).data(Qt.ItemDataRole.UserRole)


class StatCard(QFrame):
    def __init__(self, caption: str, value: str = "–", color: str = "#f5f5fa"):
        super().__init__()
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        self.value = label(value, "statvalue")
        self.value.setStyleSheet(f"color:{color};")
        lay.addWidget(self.value)
        lay.addWidget(label(caption, "statlabel"))

    def set(self, value: str, color: Optional[str] = None) -> None:
        self.value.setText(value)
        if color:
            self.value.setStyleSheet(f"color:{color};")


# ---------------------------------------------------------------------------
# Inactivity: log out after AUTO_LOGOUT_MINUTES with no mouse, keyboard or hand signs
# ---------------------------------------------------------------------------
class IdleWatcher(QObject):
    timed_out = Signal()
    EVENTS = {QEvent.Type.MouseButtonPress, QEvent.Type.MouseMove, QEvent.Type.KeyPress, QEvent.Type.Wheel}

    def __init__(self, minutes: float = dbm.AUTO_LOGOUT_MINUTES, parent=None):
        super().__init__(parent)
        self.limit = minutes * 60
        self.last = time.time()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._check)
        self.timer.start(15000)
        QApplication.instance().installEventFilter(self)

    def poke(self) -> None:
        self.last = time.time()

    def eventFilter(self, obj, event) -> bool:
        if event.type() in self.EVENTS:
            self.last = time.time()
        return False

    def _check(self) -> None:
        if time.time() - self.last > self.limit:
            self.stop()
            self.timed_out.emit()

    def stop(self) -> None:
        self.timer.stop()
        app = QApplication.instance()
        if app:
            app.removeEventFilter(self)


# ---------------------------------------------------------------------------
# Account dialogs
# ---------------------------------------------------------------------------
class RecoveryCodeDialog(QDialog):
    """Shows a recovery code once. The user must confirm they saved it."""

    def __init__(self, code: str, username: str, parent=None, reason: str = "Your account was created."):
        super().__init__(parent)
        self.setWindowTitle("Save your recovery code")
        self.setModal(True)
        self.code, self.username = code, username
        lay = QVBoxLayout(self)
        lay.addWidget(label(reason, "h2"))
        lay.addWidget(label("This is your <b>recovery code</b>. If you forget your password, you can use it to set "
                            "a new one without the internet. It is shown <b>only once</b>: write it down or save it "
                            "somewhere safe, away from this PC.", wrap=True))
        code_lab = label(code, "code")
        code_lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
        code_lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(code_lab)
        row = QHBoxLayout()
        row.addWidget(button("📋 Copy", lambda: (QApplication.clipboard().setText(code),
                                                 self.status.setText("Copied."))))
        row.addWidget(button("💾 Save to file...", self._save))
        lay.addLayout(row)
        self.status = label("", "ok")
        lay.addWidget(self.status)
        self.saved = QCheckBox("I have written down or saved my recovery code")
        lay.addWidget(self.saved)
        self.ok = button("Continue", self.accept, "primary")
        self.ok.setEnabled(False)
        self.saved.toggled.connect(self.ok.setEnabled)
        lay.addWidget(self.ok)

    def _save(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save recovery code",
                                              os.path.join(os.path.expanduser("~"), f"{self.username}_recovery_code.txt"),
                                              "Text (*.txt)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(f"{APP_TITLE}\nUsername: {self.username}\nRecovery code: {self.code}\n"
                        f"Saved: {datetime.now():%Y-%m-%d %H:%M}\n")
            self.status.setText(f"Saved to {path}")

    def reject(self) -> None:   # Esc/close only after confirming
        if self.saved.isChecked():
            super().reject()


class PasswordFields(QWidget):
    """Password + confirm with a live strength meter and checklist."""

    def __init__(self, username_source: Optional[QLineEdit] = None, first: str = "Password"):
        super().__init__()
        self.username_source = username_source
        lay = QFormLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.password = password_edit("At least 8 characters with a letter and a number")
        self.confirm = password_edit("Type the password again")
        self.meter = label("", "statlabel")
        lay.addRow(first, self.password)
        lay.addRow("", self.meter)
        lay.addRow("Confirm", self.confirm)
        self.password.textChanged.connect(self._update)
        self.confirm.textChanged.connect(self._update)

    def _update(self) -> None:
        pw = self.password.text()
        user = self.username_source.text() if self.username_source else ""
        if not pw:
            self.meter.setText("")
            return
        score, word = dbm.password_strength(pw)
        problems = dbm.password_problems(pw, user)
        color = [BAD, BAD, WARN, GOOD, GOOD][score] if not problems else BAD
        bar = "■" * (score + 1) + "□" * (4 - score)
        text = f"<span style='color:{color}'>{bar} {word}</span>"
        if problems:
            text += f"<br><span style='color:{BAD}'>Needs " + ", ".join(problems) + "</span>"
        elif self.confirm.text() and self.confirm.text() != pw:
            text += f"<br><span style='color:{BAD}'>Passwords don't match yet</span>"
        elif self.confirm.text():
            text += f"<br><span style='color:{GOOD}'>✓ Passwords match</span>"
        self.meter.setText(text)


class AuthDialog(QDialog):
    """First-run Admin setup, login, sign-up and forgot-password, all in one window."""

    SETUP, LOGIN, SIGNUP, FORGOT = range(4)

    def __init__(self, db: dbm.Database, message: str = "", parent=None):
        super().__init__(parent)
        self.db = db
        self.user: Optional[dbm.User] = None
        self.remember = False
        self.setWindowTitle(f"{APP_TITLE} — Sign in")
        icon_path = os.path.join(se.ASSETS_DIR, "app.ico")
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))
        self.setMinimumWidth(480)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(28, 22, 28, 22)
        head = QHBoxLayout()
        if os.path.exists(icon_path):
            logo = QLabel()
            logo.setPixmap(QIcon(icon_path).pixmap(56, 56))
            head.addWidget(logo)
        titles = QVBoxLayout()
        titles.addWidget(label(APP_TITLE, "h1"))
        self.subtitle = label("", "statlabel")
        titles.addWidget(self.subtitle)
        head.addLayout(titles, 1)
        outer.addLayout(head)
        self.stack = QStackedWidget()
        outer.addWidget(self.stack)
        self.stack.addWidget(self._build_setup())
        self.stack.addWidget(self._build_login())
        self.stack.addWidget(self._build_signup())
        self.stack.addWidget(self._build_forgot())
        self.go(self.LOGIN if db.auth.has_users() else self.SETUP)
        if message:
            self.login_msg.setStyleSheet(f"color:{BAD if message.startswith('!') else GOOD};")
            self.login_msg.setText(message.lstrip("!"))

    def go(self, page: int) -> None:
        self.stack.setCurrentIndex(page)
        self.subtitle.setText({self.SETUP: "First start: create the Admin account",
                               self.LOGIN: "Sign in to continue",
                               self.SIGNUP: "Create a staff or guardian account",
                               self.FORGOT: "Reset your password with your recovery code"}[page])
        for err in (self.setup_err, self.signup_err, self.forgot_err):
            err.setText("")
        self.adjustSize()

    # ----- pages -----
    def _build_setup(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addWidget(label("Welcome! This is the first time the app has been opened on this PC. Create the "
                            "<b>Admin</b> account: the Admin verifies other accounts, manages staff and can back up "
                            "or delete records.", wrap=True))
        form = QFormLayout()
        self.setup_name, self.setup_user, self.setup_email = QLineEdit(), QLineEdit(), QLineEdit()
        self.setup_name.setPlaceholderText("e.g. Muhammad Talha")
        self.setup_user.setPlaceholderText("e.g. talha")
        self.setup_email.setPlaceholderText("e.g. talha@example.com")
        form.addRow("Full name", self.setup_name)
        form.addRow("Username", self.setup_user)
        form.addRow("Email", self.setup_email)
        lay.addLayout(form)
        self.setup_pw = PasswordFields(self.setup_user)
        lay.addWidget(self.setup_pw)
        self.setup_err = label("", "error", wrap=True)
        lay.addWidget(self.setup_err)
        lay.addWidget(button("Create Admin account", self._do_setup, "primary"))
        return w

    def _build_login(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        form = QFormLayout()
        self.login_user = QLineEdit()
        self.login_user.setPlaceholderText("Username or email")
        self.login_pw = password_edit("Password")
        self.login_pw.returnPressed.connect(self._do_login)
        self.login_user.returnPressed.connect(self.login_pw.setFocus)
        form.addRow("Username", self.login_user)
        form.addRow("Password", self.login_pw)
        lay.addLayout(form)
        self.remember_chk = QCheckBox(f"Keep me signed in on this PC for {dbm.REMEMBER_DAYS} days")
        lay.addWidget(self.remember_chk)
        self.login_msg = label("", "error", wrap=True)
        lay.addWidget(self.login_msg)
        lay.addWidget(button("Sign in", self._do_login, "primary"))
        links = QHBoxLayout()
        links.addWidget(button("Create an account", lambda: self.go(self.SIGNUP), "link"))
        links.addStretch(1)
        links.addWidget(button("Forgot password?", lambda: self.go(self.FORGOT), "link"))
        lay.addLayout(links)
        lay.addWidget(label("🔒 Everything stays on this PC. No video or pictures are saved.", "statlabel", wrap=True))
        return w

    def _build_signup(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        form = QFormLayout()
        self.su_name, self.su_user, self.su_email = QLineEdit(), QLineEdit(), QLineEdit()
        self.su_name.setPlaceholderText("Your full name")
        self.su_user.setPlaceholderText("3–20 letters, numbers, _ or .")
        self.su_email.setPlaceholderText("name@example.com")
        self.su_role = QComboBox()
        self.su_role.addItem(dbm.ROLE_NAMES["therapist"], "therapist")
        self.su_role.addItem("Parent / Guardian", "guardian")
        form.addRow("Full name", self.su_name)
        form.addRow("Username", self.su_user)
        form.addRow("Email", self.su_email)
        form.addRow("I am a", self.su_role)
        lay.addLayout(form)
        self.su_pw = PasswordFields(self.su_user)
        lay.addWidget(self.su_pw)
        for edit, check in ((self.su_user, dbm.validate_username), (self.su_email, dbm.validate_email),
                            (self.su_name, dbm.validate_name)):
            edit.editingFinished.connect(lambda e=edit, c=check: self._live_check(e, c))
        lay.addWidget(label("An Admin must <b>verify</b> your account before you can sign in.", "statlabel", wrap=True))
        self.signup_err = label("", "error", wrap=True)
        lay.addWidget(self.signup_err)
        lay.addWidget(button("Create account", self._do_signup, "primary"))
        lay.addWidget(button("← Back to sign in", lambda: self.go(self.LOGIN), "link"))
        return w

    def _build_forgot(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addWidget(label("Enter the recovery code you saved when you created your account. No code? Ask the "
                            "Admin to give you a temporary password.", wrap=True))
        form = QFormLayout()
        self.fg_user, self.fg_code = QLineEdit(), QLineEdit()
        self.fg_user.setPlaceholderText("Username or email")
        self.fg_code.setPlaceholderText("e.g. 7KQM-X2PD-9WHT")
        form.addRow("Username", self.fg_user)
        form.addRow("Recovery code", self.fg_code)
        lay.addLayout(form)
        self.fg_pw = PasswordFields(self.fg_user, "New password")
        lay.addWidget(self.fg_pw)
        self.forgot_err = label("", "error", wrap=True)
        lay.addWidget(self.forgot_err)
        lay.addWidget(button("Set new password", self._do_forgot, "primary"))
        lay.addWidget(button("← Back to sign in", lambda: self.go(self.LOGIN), "link"))
        return w

    # ----- actions -----
    def _live_check(self, edit: QLineEdit, check) -> None:
        if not edit.text().strip():
            mark(edit, False)
            return
        try:
            check(edit.text())
            mark(edit, False)
            self.signup_err.setText("")
        except ValidationError as exc:
            mark(edit, True)
            self.signup_err.setText(str(exc))

    def _field_error(self, err_label: QLabel, exc: Exception, fields: Dict[str, QWidget]) -> None:
        err_label.setText(str(exc))
        for name, widget in fields.items():
            mark(widget, getattr(exc, "field", "") == name)
        widget = fields.get(getattr(exc, "field", ""))
        if widget:
            widget.setFocus()

    def _do_setup(self) -> None:
        fields = {"full_name": self.setup_name, "username": self.setup_user, "email": self.setup_email,
                  "password": self.setup_pw.password, "confirm": self.setup_pw.confirm}
        try:
            user, code = self.db.auth.signup(self.setup_user.text(), self.setup_email.text(), self.setup_name.text(),
                                             self.setup_pw.password.text(), self.setup_pw.confirm.text())
        except ValidationError as exc:
            self._field_error(self.setup_err, exc, fields)
            return
        RecoveryCodeDialog(code, user.username, self, "Admin account created.").exec()
        self.user = self.db.auth.login(user.username, self.setup_pw.password.text())
        self.accept()

    def _do_login(self) -> None:
        self.login_msg.setStyleSheet(f"color:{BAD};")
        try:
            self.user = self.db.auth.login(self.login_user.text(), self.login_pw.text())
        except AuthError as exc:
            self.login_msg.setText(str(exc))
            self.login_pw.clear()
            self.login_pw.setFocus()
            return
        self.remember = self.remember_chk.isChecked()
        self.accept()

    def _do_signup(self) -> None:
        fields = {"full_name": self.su_name, "username": self.su_user, "email": self.su_email,
                  "password": self.su_pw.password, "confirm": self.su_pw.confirm}
        try:
            user, code = self.db.auth.signup(self.su_user.text(), self.su_email.text(), self.su_name.text(),
                                             self.su_pw.password.text(), self.su_pw.confirm.text(),
                                             self.su_role.currentData())
        except ValidationError as exc:
            self._field_error(self.signup_err, exc, fields)
            return
        RecoveryCodeDialog(code, user.username, self).exec()
        for e in (self.su_name, self.su_user, self.su_email, self.su_pw.password, self.su_pw.confirm):
            e.clear()
        self.go(self.LOGIN)
        self.login_user.setText(user.username)
        self.login_msg.setStyleSheet(f"color:{GOOD};")
        self.login_msg.setText("Account created. An Admin needs to verify it before you can sign in.")

    def _do_forgot(self) -> None:
        fields = {"code": self.fg_code, "password": self.fg_pw.password, "confirm": self.fg_pw.confirm}
        try:
            code = self.db.auth.reset_with_recovery(self.fg_user.text(), self.fg_code.text(),
                                                    self.fg_pw.password.text(), self.fg_pw.confirm.text())
        except ValidationError as exc:
            self._field_error(self.forgot_err, exc, fields)
            return
        RecoveryCodeDialog(code, self.fg_user.text().strip(), self,
                           "Password changed. Your old recovery code no longer works.").exec()
        self.go(self.LOGIN)
        self.login_user.setText(self.fg_user.text().strip())
        self.login_msg.setStyleSheet(f"color:{GOOD};")
        self.login_msg.setText("Password changed. Sign in with your new password.")
        for e in (self.fg_code, self.fg_pw.password, self.fg_pw.confirm):
            e.clear()


class ChangePasswordDialog(QDialog):
    def __init__(self, db: dbm.Database, user: dbm.User, forced: bool = False, parent=None):
        super().__init__(parent)
        self.db, self.user, self.forced = db, user, forced
        self.setWindowTitle("Change password")
        lay = QVBoxLayout(self)
        if forced:
            lay.addWidget(label("You signed in with a temporary password. Please choose your own password now.",
                                "h2", wrap=True))
        form = QFormLayout()
        self.old = password_edit("Current (or temporary) password")
        form.addRow("Current password", self.old)
        lay.addLayout(form)
        name_src = QLineEdit(user.username)
        self.fields = PasswordFields(name_src, "New password")
        lay.addWidget(self.fields)
        self.err = label("", "error", wrap=True)
        lay.addWidget(self.err)
        row = QHBoxLayout()
        if not forced:
            row.addWidget(button("Cancel", self.reject))
        row.addWidget(button("Change password", self._save, "primary"))
        lay.addLayout(row)

    def _save(self) -> None:
        try:
            self.db.auth.change_password(self.user.id, self.old.text(), self.fields.password.text(),
                                         self.fields.confirm.text())
        except ValidationError as exc:
            self.err.setText(str(exc))
            return
        self.accept()


# ---------------------------------------------------------------------------
# Charts (drawn with QPainter so they work on screen and in PDF reports)
# ---------------------------------------------------------------------------
def _theme(dark: bool) -> Dict[str, QColor]:
    if dark:
        return {"bg": QColor("#1f2029"), "grid": QColor("#33343f"), "text": QColor("#c8c8d4"),
                "muted": QColor("#8a8a99"), "bar": QColor(255, 140, 0, 55), "empty": QColor("#2a2b36")}
    return {"bg": QColor("#ffffff"), "grid": QColor("#e3e3ea"), "text": QColor("#333340"),
            "muted": QColor("#777788"), "bar": QColor(255, 140, 0, 60), "empty": QColor("#eeeef2")}


def paint_accuracy_chart(p: QPainter, rect: QRectF, daily: List, dark: bool = True) -> None:
    """Accuracy per day (line) with the number of practice answers per day (faint bars)."""
    c = _theme(dark)
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.fillRect(rect, c["bg"])
    points = [(d, acc, n) for d, acc, n, _signs in daily if acc is not None]
    f = QFont(p.font())
    f.setPointSizeF(8.5)
    p.setFont(f)
    if not points:
        p.setPen(c["muted"])
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, "No practice answers yet.\nStart a session and use the Practice tab.")
        p.restore()
        return
    left, right, top, bottom = 44, 14, 14, 30
    plot = QRectF(rect.left() + left, rect.top() + top, rect.width() - left - right, rect.height() - top - bottom)
    for pct in (0, 25, 50, 75, 100):
        y = plot.bottom() - plot.height() * pct / 100
        p.setPen(QPen(c["grid"], 1))
        p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
        p.setPen(c["muted"])
        p.drawText(QRectF(rect.left(), y - 8, left - 6, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{pct}%")
    n = len(points)
    step = plot.width() / max(1, n)
    xs = [plot.left() + step * (i + 0.5) for i in range(n)]
    max_n = max(pt[2] for pt in points)
    bar_w = min(26.0, step * 0.6)
    for x, (_d, _acc, cnt) in zip(xs, points):
        h = plot.height() * 0.35 * cnt / max_n
        p.fillRect(QRectF(x - bar_w / 2, plot.bottom() - h, bar_w, h), c["bar"])
    path = QPainterPath()
    for i, (x, (_d, acc, _n)) in enumerate(zip(xs, points)):
        y = plot.bottom() - plot.height() * acc
        path.moveTo(x, y) if i == 0 else path.lineTo(x, y)
    p.setPen(QPen(QColor(ACCENT), 2.5))
    p.drawPath(path)
    label_every = max(1, int(n / max(1, plot.width() / 70)) + (1 if n > plot.width() / 70 else 0))
    for i, (x, (d, acc, cnt)) in enumerate(zip(xs, points)):
        y = plot.bottom() - plot.height() * acc
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(pct_color(acc)))
        p.drawEllipse(QPointF(x, y), 4.5, 4.5)
        if n <= 12 or i == n - 1:
            p.setPen(c["text"])
            p.drawText(QRectF(x - 22, y - 20, 44, 14), Qt.AlignmentFlag.AlignCenter, f"{acc:.0%}")
        if i % label_every == 0 or i == n - 1:
            p.setPen(c["muted"])
            p.drawText(QRectF(x - 30, plot.bottom() + 6, 60, 16), Qt.AlignmentFlag.AlignCenter, d.strftime("%d %b"))
    p.restore()


def paint_letter_grid(p: QPainter, rect: QRectF, letters: Dict, dark: bool = True) -> None:
    """One tile per letter: green = mastered, amber = learning, red = needs practice, grey = not tried."""
    c = _theme(dark)
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.fillRect(rect, c["bg"])
    items = list(se.STATIC_LETTERS) + sorted(k for k in letters if k not in se.STATIC_LETTERS)
    cols = 8
    rows = (len(items) + cols - 1) // cols
    gap = 6
    w = (rect.width() - gap * (cols + 1)) / cols
    h = (rect.height() - gap * (rows + 1)) / rows
    big, small = QFont(p.font()), QFont(p.font())
    big.setPointSizeF(max(9.0, min(18.0, h * 0.30)))
    big.setBold(True)
    small.setPointSizeF(max(6.5, min(9.0, h * 0.15)))
    for i, key in enumerate(items):
        r, col = divmod(i, cols)
        cell = QRectF(rect.left() + gap + col * (w + gap), rect.top() + gap + r * (h + gap), w, h)
        acc, n = letters.get(key, (None, 0))
        fill = c["empty"] if acc is None else QColor(pct_color(acc))
        if acc is not None:
            fill.setAlpha(210)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(fill)
        p.drawRoundedRect(cell, 6, 6)
        p.setPen(QColor("#111111") if acc is not None else c["muted"])
        p.setFont(big)
        p.drawText(QRectF(cell.left(), cell.top() + 2, cell.width(), cell.height() * 0.58),
                   Qt.AlignmentFlag.AlignCenter, key if len(key) <= 4 else key[:4])
        p.setFont(small)
        p.drawText(QRectF(cell.left(), cell.top() + cell.height() * 0.55, cell.width(), cell.height() * 0.42),
                   Qt.AlignmentFlag.AlignCenter, f"{acc:.0%} · {n}" if acc is not None else "–")
    p.restore()


def render_chart(painter_fn, data, width: int = 760, height: int = 260, dark: bool = False) -> QImage:
    img = QImage(width * 2, height * 2, QImage.Format.Format_ARGB32)
    img.setDevicePixelRatio(2)
    img.fill(QColor("white") if not dark else QColor("#1f2029"))
    p = QPainter(img)
    painter_fn(p, QRectF(0, 0, width, height), data, dark)
    p.end()
    return img


class ChartWidget(QWidget):
    def __init__(self, painter_fn, min_height: int = 220):
        super().__init__()
        self.painter_fn, self.data = painter_fn, None
        self.setMinimumHeight(min_height)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_data(self, data) -> None:
        self.data = data
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        self.painter_fn(p, QRectF(self.rect()), self.data if self.data is not None else ([] if self.painter_fn is paint_accuracy_chart else {}), True)
        p.end()


# ---------------------------------------------------------------------------
# PDF report
# ---------------------------------------------------------------------------
def write_patient_report(db: dbm.Database, user: dbm.User, patient_id: int, path: str) -> str:
    info = db.clinic.get_patient(user, patient_id)
    st = db.clinic.patient_stats(user, patient_id)
    notes = db.clinic.list_notes(user, patient_id)[:10] if can(user, "add_note") else []
    doc = QTextDocument()
    doc.addResource(QTextDocument.ResourceType.ImageResource, QUrl("chart://accuracy"),
                    render_chart(paint_accuracy_chart, st["daily"], 700, 240))
    doc.addResource(QTextDocument.ResourceType.ImageResource, QUrl("chart://letters"),
                    render_chart(paint_letter_grid, st["letters"], 700, 230))
    first = min((r["started_at"] for r in st["recent"]), default=None)
    last = max((r["started_at"] for r in st["recent"]), default=None)
    guardian = (f"{info['guardian_name']} ({info['guardian_relation'] or 'guardian'}), {info['guardian_phone'] or 'no phone'}"
                if info["guardian_name"] else "–")

    def row(k, v):
        return f"<tr><td style='color:#666;padding:3px 14px 3px 0'>{k}</td><td style='padding:3px 0'><b>{v}</b></td></tr>"

    def esc(text: str) -> str:
        return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")

    sessions_rows = "".join(
        f"<tr><td>{fmt_dt(r['started_at'])}</td><td>{fmt_minutes(r['minutes'])}</td><td>{esc(r['by'])}</td>"
        f"<td>{esc(r['modes'] or '–')}</td><td align='right'>{r['signs']}</td><td align='right'>{r['attempts']}</td>"
        f"<td align='right'>{fmt_pct(r['accuracy'])}</td></tr>" for r in st["recent"][:15])
    notes_html = "".join(f"<p><b>{fmt_dt(n['at'])}, {esc(n['by'])}:</b> {esc(n['text'])}</p>" for n in notes)
    html = f"""
    <html><body style="font-family:Arial; font-size:10pt; color:#222">
    <table width="100%"><tr><td><span style="font-size:18pt; font-weight:bold">Progress report</span><br>
    <span style="color:#666">{APP_TITLE}</span></td>
    <td align="right" style="color:#666">Generated {datetime.now():%d %b %Y %H:%M}<br>by {esc(user.full_name)}</td></tr></table>
    <hr>
    <table>{row('Patient', esc(info['full_name']))}
    {row('Age group', ('Child' if info['age_group'] == 'child' else 'Adult') + (f", {info['age']} years" if info['age'] is not None else ''))}
    {row('Hearing level', info['hearing_level'])}{row('Language', info['language'])}
    {row('Parent / guardian', esc(guardian))}
    {row('Period', f"{fmt_dt(first, False)} – {fmt_dt(last, False)}" if first else 'No sessions yet')}</table>
    <h3 style="color:#d97400">Summary</h3>
    <table>{row('Sessions', st['sessions'])}{row('Total time', fmt_minutes(st['minutes']))}
    {row('Practice answers', f"{st['attempts']} (skipped {st['skipped']})")}
    {row('Practice accuracy', fmt_pct(st['accuracy']))}{row('Best streak', st['best_streak'])}
    {row('Average time to a correct sign', f"{st['avg_seconds']:.1f} s" if st['avg_seconds'] else '–')}
    {row('Signs typed in Recognize', st['signs'])}
    {row('Letters mastered', (', '.join(st['mastered']) or 'none yet') + f" ({len(st['mastered'])})")}
    {row('Needs more practice', ', '.join(st['weakest']) or '–')}</table>
    <h3 style="color:#d97400">Accuracy over time</h3>
    <p><img src="chart://accuracy" width="760" height="261"></p>
    <p style="color:#666; font-size:8pt">Line: share of correct practice answers per day. Bars: number of answers.</p>
    <h3 style="color:#d97400">Letters</h3>
    <p><img src="chart://letters" width="760" height="250"></p>
    <p style="color:#666; font-size:8pt">Green: mastered (80%+ over at least {dbm.MASTERED_MIN_TRIES} tries). Amber: learning.
    Red: needs practice. Grey: not tried. Each tile shows accuracy and number of tries.</p>
    <h3 style="color:#d97400">Recent sessions</h3>
    <table width="100%" cellspacing="0" cellpadding="3" border="0" style="border-collapse:collapse">
    <tr style="background:#f0f0f4"><th align="left">Date</th><th align="left">Length</th><th align="left">With</th>
    <th align="left">Activities</th><th align="right">Signs</th><th align="right">Answers</th><th align="right">Accuracy</th></tr>
    {sessions_rows or '<tr><td colspan="7">No sessions yet.</td></tr>'}</table>
    {'<h3 style="color:#d97400">Notes</h3>' + notes_html if notes_html else ''}
    <hr><p style="color:#888; font-size:8pt">This report contains practice results only. The app never stores video or
    pictures. Confidential: share only with the patient, their guardian and their care team.</p>
    </body></html>"""
    doc.setHtml(html)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    writer = QPdfWriter(path)
    writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
    writer.setResolution(110)
    writer.setTitle(f"Progress report - {info['full_name']}")
    writer.setCreator(APP_TITLE)
    doc.setPageSize(QSizeF(writer.width(), writer.height()))
    doc.print_(writer)
    db.clinic.record_report(user, patient_id, "pdf")
    return path


# ---------------------------------------------------------------------------
# Patient form
# ---------------------------------------------------------------------------
class PatientDialog(QDialog):
    def __init__(self, db: dbm.Database, user: dbm.User, patient_id: Optional[int] = None, parent=None):
        super().__init__(parent)
        self.db, self.user, self.patient_id = db, user, patient_id
        self.saved_id: Optional[int] = None
        self.setWindowTitle("Edit patient" if patient_id else "New patient")
        self.setMinimumWidth(520)
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.name = QLineEdit()
        self.name.setPlaceholderText("Patient's full name")
        self.group = QComboBox()
        self.group.addItem("Child (under 18)", "child")
        self.group.addItem("Adult", "adult")
        dob_row = QHBoxLayout()
        self.dob = QDateEdit()
        self.dob.setCalendarPopup(True)
        self.dob.setDisplayFormat("dd MMM yyyy")
        self.dob.setMaximumDate(QDate.currentDate())
        self.dob.setDate(QDate.currentDate().addYears(-8))
        self.dob_known = QCheckBox("Known")
        self.dob_known.setChecked(True)
        self.dob_known.toggled.connect(self.dob.setEnabled)
        self.dob.dateChanged.connect(self._dob_changed)
        dob_row.addWidget(self.dob, 1)
        dob_row.addWidget(self.dob_known)
        self.hearing = QComboBox()
        self.hearing.addItems(dbm.HEARING_LEVELS)
        self.language = QComboBox()
        self.language.addItems(dbm.LANGUAGES)
        form.addRow("Full name", self.name)
        form.addRow("Age group", self.group)
        form.addRow("Date of birth", dob_row)
        form.addRow("Hearing level", self.hearing)
        form.addRow("Language", self.language)
        lay.addLayout(form)

        g = QGroupBox("Parent / guardian")
        gf = QFormLayout(g)
        self.g_name, self.g_phone = QLineEdit(), QLineEdit()
        self.g_name.setPlaceholderText("Required for children")
        self.g_phone.setPlaceholderText("e.g. 0300-1234567")
        self.g_rel = QComboBox()
        self.g_rel.setEditable(True)
        self.g_rel.addItems(["Mother", "Father", "Grandparent", "Sibling", "Carer", "Other"])
        self.g_login = QComboBox()
        self.g_login.addItem("— no login —", None)
        for u in db.auth.list_users(role="guardian", only_ready=True):
            self.g_login.addItem(f"{u.full_name} ({u.username})", u.id)
        gf.addRow("Name", self.g_name)
        gf.addRow("Relation", self.g_rel)
        gf.addRow("Phone", self.g_phone)
        gf.addRow("Guardian login", self.g_login)
        gf.addRow("", label("A linked guardian can sign in and see only this patient's progress.", "statlabel", wrap=True))
        lay.addWidget(g)

        self.consent = QCheckBox()
        self.consent_text = label("", wrap=True)
        crow = QHBoxLayout()
        crow.addWidget(self.consent, 0, Qt.AlignmentFlag.AlignTop)
        crow.addWidget(self.consent_text, 1)
        lay.addLayout(crow)
        self.group.currentIndexChanged.connect(self._group_changed)
        self.err = label("", "error", wrap=True)
        lay.addWidget(self.err)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(button("Cancel", self.reject))
        row.addWidget(button("💾 Save", self._save, "primary"))
        lay.addLayout(row)
        if patient_id:
            self._load()
        self._group_changed()

    def _group_changed(self) -> None:
        child = self.group.currentData() == "child"
        who = "The parent or guardian has" if child else "The patient has"
        self.consent_text.setText(f"<b>{who} agreed</b> that this app may store practice results and notes for "
                                  "this patient on this PC. (No video or pictures are stored.)")

    def _dob_changed(self, qd: QDate) -> None:
        age = dbm.age_from_dob(qd.toPython())
        if age is not None:
            self.group.setCurrentIndex(self.group.findData("child" if age < 18 else "adult"))

    def _load(self) -> None:
        p = self.db.clinic.get_patient(self.user, self.patient_id)
        self.name.setText(p["full_name"])
        self.group.setCurrentIndex(self.group.findData(p["age_group"]))
        if p["date_of_birth"]:
            self.dob.setDate(QDate(p["date_of_birth"]))
        else:
            self.dob_known.setChecked(False)
        self.group.setCurrentIndex(self.group.findData(p["age_group"]))
        self.hearing.setCurrentText(p["hearing_level"])
        self.language.setCurrentText(p["language"])
        self.g_name.setText(p["guardian_name"])
        self.g_rel.setCurrentText(p["guardian_relation"])
        self.g_phone.setText(p["guardian_phone"])
        idx = self.g_login.findData(p["guardian_user_id"])
        self.g_login.setCurrentIndex(max(0, idx))
        self.consent.setChecked(p["consent_given"])

    def _save(self) -> None:
        data = {"full_name": self.name.text(), "age_group": self.group.currentData(),
                "date_of_birth": self.dob.date().toPython() if self.dob_known.isChecked() else None,
                "hearing_level": self.hearing.currentText(), "language": self.language.currentText(),
                "guardian_name": self.g_name.text(), "guardian_relation": self.g_rel.currentText(),
                "guardian_phone": self.g_phone.text(), "guardian_user_id": self.g_login.currentData(),
                "consent_given": self.consent.isChecked()}
        fields = {"full_name": self.name, "guardian_name": self.g_name, "phone": self.g_phone}
        try:
            self.saved_id = self.db.clinic.save_patient(self.user, data, self.patient_id)
        except (ValidationError, AuthError) as exc:
            self.err.setText(str(exc))
            for name, w in fields.items():
                mark(w, getattr(exc, "field", "") == name)
            return
        self.accept()


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------
class DashboardPage(QWidget):
    """Home overview, patient list and one patient's history."""

    start_session_requested = Signal(int)
    patients_changed = Signal()

    def __init__(self, db: dbm.Database, user: dbm.User):
        super().__init__()
        self.db, self.user = db, user
        self.patient_id: Optional[int] = None
        lay = QVBoxLayout(self)
        nav = QHBoxLayout()
        self.home_btn = button("🏠 Overview", lambda: self.show_page(0))
        self.list_btn = button("🧑‍🤝‍🧑 Patients", lambda: self.show_page(1))
        for b in (self.home_btn, self.list_btn):
            b.setCheckable(True)
            nav.addWidget(b)
        nav.addStretch(1)
        if can(user, "manage_patients"):
            nav.addWidget(button("➕ New patient", self.new_patient, "primary"))
        lay.addLayout(nav)
        self.stack = QStackedWidget()
        lay.addWidget(self.stack, 1)
        self.stack.addWidget(self._build_home())
        self.stack.addWidget(self._build_list())
        self.stack.addWidget(self._build_detail())
        self.show_page(0)

    # ----- pages -----
    def _build_home(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        title = "My children" if self.user.role == "guardian" else "Overview"
        lay.addWidget(label(title, "h1"))
        cards = QHBoxLayout()
        self.c_total, self.c_children = StatCard("Patients"), StatCard("Children")
        self.c_adults, self.c_active = StatCard("Adults"), StatCard("Seen in last 30 days", color=GOOD)
        self.c_today = StatCard("Sessions today", color=ACCENT)
        for c in (self.c_total, self.c_children, self.c_adults, self.c_active, self.c_today):
            cards.addWidget(c)
        lay.addLayout(cards)
        cols = QHBoxLayout()
        left, right = QVBoxLayout(), QVBoxLayout()
        left.addWidget(label("Recent sessions", "h2"))
        self.today_table = make_table(["When", "Patient", "With", "Length"], 1)
        self.today_table.doubleClicked.connect(lambda: self._open_from(self.today_table))
        left.addWidget(self.today_table)
        right.addWidget(label(f"Not seen for {dbm.NOT_SEEN_DAYS}+ days", "h2"))
        self.notseen_table = make_table(["Patient", "Group", "Last visit"], 0)
        self.notseen_table.doubleClicked.connect(lambda: self._open_from(self.notseen_table))
        right.addWidget(self.notseen_table)
        right.addWidget(label("Double-click a patient to open their records.", "statlabel"))
        cols.addLayout(left, 1)
        cols.addLayout(right, 1)
        lay.addLayout(cols, 1)
        return w

    def _build_list(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        top = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("🔍 Search by name")
        self.search.textChanged.connect(self.refresh_list)
        self.filter = QComboBox()
        self.filter.addItem("All", None)
        self.filter.addItem("Children", "child")
        self.filter.addItem("Adults", "adult")
        self.filter.currentIndexChanged.connect(self.refresh_list)
        top.addWidget(self.search, 1)
        top.addWidget(self.filter)
        lay.addLayout(top)
        self.patient_table = make_table(["Name", "Group", "Age", "Hearing", "Last visit", "Sessions", "Accuracy"], 0)
        self.patient_table.doubleClicked.connect(lambda: self._open_from(self.patient_table))
        lay.addWidget(self.patient_table, 1)
        row = QHBoxLayout()
        row.addWidget(button("📂 Open records", lambda: self._open_from(self.patient_table)))
        row.addWidget(button("▶ Start session", self._start_from_list, "primary"))
        row.addStretch(1)
        self.list_count = label("", "statlabel")
        row.addWidget(self.list_count)
        lay.addLayout(row)
        return w

    def _build_detail(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        w = QWidget()
        scroll.setWidget(w)
        lay = QVBoxLayout(w)
        head = QHBoxLayout()
        head.addWidget(button("← Back", lambda: self.show_page(1)))
        self.d_name = label("", "h1")
        head.addWidget(self.d_name)
        head.addStretch(1)
        head.addWidget(button("▶ Start session", lambda: self.start_session_requested.emit(self.patient_id), "primary"))
        if can(self.user, "manage_patients"):
            head.addWidget(button("✏ Edit", self.edit_patient))
        if can(self.user, "export"):
            head.addWidget(button("🧾 PDF report", self.pdf_report))
            export = QPushButton("⤓ Export data")
            menu = QMenu(export)
            menu.addAction("Spreadsheet (CSV): every activity", lambda: self.export("csv"))
            menu.addAction("Full record (JSON): for a data request or transfer", lambda: self.export("json"))
            export.setMenu(menu)
            head.addWidget(export)
        if can(self.user, "delete_patient"):
            head.addWidget(button("🗑 Delete", self.delete_patient, "danger"))
        lay.addLayout(head)
        self.d_badges = QHBoxLayout()
        lay.addLayout(self.d_badges)
        cards = QHBoxLayout()
        self.d_sessions, self.d_time = StatCard("Sessions"), StatCard("Total time")
        self.d_acc, self.d_mastered = StatCard("Practice accuracy"), StatCard("Letters mastered", color=GOOD)
        self.d_streak, self.d_signs = StatCard("Best streak", color=ACCENT), StatCard("Signs typed")
        for c in (self.d_sessions, self.d_time, self.d_acc, self.d_mastered, self.d_streak, self.d_signs):
            cards.addWidget(c)
        lay.addLayout(cards)
        charts = QHBoxLayout()
        a = QVBoxLayout()
        a.addWidget(label("Accuracy over time", "h2"))
        self.acc_chart = ChartWidget(paint_accuracy_chart)
        a.addWidget(self.acc_chart)
        b = QVBoxLayout()
        b.addWidget(label("Letters (accuracy · tries)", "h2"))
        self.grid_chart = ChartWidget(paint_letter_grid)
        b.addWidget(self.grid_chart)
        charts.addLayout(a, 1)
        charts.addLayout(b, 1)
        lay.addLayout(charts)
        self.d_summary = label("", wrap=True)
        lay.addWidget(self.d_summary)
        lower = QHBoxLayout()
        s = QVBoxLayout()
        s.addWidget(label("Session history", "h2"))
        self.sess_table = make_table(["Date", "Length", "With", "Activities", "Signs", "Answers", "Accuracy"], 3)
        self.sess_table.setMinimumHeight(220)
        s.addWidget(self.sess_table)
        lower.addLayout(s, 3)
        self.notes_box = QWidget()
        n = QVBoxLayout(self.notes_box)
        n.setContentsMargins(0, 0, 0, 0)
        n.addWidget(label("Notes", "h2"))
        self.notes_list = QListWidget()
        self.notes_list.setWordWrap(True)
        n.addWidget(self.notes_list, 1)
        self.note_edit = QPlainTextEdit()
        self.note_edit.setPlaceholderText("e.g. Struggled with M and N, practise again next week.")
        self.note_edit.setFixedHeight(64)
        n.addWidget(self.note_edit)
        n.addWidget(button("➕ Add note", self.add_note))
        lower.addWidget(self.notes_box, 2)
        self.notes_box.setVisible(can(self.user, "add_note"))
        lay.addLayout(lower)
        return scroll

    # ----- navigation -----
    def show_page(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        self.home_btn.setChecked(index == 0)
        self.list_btn.setChecked(index in (1, 2))
        self.refresh()

    def refresh(self) -> None:
        index = self.stack.currentIndex()
        if index == 0:
            self.refresh_home()
        elif index == 1:
            self.refresh_list()
        elif self.patient_id:
            self.refresh_detail()

    def open_patient(self, patient_id: int) -> None:
        self.patient_id = patient_id
        try:
            self.db.clinic.get_patient(self.user, patient_id, log_view=True)
        except AuthError as exc:
            QMessageBox.warning(self, APP_TITLE, str(exc))
            return
        self.show_page(2)

    def _open_from(self, table: QTableWidget) -> None:
        pid = selected_data(table)
        if pid:
            self.open_patient(pid)

    def _start_from_list(self) -> None:
        pid = selected_data(self.patient_table)
        if pid:
            self.start_session_requested.emit(pid)
        else:
            QMessageBox.information(self, APP_TITLE, "Select a patient first.")

    # ----- data -----
    def refresh_home(self) -> None:
        hs = self.db.clinic.home_stats(self.user)
        self.c_total.set(str(hs["total"]))
        self.c_children.set(str(hs["children"]))
        self.c_adults.set(str(hs["adults"]))
        self.c_active.set(str(hs["active"]))
        self.c_today.set(str(hs["today_count"]))
        self.today_table.setRowCount(len(hs["recent"]))
        today = date.today()
        for r, t in enumerate(hs["recent"]):
            when = t["time"].strftime("Today %H:%M") if t["time"].date() == today else fmt_dt(t["time"])
            set_row(self.today_table, r, [when, t["patient"], t["by"],
                                          "in progress" if t["open"] else fmt_minutes(t["minutes"])],
                    data=t["patient_id"], colors={3: ACCENT if t["open"] else MUTED})
        self.notseen_table.setRowCount(len(hs["not_seen"]))
        for r, p in enumerate(hs["not_seen"]):
            set_row(self.notseen_table, r, [p["name"], p["age_group"].title(), fmt_dt(p["last_visit"], False)],
                    data=p["id"], colors={2: WARN})

    def refresh_list(self) -> None:
        rows = self.db.clinic.list_patients(self.user, self.search.text(), self.filter.currentData())
        self.patient_table.setRowCount(len(rows))
        for r, p in enumerate(rows):
            set_row(self.patient_table, r, [p["name"], p["age_group"].title(), p["age"] if p["age"] is not None else "–",
                                            p["hearing_level"], fmt_dt(p["last_visit"], False), p["sessions"],
                                            fmt_pct(p["accuracy"])], data=p["id"], colors={6: pct_color(p["accuracy"])})
        self.list_count.setText(f"{len(rows)} patient(s)")

    def refresh_detail(self) -> None:
        try:
            info = self.db.clinic.get_patient(self.user, self.patient_id)
        except AuthError:
            self.show_page(1)
            return
        st = self.db.clinic.patient_stats(self.user, self.patient_id)
        self.d_name.setText(info["full_name"])
        while self.d_badges.count():
            item = self.d_badges.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        badges = ["👶 Child" if info["age_group"] == "child" else "🧑 Adult"]
        if info["age"] is not None:
            badges.append(f"{info['age']} years")
        badges += [f"Hearing: {info['hearing_level']}", f"Language: {info['language']}"]
        if info["guardian_name"]:
            badges.append(f"Guardian: {info['guardian_name']}" + (f" ({info['guardian_relation']})" if info["guardian_relation"] else "")
                          + (f" · {info['guardian_phone']}" if info["guardian_phone"] else ""))
        badges.append(f"Consent: {fmt_dt(info['consent_date'], False) if info['consent_date'] else '–'}")
        for b in badges:
            self.d_badges.addWidget(label(b, "badge"))
        self.d_badges.addStretch(1)
        self.d_sessions.set(str(st["sessions"]))
        self.d_time.set(fmt_minutes(st["minutes"]))
        self.d_acc.set(fmt_pct(st["accuracy"]), pct_color(st["accuracy"]))
        self.d_mastered.set(f"{len(st['mastered'])} / {len(se.STATIC_LETTERS)}")
        self.d_streak.set(str(st["best_streak"]))
        self.d_signs.set(str(st["signs"]))
        self.acc_chart.set_data(st["daily"])
        self.grid_chart.set_data(st["letters"])
        parts = []
        if st["mastered"]:
            parts.append(f"<b style='color:{GOOD}'>Mastered:</b> {', '.join(st['mastered'])}")
        if st["weakest"]:
            parts.append(f"<b style='color:{BAD}'>Needs practice:</b> {', '.join(st['weakest'])}")
        if st["avg_seconds"]:
            parts.append(f"<b>Average time to a correct sign:</b> {st['avg_seconds']:.1f} s")
        if st["top_signs"]:
            parts.append("<b>Most used signs:</b> " + ", ".join(f"{k} ({v})" for k, v in st["top_signs"][:6]))
        self.d_summary.setText("   •   ".join(parts) or "No activity yet. Press ▶ Start session to begin.")
        self.sess_table.setRowCount(len(st["recent"]))
        for r, x in enumerate(st["recent"]):
            set_row(self.sess_table, r, [fmt_dt(x["started_at"]), fmt_minutes(x["minutes"]), x["by"], x["modes"] or "–",
                                         x["signs"], x["attempts"], fmt_pct(x["accuracy"])],
                    colors={6: pct_color(x["accuracy"])})
        if can(self.user, "add_note"):
            self.notes_list.clear()
            for note in self.db.clinic.list_notes(self.user, self.patient_id):
                item = QListWidgetItem(f"{fmt_dt(note['at'])} · {note['by']}\n{note['text']}")
                self.notes_list.addItem(item)

    # ----- actions -----
    def new_patient(self) -> None:
        dlg = PatientDialog(self.db, self.user, parent=self)
        if dlg.exec():
            self.patients_changed.emit()
            self.open_patient(dlg.saved_id)

    def edit_patient(self) -> None:
        dlg = PatientDialog(self.db, self.user, self.patient_id, self)
        if dlg.exec():
            self.patients_changed.emit()
            self.refresh_detail()

    def delete_patient(self) -> None:
        info = self.db.clinic.get_patient(self.user, self.patient_id)
        text = (f"Delete <b>{info['full_name']}</b> and ALL their records (sessions, practice results, notes)?"
                "<br><br>This cannot be undone. Export the data first if it may be needed.")
        if QMessageBox.question(self, APP_TITLE, text) != QMessageBox.StandardButton.Yes:
            return
        try:
            self.db.clinic.delete_patient(self.user, self.patient_id)
        except AuthError as exc:
            QMessageBox.warning(self, APP_TITLE, str(exc))
            return
        self.patient_id = None
        self.patients_changed.emit()
        self.show_page(1)

    def add_note(self) -> None:
        try:
            self.db.clinic.add_note(self.user, self.patient_id, self.note_edit.toPlainText())
        except (ValidationError, AuthError) as exc:
            QMessageBox.information(self, APP_TITLE, str(exc))
            return
        self.note_edit.clear()
        self.refresh_detail()

    def _safe_name(self) -> str:
        info = self.db.clinic.get_patient(self.user, self.patient_id)
        return "".join(ch if ch.isalnum() else "_" for ch in info["full_name"]).strip("_")

    def pdf_report(self) -> None:
        default = os.path.join(REPORT_DIR, f"{self._safe_name()}_report_{date.today():%Y%m%d}.pdf")
        os.makedirs(REPORT_DIR, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, "Save PDF report", default, "PDF (*.pdf)")
        if path:
            write_patient_report(self.db, self.user, self.patient_id, path)
            self._offer_open(path, "Report saved")

    def export(self, kind: str) -> None:
        default = os.path.join(REPORT_DIR, f"{self._safe_name()}_data_{date.today():%Y%m%d}.{kind}")
        os.makedirs(REPORT_DIR, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, "Export patient data", default,
                                              "CSV (*.csv)" if kind == "csv" else "JSON (*.json)")
        if not path:
            return
        if kind == "csv":
            self.db.clinic.export_patient_csv(self.user, self.patient_id, path)
        else:
            self.db.clinic.export_patient_json(self.user, self.patient_id, path)
        self._offer_open(path, "Data exported")

    def _offer_open(self, path: str, title: str) -> None:
        if QMessageBox.question(self, title, f"Saved to:\n{path}\n\nOpen it now?") == QMessageBox.StandardButton.Yes:
            from PySide6.QtGui import QDesktopServices
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))


# ---------------------------------------------------------------------------
# Admin pages
# ---------------------------------------------------------------------------
class UsersPage(QWidget):
    users_changed = Signal()
    database_restored = Signal()

    def __init__(self, db: dbm.Database, admin: dbm.User):
        super().__init__()
        self.db, self.admin = db, admin
        lay = QVBoxLayout(self)
        lay.addWidget(label("Staff and guardian accounts", "h1"))
        self.pending = label("", "h2")
        lay.addWidget(self.pending)
        self.table = make_table(["Name", "Username", "Email", "Role", "Status", "Last sign-in", "Created"], 2)
        lay.addWidget(self.table, 1)
        row = QHBoxLayout()
        row.addWidget(button("✔ Verify / approve", self.approve, "primary"))
        self.role_combo = QComboBox()
        for r in dbm.ROLES:
            self.role_combo.addItem(dbm.ROLE_NAMES[r], r)
        row.addWidget(self.role_combo)
        row.addWidget(button("Set role", self.set_role))
        row.addWidget(button("🔓 Unlock", self.unlock))
        row.addWidget(button("🔑 Temporary password", self.reset_password))
        row.addWidget(button("Deactivate / activate", self.toggle_active, "danger"))
        row.addStretch(1)
        lay.addLayout(row)
        if db.is_sqlite_file:
            box = QGroupBox("Backup")
            b = QHBoxLayout(box)
            b.addWidget(button("💾 Back up database...", self.backup))
            b.addWidget(button("♻ Restore from backup...", self.restore, "danger"))
            b.addWidget(button("📂 Open backups folder", lambda: self._open_folder(dbm.BACKUP_DIR)))
            self.backup_info = label("", "statlabel", wrap=True)
            b.addWidget(self.backup_info, 1)
            lay.addWidget(box)
            self._update_backup_info()
        lay.addWidget(label("New accounts can't sign in until you verify them. Deactivated accounts keep their "
                            "history but can't sign in.", "statlabel", wrap=True))
        self.refresh()

    def _update_backup_info(self) -> None:
        autos = sorted(f for f in os.listdir(dbm.BACKUP_DIR) if f.startswith("auto_")) if os.path.isdir(dbm.BACKUP_DIR) else []
        last = autos[-1][5:15] if autos else "none yet"
        self.backup_info.setText(f"The app also makes an automatic backup each day (last: {last}; the newest "
                                 f"{dbm.AUTO_BACKUPS_KEPT} are kept). Keep a copy on a USB drive too.")

    def _open_folder(self, path: str) -> None:
        from PySide6.QtGui import QDesktopServices
        os.makedirs(path, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def backup(self) -> None:
        default = os.path.join(os.path.expanduser("~"), "Documents", f"signlang_backup_{datetime.now():%Y-%m-%d_%H%M}.db")
        path, _ = QFileDialog.getSaveFileName(self, "Back up database", default, "Database backup (*.db)")
        if not path:
            return
        try:
            info = self.db.backup(self.admin, path)
        except (AuthError, ValidationError, OSError) as exc:
            QMessageBox.warning(self, APP_TITLE, f"Backup failed: {exc}")
            return
        QMessageBox.information(self, "Backup saved",
                                f"Saved {info['size_kb']} KB to:\n{path}\n\n{info['users']} accounts, {info['patients']} patients, "
                                f"{info['sessions']} sessions.\n\nThe file contains patient records: keep it somewhere safe.")

    def restore(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose a backup to restore", dbm.BACKUP_DIR,
                                              "Database backup (*.db)")
        if not path:
            return
        try:
            info = dbm.inspect_backup(path)
        except ValidationError as exc:
            QMessageBox.warning(self, APP_TITLE, str(exc))
            return
        text = (f"Restore <b>{os.path.basename(path)}</b>?<br><br>It contains {info['users']} accounts, "
                f"{info['patients']} patients and {info['sessions']} sessions (last activity {info['last_activity'] or '–'})."
                "<br><br>All current data will be <b>replaced</b>. A copy of the current data is saved first, so you "
                "can undo this. Everyone will be signed out.")
        if QMessageBox.question(self, "Restore backup", text) != QMessageBox.StandardButton.Yes:
            return
        try:
            info = self.db.restore(self.admin, path)
        except (AuthError, ValidationError, OSError) as exc:
            QMessageBox.warning(self, APP_TITLE, f"Restore failed: {exc}")
            return
        QMessageBox.information(self, "Database restored",
                                "Backup restored. Your previous data was saved as:\n"
                                f"{info['safety_copy']}\n\nPlease sign in again.")
        self.database_restored.emit()

    def refresh(self) -> None:
        users = self.db.auth.list_users()
        now = dbm.now()
        waiting = sum(1 for u in users if not u.is_approved)
        self.pending.setText(f"⏳ {waiting} account(s) waiting for verification" if waiting else "")
        self.table.setRowCount(len(users))
        for r, u in enumerate(users):
            if not u.is_active:
                status, color = "Deactivated", MUTED
            elif not u.is_approved:
                status, color = "Waiting for verification", WARN
            elif u.locked_until and u.locked_until > now:
                status, color = f"Locked until {u.locked_until:%H:%M}", BAD
            elif u.must_change_password:
                status, color = "Must change password", WARN
            else:
                status, color = "Active", GOOD
            set_row(self.table, r, [u.full_name, u.username, u.email, u.role_name, status,
                                    fmt_dt(u.last_login_at), fmt_dt(u.created_at, False)], data=u.id, colors={4: color})

    def _run(self, fn, *args, done: str = ""):
        uid = selected_data(self.table)
        if not uid:
            QMessageBox.information(self, APP_TITLE, "Select an account first.")
            return None
        try:
            result = fn(self.admin, uid, *args)
        except (AuthError, ValidationError) as exc:
            QMessageBox.warning(self, APP_TITLE, str(exc))
            return None
        self.refresh()
        self.users_changed.emit()
        if done:
            self.window().statusBar().showMessage(done, 4000)
        return result if result is not None else True

    def approve(self) -> None:
        self._run(self.db.auth.approve, done="Account verified")

    def set_role(self) -> None:
        self._run(self.db.auth.set_role, self.role_combo.currentData(), done="Role changed")

    def unlock(self) -> None:
        self._run(self.db.auth.unlock, done="Account unlocked")

    def toggle_active(self) -> None:
        uid = selected_data(self.table)
        user = self.db.auth.get(uid) if uid else None
        if user:
            self._run(self.db.auth.set_active, not user.is_active,
                      done="Account activated" if not user.is_active else "Account deactivated")

    def reset_password(self) -> None:
        temp = self._run(self.db.auth.admin_reset_password)
        if isinstance(temp, str):
            box = QMessageBox(self)
            box.setWindowTitle("Temporary password")
            box.setText(f"Temporary password:<br><br><span style='font-size:18pt; font-family:Consolas'>{temp}</span>"
                        "<br><br>Give it to the user in person. They must choose a new password when they sign in.")
            box.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            box.exec()


class AuditPage(QWidget):
    def __init__(self, db: dbm.Database, user: dbm.User):
        super().__init__()
        self.db, self.user = db, user
        lay = QVBoxLayout(self)
        lay.addWidget(label("Audit log", "h1"))
        lay.addWidget(label("Every sign-in, change, export and deletion, newest first. It can't be edited from the app.",
                            "statlabel", wrap=True))
        top = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("🔍 Filter by user, action or detail")
        self.search.textChanged.connect(self.refresh)
        top.addWidget(self.search, 1)
        top.addWidget(button("🔄 Refresh", self.refresh))
        top.addWidget(button("⤓ Export CSV", self.export))
        lay.addLayout(top)
        self.table = make_table(["Time", "User", "Action", "Record", "Detail"], 4)
        lay.addWidget(self.table, 1)
        self.refresh()

    def refresh(self) -> None:
        rows = self.db.list_audit(self.search.text(), 1000)
        self.table.setRowCount(len(rows))
        colors = {"LOGIN_FAILED": BAD, "PATIENT_DELETE": BAD, "RECOVERY_FAILED": BAD, "DEACTIVATE_USER": WARN,
                  "AUTO_LOGOUT": WARN, "PATIENT_EXPORT": ACCENT, "REPORT_PDF": ACCENT}
        for r, a in enumerate(rows):
            rec = f"{a.entity} #{a.entity_id}" if a.entity and a.entity_id else a.entity
            set_row(self.table, r, [a.at.strftime("%Y-%m-%d %H:%M:%S"), a.username or "–", a.action, rec, a.detail],
                    colors={2: colors.get(a.action, "#e8e8f0")})

    def export(self) -> None:
        os.makedirs(REPORT_DIR, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, "Export audit log",
                                              os.path.join(REPORT_DIR, f"audit_log_{date.today():%Y%m%d}.csv"), "CSV (*.csv)")
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["time", "user", "action", "entity", "entity_id", "detail"])
            for a in self.db.list_audit(self.search.text(), 100000):
                w.writerow([a.at.strftime("%Y-%m-%d %H:%M:%S"), a.username, a.action, a.entity, a.entity_id or "", a.detail])
        self.window().statusBar().showMessage(f"Audit log exported: {path}", 5000)
