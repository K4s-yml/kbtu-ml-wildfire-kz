"""Пользователи, пароли и сессии. Только стандартная библиотека, можно перенести в свой бэкенд как есть.

Добавить человека (пароль спросит скрыто):
    python -m api.auth add eraly --name "Ералы Абуталифулы" --role "Администратор"
Список и удаление:
    python -m api.auth list
    python -m api.auth remove eraly
"""
import argparse
import base64
import getpass
import hashlib
import hmac
import json
import os
import secrets
import time
from pathlib import Path

HERE = Path(__file__).parent
USERS = Path(os.getenv("USERS_FILE", HERE / "users.json"))
SECRET_FILE = Path(os.getenv("SECRET_FILE", HERE / ".secret"))
ITERATIONS, TTL, MIN_LENGTH = 600_000, 12 * 3600, 8  # 12 часов на смену
TRIES, LOCK = 5, 60                                   # 5 ошибок подряд, минута паузы
_fails: dict[str, tuple[int, float]] = {}


class AuthError(Exception):
    def __init__(self, code: int, text: str):
        super().__init__(text)
        self.code, self.text = code, text


def _private(path: Path, text: str):
    """Пишет файл, который читает только владелец."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)


def _secret() -> bytes:
    if os.getenv("AUTH_SECRET"):
        return os.environ["AUTH_SECRET"].encode()
    if not SECRET_FILE.exists():
        _private(SECRET_FILE, secrets.token_hex(32))
    return SECRET_FILE.read_text().strip().encode()


def _users() -> dict:
    return json.loads(USERS.read_text("utf-8")) if USERS.exists() else {}


def _hash(password: str, salt: str, n: int) -> str:
    # surrogatepass: JSON может принести одиночный суррогат, это неверный пароль, а не падение
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8", "surrogatepass"), bytes.fromhex(salt), n).hex()


def _public(login: str, u: dict) -> dict:
    return {"login": login, "name": u["name"], "role": u["role"]}


def _sign(body: str) -> str:
    return hmac.new(_secret(), body.encode(), hashlib.sha256).hexdigest()


def add(login: str, password: str, name: str = "", role: str = "Дежурный"):
    if len(password) < MIN_LENGTH:
        raise ValueError(f"Пароль короче {MIN_LENGTH} символов")
    users, salt = _users(), secrets.token_hex(16)
    users[login.lower()] = {"name": name or login, "role": role, "salt": salt, "iterations": ITERATIONS, "hash": _hash(password, salt, ITERATIONS)}
    _private(USERS, json.dumps(users, ensure_ascii=False, indent=2))


def login(name: str, password: str) -> dict:
    """Возвращает {"token", "user"} или бросает AuthError."""
    name, users = name.strip().lower(), _users()
    if not users:
        raise AuthError(503, "Пользователей ещё нет. Администратору: python -m api.auth add <логин>")
    count, until = _fails.get(name, (0, 0.0))
    if until > time.time():
        raise AuthError(429, "Слишком много попыток. Подожди минуту и попробуй снова.")
    u = users.get(name)
    # для чужого логина считаем хеш вхолостую, чтобы по времени ответа нельзя было угадать, кто есть в системе
    given = _hash(password, u["salt"] if u else "00" * 16, u["iterations"] if u else ITERATIONS)
    if not u or not hmac.compare_digest(given, u["hash"]):
        count += 1
        _fails[name] = (0, time.time() + LOCK) if count >= TRIES else (count, 0.0)
        raise AuthError(401, "Неверный логин или пароль")
    _fails.pop(name, None)
    # отпечаток хеша в токене: смена пароля сразу закрывает старые сессии
    body = base64.urlsafe_b64encode(json.dumps({"sub": name, "exp": int(time.time()) + TTL, "v": u["hash"][:12]}).encode()).decode()
    return {"token": f"{body}.{_sign(body)}", "user": _public(name, u)}


def check(token: str) -> dict:
    """Пользователь по токену или AuthError 401."""
    body, _, sig = token.partition(".")
    if not sig or not hmac.compare_digest(sig.encode(), _sign(body).encode()):  # str с не-ASCII сравнивать нельзя
        raise AuthError(401, "Войди в систему")
    data = json.loads(base64.urlsafe_b64decode(body))
    u = _users().get(data["sub"])
    if data["exp"] < time.time() or not u or u["hash"][:12] != data["v"]:
        raise AuthError(401, "Сессия закончилась, войди снова")
    return _public(data["sub"], u)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Пользователи ӨРТ 72")
    s = p.add_subparsers(dest="cmd", required=True)
    a = s.add_parser("add"); a.add_argument("login"); a.add_argument("--name", default=""); a.add_argument("--role", default="Дежурный")
    r = s.add_parser("remove"); r.add_argument("login"); s.add_parser("list")
    q = p.parse_args()
    if q.cmd == "add":
        pw = getpass.getpass("Пароль: ")
        if pw != getpass.getpass("Ещё раз: "):
            raise SystemExit("Пароли не совпали")
        try:
            add(q.login, pw, q.name, q.role)
        except ValueError as e:
            raise SystemExit(str(e))
        print(f"Готово: {q.login}")
    elif q.cmd == "remove":
        users = _users(); print("Удалён" if users.pop(q.login.lower(), None) else "Такого логина нет"); _private(USERS, json.dumps(users, ensure_ascii=False, indent=2))
    else:
        for k, u in _users().items():
            print(f"{k}\t{u['name']}\t{u['role']}")
