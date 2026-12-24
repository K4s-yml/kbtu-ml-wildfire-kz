"""Интерфейс как компонент Streamlit: статическая папка firemap, без React и сборки."""
from pathlib import Path

import streamlit.components.v1 as components

_firemap = components.declare_component("firemap", path=str(Path(__file__).parent / "firemap"))


def firemap(data: dict, key: str = "firemap"):
    """Рисует всё: карту, панели, ленту. Запрос пользователя лежит в st.session_state[key]:
    {"mode": "hist" | "live", "date": "2024-08-15", "point": [lat, lon] | None, "fly": bool, "ts": ms}
    """
    return _firemap(data=data, key=key, default=None)
