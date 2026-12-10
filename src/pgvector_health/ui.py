"""Lanzador de la interfaz: `pgvector-health-ui` corre `streamlit run app.py`."""

import sys
from pathlib import Path


def main() -> int:
    try:
        from streamlit.web import cli as streamlit_cli
    except ImportError:
        print(
            "Falta la interfaz: instalá con `uv sync --extra ui` "
            "(o pip install pgvector-health[ui])."
        )
        return 1
    app = Path(__file__).with_name("app.py")
    # Solo localhost: la interfaz maneja credenciales de la base y no tiene que
    # quedar visible para el resto de la red. Sin estadísticas de uso de Streamlit.
    sys.argv = [
        "streamlit",
        "run",
        str(app),
        "--server.address=localhost",
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
        *sys.argv[1:],
    ]
    return streamlit_cli.main()


if __name__ == "__main__":
    raise SystemExit(main())
