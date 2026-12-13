"""Start ULTRON's interactive terminal."""

from interface.terminal import build_application


def main() -> None:
    session = build_application()
    try:
        session.run()
    finally:
        close = getattr(session, "close", None)
        if callable(close):
            close()


if __name__ == "__main__":
    main()
