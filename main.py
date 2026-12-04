"""Start ULTRON's interactive terminal."""

from interface.terminal import build_application


def main() -> None:
    session = build_application()
    session.run()


if __name__ == "__main__":
    main()
