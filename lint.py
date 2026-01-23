import subprocess
import sys


def main() -> None:
    result = subprocess.run(
        ["python", "-m", "flake8", "."],
        check=False,
    )
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
