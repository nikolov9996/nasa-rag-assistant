import subprocess


def start_databases() -> None:
    subprocess.run(
        [
            "docker",
            "compose",
            "up",
            "-d",
            "--wait",
            "--wait-timeout",
            "60",
            "postgres",
            "qdrant",
        ],
        check=True,
    )


def main() -> None:
    start_databases()
