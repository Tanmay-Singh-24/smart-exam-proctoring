from datetime import datetime
from pathlib import Path


class ViolationLogger:
    """Simple file logger for proctoring events."""

    def __init__(self, log_file: str = "violations.log") -> None:
        self.log_path = Path(log_file)

    def log_event(self, event: str) -> None:
        """Append an event to the log file with [HH:MM:SS] format."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        line = f"[{timestamp}] {event}\n"

        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line)

    def clear_log(self) -> None:
        """Clear existing log content."""
        self.log_path.write_text("", encoding="utf-8")


if __name__ == "__main__":
    logger = ViolationLogger()
    logger.log_event("Logger initialized")
    print(f"Logged test event to: {logger.log_path}")
