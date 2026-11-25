"""
Guided session-based gesture data collector over USB Serial.

Usage (planned):
    python coordinator/collect_data.py --port COM3 --user userA --session 1
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect labeled 6-axis IMU gesture sessions.")
    parser.add_argument("--port", required=True, help="Serial port (e.g., COM3 or /dev/ttyACM0)")
    parser.add_argument("--baud", type=int, default=115200, help="Serial baud rate")
    parser.add_argument("--user", required=True, help="User identifier (e.g., userA)")
    parser.add_argument("--session", type=int, required=True, help="Independent session number")
    args = parser.parse_args()
    raise NotImplementedError(f"Collector skeleton ready for {args.user} session {args.session} on {args.port}.")


if __name__ == "__main__":
    main()
