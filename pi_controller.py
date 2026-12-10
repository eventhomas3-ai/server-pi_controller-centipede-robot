"""Raspberry Pi hardware controller for the Centipede Robot.

Supports three modes via `HARDWARE_MODE` environment variable:
  - "mock"   : Returns simulated telemetry and logs commands (safe for PC testing).
  - "serial" : Communicates with an Arduino/ESP32 segment hub over USB/UART.
  - "gpio"   : Direct Raspberry Pi GPIO motor/servo & sensor hooks.
"""

from __future__ import annotations

import json
import logging
import os
import random
import threading
from typing import Any

logger = logging.getLogger(__name__)

try:
    import serial  # type: ignore
except ImportError:
    serial = None

try:
    import RPi.GPIO as GPIO  # type: ignore
except ImportError:
    GPIO = None

VALID_COMMANDS = {"forward", "backward", "left", "right", "stop"}

# Example BCM GPIO pin mapping (customize to match your motor driver & sensors)
DEFAULT_GPIO_PINS = {
    "motor_left_fwd": 17,
    "motor_left_bwd": 27,
    "motor_right_fwd": 22,
    "motor_right_bwd": 23,
    "ultrasonic_trig": 24,
    "ultrasonic_echo": 25,
    "dht_pin": 4,
}


class PiController:
    """Manages robot movement commands and multi-segment sensor telemetry."""

    def __init__(
        self,
        mode: str | None = None,
        serial_port: str | None = None,
        serial_baud: int | None = None,
    ) -> None:
        self.mode = (mode or os.getenv("HARDWARE_MODE", "mock")).strip().lower()
        self.serial_port = serial_port or os.getenv("SERIAL_PORT", "/dev/ttyUSB0")
        self.serial_baud = serial_baud or int(os.getenv("SERIAL_BAUD", "115200"))

        self._lock = threading.Lock()
        self._current_command = "stop"
        self._serial_conn = None
        self._last_sensors: dict[str, dict[str, Any]] = {
            "seg2": {"gas_mq135": "-", "gas_mq2": "-"},
            "seg3": {"temp": "-", "hum": "-"},
            "seg4": {"distance": "-"},
        }

        self._init_hardware()

    def _init_hardware(self) -> None:
        if self.mode == "serial":
            if serial is None:
                logger.warning("pyserial not installed; falling back to mock behavior.")
                self.mode = "mock"
                return
            try:
                self._serial_conn = serial.Serial(
                    self.serial_port, self.serial_baud, timeout=1
                )
                logger.info(
                    "Connected to serial controller on %s @ %d",
                    self.serial_port,
                    self.serial_baud,
                )
            except Exception as exc:
                logger.warning("Serial open failed (%s); falling back to mock.", exc)
                self.mode = "mock"

        elif self.mode == "gpio":
            if GPIO is None:
                logger.warning("RPi.GPIO not available; falling back to mock.")
                self.mode = "mock"
                return
            GPIO.setmode(GPIO.BCM)
            for key in (
                "motor_left_fwd",
                "motor_left_bwd",
                "motor_right_fwd",
                "motor_right_bwd",
                "ultrasonic_trig",
            ):
                GPIO.setup(DEFAULT_GPIO_PINS[key], GPIO.OUT)
                GPIO.output(DEFAULT_GPIO_PINS[key], GPIO.LOW)
            GPIO.setup(DEFAULT_GPIO_PINS["ultrasonic_echo"], GPIO.IN)
            logger.info("Initialized Raspberry Pi GPIO pins (BCM).")

    @property
    def current_command(self) -> str:
        with self._lock:
            return self._current_command

    def send_command(self, command: str) -> str:
        """Apply a validated movement command ('forward', 'backward', 'left', 'right', 'stop')."""
        cmd = command.strip().lower()
        if cmd not in VALID_COMMANDS:
            raise ValueError(f"Unsupported command '{command}'")

        with self._lock:
            self._current_command = cmd
            if self.mode == "serial" and self._serial_conn is not None:
                self._serial_conn.write(f"CMD:{cmd}\n".encode("utf-8"))
            elif self.mode == "gpio" and GPIO is not None:
                self._apply_gpio_motion(cmd)
            else:
                logger.info("[MOCK] Applied movement command: %s", cmd)

        return cmd

    def _apply_gpio_motion(self, cmd: str) -> None:
        """Drive L298N / H-bridge pins (customize for PCA9685 centipede leg servos)."""
        pin_states = {
            "forward": (1, 0, 1, 0),
            "backward": (0, 1, 0, 1),
            "left": (0, 1, 1, 0),
            "right": (1, 0, 0, 1),
            "stop": (0, 0, 0, 0),
        }
        lf, lb, rf, rb = pin_states[cmd]
        GPIO.output(DEFAULT_GPIO_PINS["motor_left_fwd"], lf)
        GPIO.output(DEFAULT_GPIO_PINS["motor_left_bwd"], lb)
        GPIO.output(DEFAULT_GPIO_PINS["motor_right_fwd"], rf)
        GPIO.output(DEFAULT_GPIO_PINS["motor_right_bwd"], rb)

    def read_sensors(self) -> dict[str, dict[str, Any]]:
        """Read telemetry matching the Flutter app's seg2/seg3/seg4 JSON schema."""
        if self.mode == "serial" and self._serial_conn is not None:
            return self._read_serial_sensors()
        if self.mode == "gpio":
            return self._read_gpio_sensors()
        return self._read_mock_sensors()

    def _read_mock_sensors(self) -> dict[str, dict[str, Any]]:
        data = {
            "seg2": {
                "gas_mq135": round(random.uniform(20.0, 45.0), 1),
                "gas_mq2": round(random.uniform(15.0, 35.0), 1),
            },
            "seg3": {
                "temp": round(random.uniform(23.0, 29.0), 1),
                "hum": round(random.uniform(40.0, 65.0), 1),
            },
            "seg4": {
                "distance": round(random.uniform(25.0, 80.0), 1),
            },
        }
        with self._lock:
            self._last_sensors = data
        return data

    def _read_serial_sensors(self) -> dict[str, dict[str, Any]]:
        """Request/parse a JSON telemetry line from Arduino/ESP32."""
        with self._lock:
            try:
                self._serial_conn.write(b"GET_SENSORS\n")
                raw = self._serial_conn.readline().decode("utf-8", errors="ignore").strip()
                if raw:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        self._last_sensors.update(parsed)
            except Exception as exc:
                logger.warning("Serial sensor read failed: %s", exc)
            return self._last_sensors

    def _read_gpio_sensors(self) -> dict[str, dict[str, Any]]:
        """Hook for direct Pi GPIO sensors (MCP3008 MQ-135/MQ-2, DHT11/22, HC-SR04).

        Replace placeholder values below with your concrete sensor library calls.
        """
        # TODO: Wire MCP3008 (ADC) for seg2 gas_mq135/gas_mq2,
        #       adafruit_dht for seg3 temp/hum, and HC-SR04 pulse timing for seg4 distance.
        return self._read_mock_sensors()

    def cleanup(self) -> None:
        """Stop motors and release hardware resources safely."""
        try:
            self.send_command("stop")
        except Exception:
            pass
        if self._serial_conn is not None:
            try:
                self._serial_conn.close()
            except Exception:
                pass
        if self.mode == "gpio" and GPIO is not None:
            GPIO.cleanup()
