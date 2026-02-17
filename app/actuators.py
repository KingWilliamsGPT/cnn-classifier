"""
app.actuators — Hardware actuator interface (optional).

Provides an abstract ``ActuatorController`` and a stub ``ServoController``
for sorting mechanisms (conveyor-belt diverters, robotic arms, servo gates).

This module is **not** wired into the pipeline by default.  To activate it:
  1. Implement ``sort()`` in a concrete subclass.
  2. Instantiate it in ``pipeline.py`` after each detection.

Example (Raspberry Pi with ``RPi.GPIO``)::

    class GPIOServoController(ActuatorController):
        def __init__(self, pin_organic=17, pin_recyclable=18):
            import RPi.GPIO as GPIO
            GPIO.setmode(GPIO.BCM)
            for pin in (pin_organic, pin_recyclable):
                GPIO.setup(pin, GPIO.OUT)
            self.pins = {"Organic": pin_organic, "Recyclable": pin_recyclable}
            self.pwms = {
                label: GPIO.PWM(pin, 50) for label, pin in self.pins.items()
            }
            for pwm in self.pwms.values():
                pwm.start(0)

        def sort(self, label: str) -> None:
            pwm = self.pwms.get(label)
            if pwm:
                pwm.ChangeDutyCycle(7.5)   # move to "open" position
                time.sleep(0.5)
                pwm.ChangeDutyCycle(2.5)   # return to neutral
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod

logger = logging.getLogger("waste_sorter.actuators")


class ActuatorController(ABC):
    """Abstract interface for a physical sorting actuator."""

    @abstractmethod
    def sort(self, label: str) -> None:
        """
        Trigger the sorting mechanism for the given waste class.

        Parameters
        ----------
        label : ``"Organic"`` or ``"Recyclable"`` (or any future class).
        """
        ...


class ServoController(ActuatorController):
    """
    Stub implementation — logs the action instead of driving hardware.

    Replace the body of ``sort()`` with your actual GPIO / serial logic.
    """

    def sort(self, label: str) -> None:
        logger.info("[STUB] Actuator → sort '%s'", label)
        # TODO: Replace with real hardware control
        #   e.g. serial.write(b"SORT:Organic\n")
        time.sleep(0.05)  # simulate actuator latency
