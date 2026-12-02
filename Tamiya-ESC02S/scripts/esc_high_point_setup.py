"""Guided High Point Setup for a Tamiya TBLE-02S ESC, with the Jetson as the transmitter (staff only).

Run on the Jetson, with the MOTOR UNPLUGGED from the ESC and the wheels off the ground:
    ~/jr/bin/python esc_high_point_setup.py
    ~/jr/bin/python esc_high_point_setup.py --dry-run     # practice: prints the pulses, sends nothing

It teaches the ESC the standard RC range on PCA9685 ch1: stop 1500 us, full throttle 2000 us,
full brake 1000 us. You press the ESC's set button; the script sends the matching pulse and asks
you to confirm the LED before each next step. Answering "n" or pressing Ctrl+C cuts the ESC
signal (no pulses) so nothing can run. At the end the signal is left at stop (1500 us).
"""
import argparse
import fcntl
import os
import sys
import time

I2C_BUS, PCA_ADDR, ESC_CHANNEL = 7, 0x40, 1


class EscChannel:
    def __init__(self, dry_run):
        self.dry_run = dry_run
        if dry_run:
            return
        self.fd = os.open(f"/dev/i2c-{I2C_BUS}", os.O_RDWR)
        fcntl.ioctl(self.fd, 0x0703, PCA_ADDR)
        if self._read(0x00) & 0x10:
            sys.exit("The PCA9685 is asleep. Run  ~/jr/bin/python ~/JetRacer-JetPack7/scripts/manual_control_test.py center  "
                     "once (ESC off), then start this script again.")
        self.period_us = 1e6 / (25e6 / 4096 / (self._read(0xFE) + 1))
        self.base = 0x06 + 4 * ESC_CHANNEL

    def _read(self, reg):
        os.write(self.fd, bytes([reg]))
        return os.read(self.fd, 1)[0]

    def pulse(self, us):
        if self.dry_run:
            print(f"   [dry run] ESC channel -> {us} us")
            return
        counts = round(us / self.period_us * 4096)
        os.write(self.fd, bytes([self.base, 0, 0, counts & 0xFF, counts >> 8]))
        off = self._read(self.base + 2) | (self._read(self.base + 3) & 0x0F) << 8
        print(f"   Jetson now sends {off / 4096 * self.period_us:.0f} us to the ESC")

    def off(self):
        if self.dry_run:
            print("   [dry run] ESC channel -> no signal")
            return
        os.write(self.fd, bytes([self.base, 0, 0, 0x00, 0x10]))
        print("   ESC signal cut (no pulses).")


def ask(question):
    while True:
        answer = input(f"\n>> {question} [y/n] ").strip().lower()
        if answer in ("y", "yes", "n", "no"):
            return answer.startswith("y")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="print the pulses instead of sending them")
    esc = EscChannel(parser.parse_args().dry_run)

    print(__doc__.split("\n\n")[0])
    try:
        print("\nSTEP 0  Preparation")
        print("   - ESC switched OFF")
        print("   - Motor UNPLUGGED from the ESC (the ESC is sent full throttle during setup)")
        print("   - Battery charged (a low battery makes the ESC blink red and refuse setup)")
        print("   - ESC lead on servo driver channel 1, signal wire on the PWM row")
        if not ask("All four done?"):
            print("Nothing sent. Start again when ready.")
            return

        while True:
            print("\nSTEP 1  Enter High Point Setup")
            esc.pulse(1500)
            print("   1. Switch the ESC ON. Do NOT touch the set button yet.")
            print("   2. Wait about 3 s for any start-up blinking to finish.")
            print("   3. NOW press and HOLD set. The LED goes red -> green -> orange -> red.")
            print("   4. Release on that last red.")
            print("   (Holding set WHILE switching on opens other menus: reverse, low-voltage protection, motor type.)")
            if ask("Is the LED single-flashing RED?"):
                break
            print("   Switch the ESC OFF without pressing set, then try step 1 again.")
            if not ask("Try step 1 again?"):
                esc.off()
                return

        print("\nSTEP 2  Full throttle")
        esc.pulse(2000)
        time.sleep(0.5)
        print("   Press set ONCE.")
        if not ask("Is the LED double-flashing?"):
            esc.off()
            print("   Switch the ESC OFF (nothing is saved) and run this script again.")
            return

        print("\nSTEP 3  Full brake")
        esc.pulse(1000)
        time.sleep(0.5)
        print("   Press set ONCE.")
        if not ask("Did the LED go OFF?"):
            esc.off()
            print("   Switch the ESC OFF (nothing is saved) and run this script again.")
            return

        print("\nSTEP 4  Saved. Back to stop.")
        esc.pulse(1500)
        print("   1. Switch the ESC OFF, plug the motor back in, keep the wheels off the ground.")
        print("   2. Switch the ESC ON: a few green flashes (its settings), then the LED stays OFF and the wheels stay still.")
        print("   3. Test:  ~/jr/bin/python ~/JetRacer-JetPack7/scripts/manual_control_test.py throttle")
        print("      Wheels: still for 3 s, then forward at 0.2/0.3, then stop.")
        print("   If the car drives at stop: switch the ESC off and run  esc_pulse.py off.")
    except (KeyboardInterrupt, EOFError):
        print()
        esc.off()
        print("Stopped. Switch the ESC OFF; nothing is saved unless the LED went off in step 3.")


if __name__ == "__main__":
    main()
