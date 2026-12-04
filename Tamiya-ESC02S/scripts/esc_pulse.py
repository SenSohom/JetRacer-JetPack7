"""Hold the ESC channel (PCA9685 ch1) at a fixed pulse width, or cut its signal.

Staff tool for the Tamiya TBLE-02S calibration. Run on the Jetson:
    ~/jr/bin/python esc_pulse.py 1500    # stop (neutral)
    ~/jr/bin/python esc_pulse.py 2000    # full throttle
    ~/jr/bin/python esc_pulse.py 1000    # full brake
    ~/jr/bin/python esc_pulse.py off     # no pulses at all: the ESC stops (emergency stop)

The PCA9685 keeps sending the pulse after this script exits. It talks to the chip directly
(I2C bus 7, address 0x40), so it works without Blinka and doesn't touch the steering channel.
"""
import fcntl
import os
import sys

I2C_BUS, PCA_ADDR, ESC_CHANNEL = 7, 0x40, 1
I2C_SLAVE = 0x0703

if len(sys.argv) != 2:
    sys.exit(__doc__)

fd = os.open(f"/dev/i2c-{I2C_BUS}", os.O_RDWR)
fcntl.ioctl(fd, I2C_SLAVE, PCA_ADDR)


def read(reg):
    os.write(fd, bytes([reg]))
    return os.read(fd, 1)[0]


mode1 = read(0x00)
if mode1 & 0x10:
    sys.exit("The PCA9685 is asleep (nothing has started it since boot). Run manual_control_test.py center once first.")
period_us = 1e6 / (25e6 / 4096 / (read(0xFE) + 1))
base = 0x06 + 4 * ESC_CHANNEL

if sys.argv[1] == "off":
    os.write(fd, bytes([base, 0, 0, 0x00, 0x10]))           # FULL_OFF bit: no pulses
else:
    us = float(sys.argv[1])
    if not 1000 <= us <= 2000:
        sys.exit("Pulse must be between 1000 and 2000 microseconds.")
    counts = round(us / period_us * 4096)
    os.write(fd, bytes([base, 0, 0, counts & 0xFF, counts >> 8]))

hi = read(base + 3)
off = read(base + 2) | (hi & 0x0F) << 8
print("ESC channel now:", "no signal" if hi & 0x10 else f"{off / 4096 * period_us:.0f} us")
