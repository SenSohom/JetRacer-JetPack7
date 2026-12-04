"""Show what the PCA9685 is sending right now (read-only).

    ~/jr/bin/python pca_status.py

Prints the PWM frequency and the pulse on channels 0 (steering), 1 (ESC) and 2.
Useful to check what the ESC is receiving, e.g. when the car does something unexpected.
"""
import fcntl
import os

fd = os.open("/dev/i2c-7", os.O_RDWR)
fcntl.ioctl(fd, 0x0703, 0x40)


def read(reg):
    os.write(fd, bytes([reg]))
    return os.read(fd, 1)[0]


mode1, prescale = read(0x00), read(0xFE)
freq = 25e6 / 4096 / (prescale + 1)
print(f"MODE1=0x{mode1:02x} ({'asleep: no outputs' if mode1 & 0x10 else 'running'}), {freq:.1f} Hz")
for ch, name in ((0, "steering"), (1, "ESC"), (2, "unused")):
    base = 0x06 + 4 * ch
    on = read(base) | (read(base + 1) & 0x0F) << 8
    hi = read(base + 3)
    off = read(base + 2) | (hi & 0x0F) << 8
    pulse = "no signal" if hi & 0x10 else f"{((off - on) % 4096) / 4096 * 1e6 / freq:.0f} us"
    print(f"ch{ch} ({name}): {pulse}")
