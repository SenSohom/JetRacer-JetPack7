#!/usr/bin/env python3
"""Staff tool, runs on the PC or laptop at the other end of the car's USB cable: flashes the whole screen
black/white at random moments and tells the car each time (for `latency_test.py screen` on the car).
Esc closes it."""
import argparse
import random
import socket
import tkinter as tk

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--car", default="192.168.55.1")
ap.add_argument("--port", type=int, default=5005)
ap.add_argument("--flips", type=int, default=30)
ap.add_argument("--start", type=float, default=3, help="seconds before the first flash")
args = ap.parse_args()

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
root = tk.Tk()
root.attributes("-fullscreen", True)
root.configure(bg="black", cursor="none")
state = {"white": False, "n": 0}


def flip():
    state["white"] = not state["white"]
    state["n"] += 1
    sock.sendto(f"{state['n']} {'W' if state['white'] else 'B'}".encode(), (args.car, args.port))
    root.configure(bg="white" if state["white"] else "black")
    root.update_idletasks()
    if state["n"] >= args.flips:
        root.after(1500, root.destroy)
    else:
        root.after(int(random.uniform(700, 1200)), flip)


root.bind("<Escape>", lambda e: root.destroy())
root.after(int(1000 * args.start), flip)
root.mainloop()
