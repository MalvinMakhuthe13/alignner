"""
Looks after the computer while Brush trains.

Brush uses all the graphics power it can get. Three things keep that from hurting the PC:

  * Brush runs at a lower priority, so the mouse, the browser and other programs go first.
  * The graphics card's temperature is watched. Above a limit Brush is paused (nothing is lost, it stands
    still where it is) and it carries on by itself once the card has cooled.
  * The number of splats has a ceiling that fits the card's memory, so a long run can't fill it.

Temperature and memory are read with nvidia-smi, which comes with NVIDIA's driver. On other cards they can't
be read from here: Brush still runs at low priority and can still be paused by hand, and the page says so.
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Callable, List, Optional

IS_WIN = os.name == "nt"
HOT = 85                    # °C: pause above this …
COOLER = 10                 # … and carry on once this much cooler
LOOK_EVERY = 5.0            # seconds between readings
NO_WINDOW, BELOW_NORMAL = 0x08000000, 0x00004000


@dataclass
class Card:
    temp: float             # °C
    used: float             # memory in use, GB
    total: float            # memory, GB
    name: str = ""


def read_card(timeout: float = 5.0) -> Optional[Card]:
    """The NVIDIA card's temperature and memory now (the hottest one if there are several), or None."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        r = subprocess.run([exe, "--query-gpu=temperature.gpu,memory.used,memory.total,name",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=timeout,
                           stdin=subprocess.DEVNULL, **({"creationflags": NO_WINDOW} if IS_WIN else {}))
    except (OSError, subprocess.SubprocessError):
        return None
    cards = []
    for line in r.stdout.splitlines():
        v = [x.strip() for x in line.split(",", 3)]
        try:
            cards.append(Card(float(v[0]), float(v[1]) / 1024, float(v[2]) / 1024, v[3] if len(v) > 3 else ""))
        except (ValueError, IndexError):
            continue                                # "[N/A]" on cards that don't tell
    return max(cards, key=lambda c: c.temp) if cards else None


def splat_ceiling(card: Optional[Card]) -> Optional[int]:
    """The most splats to allow on this card: half a million for each free GB after 1.5 GB for photos and drawing.

    A splat being trained takes about 1 KB (59 numbers, each kept four times over) and drawing it needs about as
    much again. None when the card's memory can't be read."""
    if card is None or card.total <= 0:
        return None
    free = max(0.0, card.total - card.used - 1.5)
    return int(min(10_000_000, max(300_000, free * 500_000)) // 50_000 * 50_000)


def start_kwargs(low: bool = True) -> dict:
    """What to add to Popen so the program starts without a window and behind everything else (Windows)."""
    return {"creationflags": NO_WINDOW | (BELOW_NORMAL if low else 0)} if IS_WIN else {}


def step_back(pid: int) -> None:
    """Lower a running program's priority (Mac and Linux; Windows does it at the start)."""
    if not IS_WIN:
        try:
            os.setpriority(os.PRIO_PROCESS, pid, 10)
        except OSError:
            pass


def _freeze(proc: "subprocess.Popen", on: bool) -> bool:
    """Hold a program still, or let it go on. False if the system wouldn't."""
    try:
        if proc.poll() is not None:
            return False
        if IS_WIN:
            import ctypes
            nt, h = ctypes.WinDLL("ntdll"), ctypes.c_void_p(int(proc._handle))   # noqa: SLF001 — Popen's own handle
            return (nt.NtSuspendProcess if on else nt.NtResumeProcess)(h) == 0
        os.kill(proc.pid, signal.SIGSTOP if on else signal.SIGCONT)
        return True
    except (OSError, AttributeError):
        return False


class Guard:
    """Watches one running Brush. Call check() often; it never waits for a reading.

    hot: pause above this temperature (None: never because of heat). asked: returns True while the person wants
    it paused. `why` says in plain words why it stands still, or is empty."""

    def __init__(self, proc: "subprocess.Popen", hot: Optional[float] = HOT,
                 asked: Optional[Callable[[], bool]] = None, read: Optional[Callable[[], Optional[Card]]] = None,
                 every: Optional[float] = None):
        self.proc, self.hot, self.asked, self.read = proc, hot, asked or (lambda: False), read or read_card
        self.every = LOOK_EVERY if every is None else every
        self.card: Optional[Card] = None
        self.top = 0.0                              # hottest seen
        self.paused, self.why, self.cooling = False, "", False
        self.pauses, self._since, self._rest = 0, 0.0, 0.0
        self._end = threading.Event()
        threading.Thread(target=self._watch, name="card-watch", daemon=True).start()

    def _watch(self) -> None:
        while not self._end.is_set():
            c = self.read()
            if c is None and self.card is None:
                return                              # no NVIDIA card, or it doesn't tell
            self.card = c
            if c:
                self.top = max(self.top, c.temp)
            self._end.wait(self.every)

    def check(self) -> bool:
        """Pause or carry on as needed. True while Brush stands still."""
        c = self.card
        if self.hot is not None and c is not None:
            if c.temp > self.hot:
                self.cooling = True
            elif c.temp <= self.hot - COOLER:
                self.cooling = False
        elif c is None:
            self.cooling = False                    # lost the reading: don't stay paused for ever
        by_hand = bool(self.asked())
        want = by_hand or self.cooling
        if want != self.paused and _freeze(self.proc, want):
            now = time.time()
            if want:
                self._since, self.pauses = now, self.pauses + 1
            else:
                self._rest += now - self._since
            self.paused = want
        self.why = "" if not self.paused else ("Paused by you" if by_hand else
                                              f"Letting the graphics card cool down ({c.temp:.0f} °C)" if c else "Paused")
        return self.paused

    @property
    def rested(self) -> float:
        """Seconds it has stood still so far."""
        return self._rest + (time.time() - self._since if self.paused else 0.0)

    def end(self) -> None:
        """Stop watching, and let Brush go on if it stood still (a paused program can't be asked to close)."""
        self._end.set()
        if self.paused:
            _freeze(self.proc, False)
            self._rest, self.paused, self.why = self.rested, False, ""


def about(card: Optional[Card], hot: Optional[float] = HOT, plan: Optional[dict] = None) -> List[str]:
    """What is being looked after, in short lines for the page. plan: the fitted settings (hw_tier.plan)."""
    if plan is not None:
        lines = about(card, hot)
        if not plan.get("low_priority", True):
            lines[0] = ("Brush runs at normal priority, and other heavy Alignner steps wait while it trains, "
                        "because this computer has few processor threads.")
        if card is not None and not plan.get("use_card_ceiling"):
            lines.pop()
        if card is None or not plan.get("use_card_ceiling"):
            lines.append(f"At most {plan['max_splats']:,} splats, to fit this computer.")
        if plan.get("critical_ram_gb"):
            lines.append(f"If free memory stays under {plan['critical_ram_gb']:g} GB, Brush is stopped.")
        lines.append("If Brush runs out of memory, loses the graphics or hangs, Alignner tries again with lighter "
                     "settings and keeps the last save.")
        return lines
    if card is None:
        return ["Brush runs behind your other programs.",
                "This card's temperature can't be read from here (that works on NVIDIA cards), so use Pause if it gets hot."]
    top = splat_ceiling(card)
    return ["Brush runs behind your other programs.",
            f"{card.name or 'Graphics card'}: {card.temp:.0f} °C now, {card.used:.1f} of {card.total:.0f} GB used."
            + (f" Pauses above {hot:.0f} °C and carries on by itself." if hot else ""),
            f"At most {top:,} splats, to fit its memory."]
