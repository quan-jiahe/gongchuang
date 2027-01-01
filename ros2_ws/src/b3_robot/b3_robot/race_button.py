"""Debounce the four active-low F407 buttons for a single race.

Pass fresh samples as a *pressed* mask, with SW1 through SW4 in bits 0..3.
The firmware still handles SW1 immediately, independent of this code.
"""

import math


SW1, SW2, SW3, SW4 = 1, 2, 4, 8


class RaceButton:
    """SW1 back/stop, SW3 change team, SW4 confirm then start."""

    DEBOUNCE_S = 0.04
    MAX_GAP_S = 0.35

    def __init__(self):
        self.team = 'red'
        self.confirm = False
        self.running = False
        self.stopped = False
        self._last = None
        self._raw = None
        # None = wait for full release, 0 = ready, nonzero = pending single key.
        self._pending = None

    def update(self, now_s, mask):
        """Return 'red', 'blue', 'start', 'stop' or None. Time is monotonic seconds.

        Pass None as the mask on a lost sample. Releasing a stopped race never
        starts it again. Create a new instance for a new race.
        """
        if self.stopped:
            return None
        valid = (type(mask) is int and 0 <= mask <= 0xF
                 and type(now_s) in (int, float) and math.isfinite(now_s))
        gap = valid and self._last is not None and not (
            0 < now_s - self._last <= self.MAX_GAP_S)
        self._last = now_s if valid else None
        if self.running:
            if not valid or gap or mask & SW1:
                self.running = False
                self.stopped = True
                return 'stop'
            return None
        if not valid or gap:
            self.confirm = False
            self._pending = self._raw = None
            return None

        if self._raw != mask:
            self._raw = mask
            self._since = now_s
        stable = now_s - self._since >= self.DEBOUNCE_S
        if mask == 0:
            if stable:
                self._pending = 0
            return None
        if mask not in (SW1, SW3, SW4) or self._pending not in (0, mask):
            # SW2, simultaneous presses, direct key changes, or a held key.
            self._pending = None
            return None
        if not stable:
            self._pending = mask
            return None

        self._pending = None
        if mask == SW1:
            if not self.confirm:
                self.team='red'
            self.confirm=False
            return 'back'
        if mask == SW3:
            self.team='blue' if self.team=='red' else 'red'
            self.confirm=False
            return self.team
        if not self.confirm:
            self.confirm=True
            return 'confirm'
        self.running=True
        return 'start'

    def page(self):
        return (7 if self.running else 5 if self.confirm else 3)+int(self.team=='blue')


def panel(board,page,mode,pwm):
    sig,mask,shown,value=board.frame(0x1d,0,page,mode,pwm)
    if sig!=0xb305 or mask>15 or shown!=page or value!=pwm:
        raise RuntimeError('MENU mismatch: flash F407 2.3.7')
    return mask
