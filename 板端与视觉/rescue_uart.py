"""B3 wire protocol shared by the vision process and the STM32 test tools."""

from dataclasses import dataclass
from enum import IntEnum
from struct import Struct


class Mode(IntEnum):
    FIRST_GREEN = 1
    SEARCH = 2
    DELIVERY = 3


class Team(IntEnum):
    RED = 1
    BLUE = 2


class Target(IntEnum):
    NONE = 0
    GREEN = 1
    BLACK = 2
    ORANGE = 3
    MATERIAL_SIDE = 4
    CASUALTY_SIDE = 5


@dataclass(frozen=True)
class Command:
    mode: Mode
    team: Team


@dataclass(frozen=True)
class Report:
    target: Target = Target.NONE
    x_error: int = 0
    y_pos: int = 0
    in_box: int = 0
    danger: bool = False


HEADER, TAIL = b"\xaa", b"\x55"
REPORT_PAYLOAD = Struct("<BBhhBB")


def encode_report(mode: Mode, report: Report) -> bytes:
    payload = REPORT_PAYLOAD.pack(
        mode, report.target, report.x_error, report.y_pos, report.in_box, report.danger
    )
    return HEADER + payload + bytes([sum(payload) & 0xFF]) + TAIL


class CommandStream:
    def __init__(self):
        self.buffer = bytearray()

    def feed(self, chunk: bytes) -> list[Command]:
        self.buffer.extend(chunk)
        commands = []
        while self.buffer:
            start = self.buffer.find(HEADER)
            if start < 0:
                self.buffer.clear()
                break
            del self.buffer[:start]
            if len(self.buffer) < 5:
                break

            _, mode, team, checksum, tail = self.buffer[:5]
            if tail == TAIL[0] and checksum == ((mode + team) & 0xFF):
                try:
                    commands.append(Command(Mode(mode), Team(team)))
                except ValueError:
                    pass
                else:
                    del self.buffer[:5]
                    continue
            del self.buffer[0]
        return commands
