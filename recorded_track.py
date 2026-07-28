# -*- coding: utf-8 -*-
"""Decode recorded IRadarV51 V5 track packages into echo samples.

The ``mTrackRawDataSaveV5._trackData`` column stores a
``RadarTrackPackageWithHeader``.  Each track point contains a nested
``SignalProcPointPackage`` whose points carry the PC and MTD echo arrays used
by the echo classifier.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass


UNIVERSAL_HEADER_SIZE = 56
UNIVERSAL_FRAME_HEAD = 0xCCAFCCAF
TRACK_PACKAGE_HEAD = 0xF4F44F4F
TRACK_PACKAGE_TAIL = 0x4F4FF4F4
TRACK_POINT_HEAD = 0xF3F33F3F
TRACK_POINT_TAIL = 0x3F3FF3F3
SIGNAL_PACKAGE_HEAD = 0xF2F22F2F
SIGNAL_PACKAGE_TAIL = 0x2F2FF2F2
SIGNAL_POINT_HEAD = 0xF1F11F1F
SIGNAL_POINT_TAIL = 0x1F1FF1F1
DATA_VERSION_130 = 0x0103
DATA_VERSION_140 = 0x0104

_TRACK_FIXED = struct.Struct("<IIQHHHIBQQIB3d11fBH3B4fHQHIB")
_SIGNAL_FIXED = struct.Struct("<I5BHHI5Q12fH3fH15fHH2B7f")
_U16 = struct.Struct("<H")
_U32 = struct.Struct("<I")
_PAIR_U32 = struct.Struct("<II")
_DIMS = struct.Struct("<HHB")
_MAX_CONTAINER_ITEMS = 1_000_000
_MAX_FLOAT_ITEMS = 20_000_000


class RecordedTrackParseError(RuntimeError):
    """Raised when a recorded V5 track package is invalid or incomplete."""


@dataclass(frozen=True)
class RecordedEcho:
    """One signal-processing echo extracted from a recorded track package."""

    track_id: int
    track_timestamp_ms: int
    track_point_index: int
    echo_index: int
    signal_point_id: int
    signal_timestamp_ms: int
    range_m: float
    pw_us: float
    prt_us: float
    prt_nbr: int
    pc_freq_rows: int
    pc_freq_cols: int
    pc_freq_channels: int
    pc_freq_data: tuple[float, ...]
    mtd_rows: int
    mtd_cols: int
    mtd_channels: int
    mtd_data: tuple[float, ...]


class _Reader:
    def __init__(self, payload: bytes, offset: int = 0, end: int | None = None) -> None:
        self.payload = payload
        self.offset = int(offset)
        self.end = len(payload) if end is None else int(end)
        if self.offset < 0 or self.end < self.offset or self.end > len(payload):
            raise RecordedTrackParseError(
                f"invalid reader bounds: offset={self.offset}, end={self.end}, size={len(payload)}"
            )

    @property
    def remaining(self) -> int:
        return self.end - self.offset

    def unpack(self, fmt: struct.Struct, field: str) -> tuple:
        if fmt.size > self.remaining:
            raise RecordedTrackParseError(
                f"not enough bytes for {field}: need={fmt.size}, remain={self.remaining}, offset={self.offset}"
            )
        values = fmt.unpack_from(self.payload, self.offset)
        self.offset += fmt.size
        return values

    def skip(self, size: int, field: str) -> None:
        size = int(size)
        if size < 0 or size > self.remaining:
            raise RecordedTrackParseError(
                f"not enough bytes for {field}: need={size}, remain={self.remaining}, offset={self.offset}"
            )
        self.offset += size

    def floats(self, count: int, field: str) -> tuple[float, ...]:
        count = int(count)
        if count < 0 or count > _MAX_FLOAT_ITEMS:
            raise RecordedTrackParseError(f"invalid {field} float count: {count}")
        byte_count = count * 4
        if byte_count > self.remaining:
            raise RecordedTrackParseError(
                f"not enough bytes for {field}: need={byte_count}, remain={self.remaining}, offset={self.offset}"
            )
        if count == 0:
            return ()
        values = struct.unpack_from(f"<{count}f", self.payload, self.offset)
        self.offset += byte_count
        return tuple(float(value) for value in values)


def _expect(actual: int, expected: int, field: str, offset: int) -> None:
    if int(actual) != int(expected):
        raise RecordedTrackParseError(
            f"invalid {field} at offset {offset}: got={int(actual):#x}, expected={int(expected):#x}"
        )


def _array_count(row: int, col: int, channels: int, field: str) -> int:
    count = int(row) * int(col) * int(channels)
    if count < 0 or count > _MAX_FLOAT_ITEMS:
        raise RecordedTrackParseError(
            f"invalid {field} dimensions: row={row}, col={col}, channels={channels}, count={count}"
        )
    return count


def _decode_signal_point(
    reader: _Reader,
    track_id: int,
    track_timestamp_ms: int,
    track_point_index: int,
    echo_index: int,
) -> RecordedEcho:
    start = reader.offset
    values = reader.unpack(_SIGNAL_FIXED, "SignalProcPoint fixed fields")
    _expect(values[0], SIGNAL_POINT_HEAD, "SignalProcPoint header", start)

    range_array = float(values[14])
    signal_point_id = int(values[8])
    signal_timestamp_ms = int(values[11])
    pw_us = float(values[28])
    prt_us = float(values[29])
    prt_nbr = int(values[30])

    pc_rows, pc_cols, pc_channels = reader.unpack(_DIMS, "pcFreq dimensions")
    pc_count = _array_count(pc_rows, pc_cols, pc_channels, "pcFreq")
    pc_data = reader.floats(pc_count, "pcFreq data")

    pc_time_half_len, pc_time_half_width, pc_time_channels = reader.unpack(
        _DIMS, "pcTime dimensions"
    )
    pc_time_count = _array_count(
        2 * int(pc_time_half_len) + 1,
        2 * int(pc_time_half_width) + 1,
        pc_time_channels,
        "pcTime",
    )
    reader.skip(pc_time_count * 4, "pcTime data")

    mtd_rows, mtd_cols, mtd_channels = reader.unpack(_DIMS, "MTD dimensions")
    mtd_count = _array_count(mtd_rows, mtd_cols, mtd_channels, "MTD")
    mtd_data = reader.floats(mtd_count, "MTD data")

    tail_offset = reader.offset
    (tail,) = reader.unpack(_U32, "SignalProcPoint tail")
    _expect(tail, SIGNAL_POINT_TAIL, "SignalProcPoint tail", tail_offset)
    return RecordedEcho(
        track_id=int(track_id),
        track_timestamp_ms=int(track_timestamp_ms),
        track_point_index=int(track_point_index),
        echo_index=int(echo_index),
        signal_point_id=signal_point_id,
        signal_timestamp_ms=signal_timestamp_ms,
        range_m=range_array,
        pw_us=pw_us,
        prt_us=prt_us,
        prt_nbr=prt_nbr,
        pc_freq_rows=int(pc_rows),
        pc_freq_cols=int(pc_cols),
        pc_freq_channels=int(pc_channels),
        pc_freq_data=pc_data,
        mtd_rows=int(mtd_rows),
        mtd_cols=int(mtd_cols),
        mtd_channels=int(mtd_channels),
        mtd_data=mtd_data,
    )


def _decode_track_point(
    reader: _Reader,
    data_version: int,
    track_point_index: int,
) -> list[RecordedEcho]:
    start = reader.offset
    values = reader.unpack(_TRACK_FIXED, "RadarTrackPoint fixed fields")
    _expect(values[0], TRACK_POINT_HEAD, "RadarTrackPoint header", start)
    track_id = int(values[1])
    track_timestamp_ms = int(values[2])

    package_offset = reader.offset
    package_head, echo_count = reader.unpack(_PAIR_U32, "SignalProcPointPackage header")
    _expect(package_head, SIGNAL_PACKAGE_HEAD, "SignalProcPointPackage header", package_offset)
    if echo_count > _MAX_CONTAINER_ITEMS:
        raise RecordedTrackParseError(f"invalid signal point count: {echo_count}")

    echoes = [
        _decode_signal_point(
            reader,
            track_id=track_id,
            track_timestamp_ms=track_timestamp_ms,
            track_point_index=track_point_index,
            echo_index=echo_index,
        )
        for echo_index in range(int(echo_count))
    ]
    tail_offset = reader.offset
    (package_tail,) = reader.unpack(_U32, "SignalProcPointPackage tail")
    _expect(package_tail, SIGNAL_PACKAGE_TAIL, "SignalProcPointPackage tail", tail_offset)

    if data_version >= DATA_VERSION_140:
        (extension_length,) = reader.unpack(_U16, "RadarTrackPoint extension length")
        reader.skip(extension_length, "RadarTrackPoint extension")

    tail_offset = reader.offset
    (track_tail,) = reader.unpack(_U32, "RadarTrackPoint tail")
    _expect(track_tail, TRACK_POINT_TAIL, "RadarTrackPoint tail", tail_offset)
    return echoes


def decode_recorded_track_blob(payload: bytes | bytearray | memoryview) -> list[RecordedEcho]:
    """Decode one ``mTrackRawDataSaveV5._trackData`` value.

    The accepted versions match ``RadarTrackPoint::isSupportedDataVersion``:
    version 1.3 and all versions from 1.4 onward.
    """
    raw = bytes(payload)
    if len(raw) < UNIVERSAL_HEADER_SIZE + _PAIR_U32.size + _U32.size:
        raise RecordedTrackParseError(f"recorded track payload is too small: {len(raw)} bytes")

    (frame_head,) = _U32.unpack_from(raw, 0)
    _expect(frame_head, UNIVERSAL_FRAME_HEAD, "UniversalDataHeader frame head", 0)
    (data_version,) = _U16.unpack_from(raw, 6)
    if data_version != DATA_VERSION_130 and data_version < DATA_VERSION_140:
        raise RecordedTrackParseError(f"unsupported track data version: {data_version:#06x}")
    (payload_length,) = _U32.unpack_from(raw, 34)
    payload_end = UNIVERSAL_HEADER_SIZE + int(payload_length)
    if payload_end > len(raw):
        raise RecordedTrackParseError(
            f"track payload length exceeds buffer: payload={payload_length}, buffer={len(raw)}"
        )

    reader = _Reader(raw, offset=UNIVERSAL_HEADER_SIZE, end=payload_end)
    package_offset = reader.offset
    package_head, track_count = reader.unpack(_PAIR_U32, "RadarTrackPackage header")
    _expect(package_head, TRACK_PACKAGE_HEAD, "RadarTrackPackage header", package_offset)
    if track_count > _MAX_CONTAINER_ITEMS:
        raise RecordedTrackParseError(f"invalid track point count: {track_count}")

    echoes: list[RecordedEcho] = []
    for track_point_index in range(int(track_count)):
        echoes.extend(_decode_track_point(reader, int(data_version), track_point_index))

    tail_offset = reader.offset
    (package_tail,) = reader.unpack(_U32, "RadarTrackPackage tail")
    _expect(package_tail, TRACK_PACKAGE_TAIL, "RadarTrackPackage tail", tail_offset)
    if reader.remaining != 0:
        raise RecordedTrackParseError(
            f"unexpected bytes after RadarTrackPackage: remain={reader.remaining}, offset={reader.offset}"
        )
    return echoes


__all__ = [
    "RecordedEcho",
    "RecordedTrackParseError",
    "decode_recorded_track_blob",
]
