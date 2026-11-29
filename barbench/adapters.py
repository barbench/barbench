"""Adapters: one per reader, all with the same contract.

An adapter takes the paths of PGM images and a symbology, and returns, for
each image, the texts the reader decoded of that symbology alone (Code 128
by default), in order, plus the wall-clock seconds the whole batch took. A
reader that is not installed, or does not read the symbology, raises
`Unavailable`, and the run skips it.

`barbench run` scores the symbologies in `RUN_SYMBOLOGIES`; `barbench time`
asks readers for a corpus's own symbology, which may be QR Code or Data
Matrix too. `FORMAT_NAMES` says what each reader calls each, and the
options below build each reader's request from it.
"""

import contextlib
import hashlib
import importlib.resources
import json
import os
import shutil
import subprocess
import sys
import time

from . import pgm


class Unavailable(Exception):
    """The reader is not installed here, or does not read the symbology
    asked for."""


def _json_lines(reader, stdout, count):
    """The results of a reader that prints one JSON line per image, in
    order: `{"codes": [{"text": ..., "bytes": ...}]}` or `{"error": ...}`."""
    lines = [json.loads(line) for line in stdout.splitlines()]
    if len(lines) != count:
        raise RuntimeError(f"{reader} printed {len(lines)} lines for {count} files")
    results = []
    for line in lines:
        if "error" in line:
            results.append({"texts": [], "error": line["error"]})
        else:
            # Bytes that are not UTF-8 stay in the results as hex, so a
            # misread of them still counts. A code with neither decoded
            # nothing, and is left out rather than stopping the run.
            texts = [
                c["text"] if c["text"] is not None else "hex:" + c["bytes"]
                for c in line["codes"]
                if c["text"] is not None or c["bytes"] is not None
            ]
            results.append({"texts": texts})
    return results


def streepjes(paths, binary=None, symbology="code128"):
    """The Streepjes reader's `streepjes` command: one process for the
    batch, with the default (fast) effort and SYMBOLOGY only."""
    binary = _streepjes_binary(binary)
    # A build without the symbology refuses it; Code 128 it always reads.
    if symbology != "code128":
        streepjes_reads(binary, symbology)
    start = time.perf_counter()
    done = subprocess.run(
        [binary, *streepjes_options(symbology), *paths],
        capture_output=True,
        text=True,
        check=False,
    )
    seconds = time.perf_counter() - start
    if done.returncode not in (0, 1):
        raise RuntimeError(f"streepjes exited {done.returncode}: {done.stderr.strip()}")
    return _json_lines("streepjes", done.stdout, len(paths)), seconds, _version(binary)


#: What each reader calls the symbologies barbench asks for. A reader
#: with no entry for one does not read it, and is skipped for it. QR Code
#: is Model 2 alone, as the corpus holds and streepjes reads: zxing-cpp's
#: `QRCode` would add Model 1, Micro QR and rMQR. EAN-13 includes UPC-A,
#: which is an EAN-13 with a leading 0: each reader is asked for its EAN-13
#: symbology alone, which reads UPC-A symbols too, as 13 digits (ZBar
#: would report them as 12 if also asked for UPC-A; zxing-cpp 3.1.1 gives
#: 13 either way). Whether a
#: streepjes build reads QR Code or EAN-13 depends on its features, which
#: `streepjes_reads` asks it.
FORMAT_NAMES = {
    "streepjes": {"code128": "code128", "qr": "qr", "datamatrix": "data_matrix", "ean13": "ean13"},
    "zxing-cpp": {"code128": "Code128", "qr": "QRCodeModel2", "datamatrix": "DataMatrix", "ean13": "EAN13"},
    "zbar": {"code128": "code128", "qr": "qrcode", "ean13": "ean13"},
    "vision": {"code128": "code128", "qr": "qr", "datamatrix": "datamatrix", "ean13": "ean13"},
}

#: The symbologies `barbench run` scores: Code 128 on any tier, and
#: EAN-13, UPC-A included, on the photo tier, whose photos list their
#: symbols (see `photos.expected_for`).
RUN_SYMBOLOGIES = ("code128", "ean13")


def format_name(reader, symbology):
    """What READER calls SYMBOLOGY; `Unavailable` if it does not read it."""
    name = FORMAT_NAMES[reader].get(symbology)
    if name is None:
        raise Unavailable(f"{reader} does not read {symbology}")
    return name


def streepjes_options(symbology="code128"):
    """streepjes's options for SYMBOLOGY alone, at the default effort; the
    paths follow."""
    return ["--formats", format_name("streepjes", symbology), "--"]


# Code 128 alone, at the default effort; the paths follow.
STREEPJES_OPTIONS = streepjes_options()


def streepjes_reads(binary, symbology):
    """Raises `Unavailable` unless the streepjes BINARY reads SYMBOLOGY. It
    refuses a format it was built without, or does not know, as a usage
    error (exit 2), which it checks before `--version` is reached."""
    name = format_name("streepjes", symbology)
    probe = subprocess.run(
        [binary, "--formats", name, "--version"], capture_output=True, text=True, check=False
    )
    if probe.returncode == 2:
        # Its first line says why; the next points to --help.
        why = (probe.stderr.strip().splitlines() or ["(no message)"])[0].removeprefix("streepjes: ")
        raise Unavailable(f"streepjes does not read {symbology}: {why}")
    if probe.returncode != 0:
        raise RuntimeError(f"streepjes --formats {name} --version exited {probe.returncode}: {probe.stderr.strip()}")


def _streepjes_binary(binary=None):
    """The streepjes command: BINARY, else STREEPJES_BIN, else on the PATH."""
    binary = binary or os.environ.get("STREEPJES_BIN") or shutil.which("streepjes")
    if not binary or not os.path.exists(binary):
        raise Unavailable("streepjes binary not found (set STREEPJES_BIN)")
    return binary


def _version(binary):
    """What a reader's command prints for --version."""
    return subprocess.run([binary, "--version"], capture_output=True, text=True).stdout.strip()


def zxing_cpp(paths, symbology="code128"):
    """zxing-cpp's Python binding, in this process, SYMBOLOGY only."""
    format_name("zxing-cpp", symbology)
    try:
        import zxingcpp
    except ImportError as e:
        raise Unavailable("zxing-cpp is not installed") from e
    import importlib.metadata

    images = [pgm.read(p) for p in paths]
    start = time.perf_counter()
    results = []
    for image in images:
        found = _zxing_read(zxingcpp, image, symbology)
        results.append({"texts": [r.text for r in found if r.valid]})
    seconds = time.perf_counter() - start
    return results, seconds, "zxing-cpp " + importlib.metadata.version("zxing-cpp")


def _zxing_read(zxingcpp, image, symbology="code128"):
    # Plain text, as streepjes reports it: GS1 data without the
    # parentheses of its application identifiers, which the default
    # (HRI) adds and which the symbol does not hold.
    formats = getattr(zxingcpp.BarcodeFormat, format_name("zxing-cpp", symbology))
    return zxingcpp.read_barcodes(image, formats=formats, text_mode=zxingcpp.TextMode.Plain)


def zbar(paths, symbology="code128"):
    """ZBar's `zbarimg`, one process per image (it stops at the first
    unreadable file), SYMBOLOGY only."""
    options = zbar_options(symbology)
    binary = _zbar_binary()
    results = []
    start = time.perf_counter()
    for path in paths:
        done = subprocess.run(
            [binary, *options, path],
            capture_output=True,
            text=True,
            check=False,
        )
        # Exit 4 means nothing was found; anything else non-zero is an error.
        if done.returncode in (0, 4):
            results.append({"texts": [t for t in done.stdout.splitlines() if t]})
        else:
            results.append({"texts": [], "error": done.stderr.strip()})
    seconds = time.perf_counter() - start
    return results, seconds, "zbar " + _version(binary)


def _zbar_binary():
    binary = shutil.which("zbarimg")
    if not binary:
        raise Unavailable("zbarimg is not installed")
    return binary


def zbar_options(symbology="code128"):
    """ZBar's options for SYMBOLOGY alone; the path follows."""
    return ["--quiet", "--raw", "-Sdisable", f"-S{format_name('zbar', symbology)}.enable"]


# ZBar's options for Code 128 alone, as `run` asks by default.
ZBAR_OPTIONS = zbar_options()


def vision_options(symbology="code128"):
    """The Vision helper's options for SYMBOLOGY alone; the paths follow."""
    return ["--symbology", format_name("vision", symbology)]


def vision(paths, binary=None, symbology="code128"):
    """Apple Vision's barcode detector (VNDetectBarcodesRequest at a pinned
    revision), through barbench/vision.swift: one process for the batch,
    SYMBOLOGY only. macOS only; the helper is built with `swiftc` the first
    time and kept (`_vision_binary`)."""
    options = vision_options(symbology)
    binary = binary or _vision_binary()
    version = _vision_version(binary)
    start = time.perf_counter()
    done = subprocess.run([binary, *options, *paths], capture_output=True, text=True, check=False)
    seconds = time.perf_counter() - start
    if done.returncode != 0:
        raise RuntimeError(f"vision exited {done.returncode}: {done.stderr.strip()}")
    return _json_lines("vision", done.stdout, len(paths)), seconds, version


def _vision_version(binary):
    """The Vision helper's version, which also says whether it can run here."""
    if not os.path.exists(binary):
        raise Unavailable(f"the Vision helper is missing: {binary}")
    # The helper refuses, with exit 3, a macOS without the pinned revision.
    probe = subprocess.run([binary, "--version"], capture_output=True, text=True, check=False)
    if probe.returncode == 3:
        raise Unavailable(probe.stderr.strip())
    if probe.returncode != 0:
        raise RuntimeError(f"vision --version exited {probe.returncode}: {probe.stderr.strip()}")
    return probe.stdout.strip()


def _vision_binary():
    """The Vision helper, built from barbench/vision.swift unless a build of
    this very source is kept already. It is kept in BARBENCH_VISION_CACHE,
    or ~/Library/Caches/barbench, under the source's digest, so a changed
    source is built anew and an old build is never run in its place."""
    if sys.platform != "darwin":
        raise Unavailable("Apple Vision runs only on macOS")
    source = importlib.resources.files("barbench").joinpath("vision.swift")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    cache = os.environ.get("BARBENCH_VISION_CACHE") or os.path.expanduser(
        "~/Library/Caches/barbench"
    )
    binary = os.path.join(cache, f"vision-{digest}")
    if os.path.exists(binary):
        return binary
    swiftc = shutil.which("swiftc")
    if not swiftc:
        raise Unavailable("swiftc is not installed (xcode-select --install)")
    os.makedirs(cache, exist_ok=True)
    # Built under a name of its own, then moved into place, so that a build
    # cut short is never taken for a whole one.
    building = f"{binary}.{os.getpid()}"
    with importlib.resources.as_file(source) as path:
        done = subprocess.run(
            [swiftc, "-O", "-o", building, str(path)], capture_output=True, text=True, check=False
        )
    if done.returncode != 0:
        with contextlib.suppress(FileNotFoundError):
            os.remove(building)
        raise Unavailable(f"the Vision helper did not build: {done.stderr.strip()}")
    os.replace(building, binary)
    return binary


ADAPTERS = {"streepjes": streepjes, "zxing-cpp": zxing_cpp, "zbar": zbar, "vision": vision}
