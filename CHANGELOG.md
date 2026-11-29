# Changelog

All notable changes to barbench are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- `barbench run --symbology ean13` scores the photo tier for EAN-13, UPC-A included: every reader
  is asked for its own EAN-13 format, which reads UPC-A too, and a UPC-A counts as the EAN-13
  with a leading 0 it is, whether a reader reports 12 digits or 13. Photos with an EAN-13 or UPC-A
  symbol are the positives, the rest negatives; photos whose EAN-13 or UPC-A text is unknown, or
  that show two of different texts, are left out and counted. Read rates are broken down by set,
  and the report names its symbology. Adapters now take the symbology they ask for, and the Vision
  helper takes `--symbology ean13`. A streepjes build without EAN-13 is skipped.
- `barbench corpus --symbology qr` or `datamatrix` draws the synthetic grid with QR Code (Model
  2) or square Data Matrix symbols of 4 to 64 characters, drawn and checked by zxing-cpp, and
  `barbench time` on such a corpus asks every reader for that symbology alone, skipping a reader
  that does not read it (ZBar's Data Matrix, or a streepjes build without it). `run` scores Code
  128 only and refuses those corpora. The Vision helper takes `--symbology`, and a synthetic
  corpus's manifest names its symbology; one that names none holds Code 128.
- The `maintainer-photos` set: 14 phone photos of barcodes taken by a Streepjes maintainer and
  dedicated under CC0, kept in the new [barbench/photos](https://github.com/barbench/photos)
  repository at a pinned commit and in the photo mirror's release `photos-2`. Two are Code 128
  positives, a receipt and a worn bicycle-frame label, whose texts were measured from their bars;
  the rest are EAN-13, Interleaved 2 of 5, Code 39, QR and Data Matrix negatives. Lists may now name `code39` and `datamatrix` symbols, a
  set from a repository may list plainly named JPEGs and PNGs, and each such set is cached in a
  folder of its own (ZXing's stay where they were).
- barbench has a repository of its own, with the history of its code, which `git log` shows. It
  began in the repository of the Streepjes reader and grew there: the synthetic
  and sweep tiers, read-rate curves, the photo tier (ZXing's blackbox photos, Wikimedia Commons
  photos of Code 128 labels, and the KAIST and ArTe-Lab EAN-13 and UPC-A photos), the
  per-photo symbols and corners, `barbench annotate`, and packaging
  as a wheel.
- Slices in place of a development and test split: every photo has a frozen `group`, the `slice`
  its hash gives (one of 16) and the date it was `added`, and each reader declares in
  `barbench/readers/` which slices it holds out and since when. `photos` takes `--slices`,
  `--added-after`, `--held-out-for` (for comparisons) and `--dev-for` (for a reader's own runs);
  reports count photos by group and give a pooled interval.
  Three ArTe-Lab photos get the digits printed under their symbols, and near-duplicates share a
  group. Streepjes declares slices `e` and `f` held out for photos added after 22 November 2026.
  A declaration may also list slices as `left_out`, which `--dev-for` leaves out whole, whatever a
  photo's date, without counting them as held out. Streepjes leaves out `e` and `f` whole before it
  starts to decode EAN-13 and UPC-A, which every photo listed there on 21 November 2026 shows.
- A `vision` reader: Apple Vision's barcode detector at a pinned revision, on macOS, through a
  Swift helper (`barbench/vision.swift`) that the adapter builds with `swiftc` on first use. Its
  version names the macOS build and the chip, since Vision comes with the OS.
- `barbench time DIR`: each reader's start-up and its cost per image, as medians of runs on the
  tier's smallest image and on the whole tier, with the machine and the load average recorded.
- A photo mirror: `barbench mirror` writes one reproducible tar per set, with its credits and
  licence texts, for a release `photos-N`, and `barbench photos` takes missing photos from the
  release `mirror.json` names before each set's source, falling back to the source with a warning
  (`BARBENCH_NO_MIRROR` skips it). ZXing's list names its `LICENSE` and `NOTICE` for the tar.
  Its first release, `photos-1`, holds the 1,002 photos listed at 22 November 2026.
- Its own licence files, `AGENTS.md`, `CONTRIBUTING.md`, `ATTRIBUTION.md`, `scripts/ci.sh` and CI
  workflow. The Wikimedia User-Agent names this repository.
