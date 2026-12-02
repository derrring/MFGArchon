`MFGFormatter` is now the only owner of the log line format, and is exported from
`mfgarchon.utils.mfg_logging` (#2058). The rival copies of
`"%(asctime)s - %(name)s - %(levelname)s - %(message)s"` are gone: the hand-rolled formatter in
`LoggingHook` (`hooks/visualization.py`) now uses `MFGFormatter()`, and an inert `logging.format` key in
`config/configs/experiment.yaml` that nothing reads is deleted. No copy of that literal remains under `mfgarchon/`.

Each copy departed from the owner in two ways, of which **one** matters. The missing `datefmt` makes
`asctime` carry milliseconds, so `LogAnalyzer`'s timestamp field never matches and the line is
dropped before its level is examined. The missing `-8s` padding costs nothing, because #2056 widened
the reader's level group to accept the single space an unpadded levelname leaves. Measured 2×2
against the current reader: `datefmt` alone gives 5/5 at every level with or without padding, no
`datefmt` gives 0/5 either way.

**Latent, not live.** `LoggingHook` installs its formatter only when a caller passes `log_file`, and outside this
change's own test nothing does. So no unreadable log is being written today; a rival string was standing ready to write
one.

Fixed as a single-source change rather than by adding `datefmt=` to each copy: one owner, every
rival deleted in the same change, which is what stops the drift recurring.
