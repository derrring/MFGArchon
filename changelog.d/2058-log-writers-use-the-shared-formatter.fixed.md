`MFGFormatter` is now the only owner of the log line format, and is exported from `mfgarchon.utils.mfg_logging` (#2058).
An inert `logging.format` key in `config/configs/experiment.yaml`, which nothing read and which held another copy of the
format, is deleted.
