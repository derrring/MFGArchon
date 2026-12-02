Importing `mfgarchon` no longer writes to the caller's working directory.

It created `performance_data/` there, from a module-level `PerformanceMonitor()` whose constructor called `mkdir`, and on
a read-only working directory the import raised `PermissionError`. `PerformanceMonitor` now computes its path at
construction and creates the directory at the point of an actual write. (#1917, #1674)
