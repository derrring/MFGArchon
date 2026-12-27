# MFGArchon Documentation

- **[User documentation](user/README.md)**: the quickstart, the conventions every sign and array layout follows, and
  the guides.
- **Examples** are in `examples/` at the repository root.

## Building the docs

```bash
cd docs/
jupyter-book start .     # Local dev server with hot reload
jupyter-book build .     # Static HTML build
```

`docs/myst.yml` holds the table of contents.

## Internal development notes

Architecture design, roadmaps, and issue analysis are in the private `mfg-research` repository under `docs/archon-notes/`.
