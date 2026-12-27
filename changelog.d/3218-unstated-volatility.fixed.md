- **`Model(volatility=None)` is refused by name** (#3218). It was solved with no noise, where a `Model` given no
  volatility has the default 0.1. Give `volatility=0` for deterministic dynamics, or leave the argument out for the
  default. The refusal of a negative volatility no longer says that leaving it unset gives deterministic dynamics, which
  holds in the `components=` form only.
