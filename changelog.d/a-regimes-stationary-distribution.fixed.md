- **`RegimeSwitchingConfig.stationary_distribution` refuses a chain that has several** (#3088). A chain with more than one
  closed set of regimes has a stationary distribution on each; one of them was returned, with nothing said.
  The distribution is now right to round-off where rates differ by many orders of magnitude.
