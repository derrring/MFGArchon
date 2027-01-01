- **The commands that the library gives for a missing package install it** (#2267). `show_optional_features()`, `check_dependency`,
  the optimal-transport solvers and the JAX backend named extras that do not exist, which pip accepts without an error and
  installs nothing for. `show_optional_features()` lists the optional packages that the library uses, one line each.
