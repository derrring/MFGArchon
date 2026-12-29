- **The particle solver's tests follow a list of 18 facts** (#3088). A fact has one test, and a second one where a wrong
  change passes the first. The convergence tests check the order and a stated accuracy of the density, and no longer
  compare each reading with a recorded one. No solver code changes.
