- **AGENTS.md: an evidence comment quotes a script's printed total for a count or a universal claim** (user rulings,
  2026-11-30), in § *Review before merge*, the bullet *An evidence comment carries what a claim reads, once*. The
  comment holds the output rows a claim in it reads and the control rows the claim rests on, and no other rows; a
  reader who wants the rest runs the cited command at the cited sha. A count or a universal claim quotes the total its
  script prints, how many members the claim covers and how many satisfy it, and a script that prints none gets a new
  version that does; of the rows behind the total, the comment posts, besides its control rows, only those that
  contradict the claim and those a rule in AGENTS.md lists, such as a census's members. A re-run
  of the same script version at another sha posts the rows whose output differs from the cited run at its sha, its
  control rows and the number of rows that agree; a census's members, and a case or a control that a rule in AGENTS.md requires
  at each sha, are posted at each. A comment superseded whole starts with `[SUPERSEDED <date>] SUPERSEDED-BY: <comment
  id>`, its successor names it, and it is then minimized as outdated; a comment that a re-run of the same script
  version cites is not superseded, and one superseded in part starts with `[PARTIALLY-SUPERSEDED <date>]
  SUPERSEDED-BY: <comment id>` and stays shown. The bullet now covers comments on an issue the PR's plan addresses.
