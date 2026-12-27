- **HJB-FDM takes full Newton steps on a long periodic box** (#2906). Its matrix lost the entry that joins the two ends
  where the node spacing is above about 3e4. The value function there was right to Newton's tolerance.
