- **Two `@slow` tests of the inner HJB stop no longer depend on when the coupling stops** (#3240). A constant in the
  potential ends the coupling sooner, since its change is relative to the size of $U$. The GFDM test now compares two HJB
  solves, handed the same densities, at both constants, and the 2-D FDM test runs the coupling to a tolerance far below
  the bound it asserts.
