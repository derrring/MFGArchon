- **Two refusal tests in `tests/unit/test_operators/`, and one call of a third, now assert the input their message
  names, not its wording** (Issue #3088). `test_potential_flat_derivative_no_longer_silently_returns_v` matches the
  refused density's shape `(40,)`, and `test_coefficient_field_shape_validated` the refused field's shape `(7,)`. Each
  turns red when its refusal is removed, and also when the message stops naming that shape. The `use_fft=True` call in
  `test_a_measure_that_is_not_a_quadrature_on_its_domain_is_refused`, which asserted only the class, now matches
  `use_fft`. With its refusals removed that call returned the direct quadrature's value to a caller who selected the
  FFT.
