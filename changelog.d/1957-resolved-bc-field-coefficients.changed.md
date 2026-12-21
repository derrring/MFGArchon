**`ghost_cell_robin` consumes field coefficients.** Its arithmetic was already elementwise and only
the singularity guard assumed a scalar; it now reports how many boundary points are singular.
