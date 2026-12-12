"""Dimensionless tidal coupling used by the original NRPM fits."""
def lambda_2_kappa(mass1, mass2, lambda1, lambda2):
    q = mass1 / mass2
    return 3.0*q*(q**3*lambda1 + lambda2)/(1.0+q)**5
