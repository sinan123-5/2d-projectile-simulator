import matplotlib.pyplot as plt
from nodrag import NoDragProjectile
from quadrag import QuadragProjectile

class VisualizeTrajectory:
  def __init__(self, body, **kwargs):
    if not isinstance(body, NoDragProjectile) and not isinstance(body, QuadragProjectile):
      raise TypeError("body must be of type NoDragProjectile or QuadragProjectile")
    