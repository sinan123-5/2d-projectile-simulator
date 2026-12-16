from matplotlib import pyplot as plt
from projectile import NoDragProjectile, QuadragProjectile
import numpy as np
import math

class VisualizeNoDrag:
  def __init__(self, projectile: NoDragProjectile) -> None:
    self.projectile = projectile

  def make_graph(self, time: np.float64, delta_t: np.float64):
    analytical_points = {"x": [], "y":[]}
    steps = math.ceil(time / delta_t)

    for step_num in range(steps+1):
      position = self.projectile.get_position_analytical(delta_t * step_num)
      analytical_points["x"].append(position[0])
      analytical_points["y"].append(position[1])

    plt.plot(analytical_points["x"], analytical_points["y"], linestyle="dashed")
    plt.xlim(min(analytical_points["x"]) * 1.01, max(analytical_points["x"]) * 1.01)
    plt.ylim(min(analytical_points["y"]) * 1.01, max(analytical_points["y"]) * 1.01)
    plt.grid(True)
    plt.show()

class VisualiseQuadrag:
  def __init__(self, projectile: QuadragProjectile) -> None:
    self.projectile = projectile

  def make_graph(self, time: np.float64, delta_t: np.float64):
    points = {"x":[], "y":[]}
    steps = math.ceil(time / delta_t)

    position_generator = self.projectile.kinematic_state_euler(time, delta_t, True)
    for step_num in range(steps):
      try:
        position = next(position_generator)
        points["x"].append(position["x"])
        points["y"].append(position["y"])
      except StopIteration:
        break

    plt.plot(points["x"], points["y"], linestyle="dashed")
    plt.xlim(min(points["x"]) * 1.01, max(points["x"]) * 1.01)
    plt.ylim(min(points["y"]) * 1.01, max(points["y"]) * 1.01)
    plt.grid(True)
    plt.show()