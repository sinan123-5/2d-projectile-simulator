import numpy as np
import math
import warnings

class Projectile:
   def __init__(self,
                 launch_angle: np.float64, # From the horizontal, acute, in radians
                 u: np.float64, # Initial speed
                 x0: np.float64 = 0, # Initial x-coordinate, in meters
                 y0: np.float64 = 0, # Initial y-coordinate, in meters
                 g_magnitude: np.float64 = 9.80665)-> None: # Gravitational acceleration magnitude, in m/s^2
  
      if launch_angle < 0 or launch_angle > math.pi * 0.5:
        raise ValueError("Launch angle must be acute.")
      
      self.launch_angle = launch_angle
  
      self.x0 = x0
      self.y0 = y0
  
      # Making sure g_magnitude and u are positive
      if g_magnitude < 0:
        warnings.warn(f"""The negative {g_magnitude} acceleration magnitude was converted to its absolute
        value {0-g_magnitude}. Magnitudes cannot be negative""")
      if u < 0:
        warnings.warn(f"""The negative {u} initial speed was converted to its absolute value {0-u}.
        Speed cannot be negative""")
  
      self.g_magnitude = abs(g_magnitude)
      u = abs(u)
  
      # Computing the components of the initial velocity
      self.u_x = u * math.cos(launch_angle)
      self.u_y = u * math.sin(launch_angle)

   def validate_time(self, time: np.float64) -> None: # Time in seconds
    if time < 0:
     raise ValueError("Time cannot be negative")

"""
ASSUMPTIONS for NoDragProjectile:
1- No drag force, so no force in the horizontal direction
2- Only vertical force is weight
3- Gravitational acceleration constant
"""
class NoDragProjectile(Projectile):
  def get_velocity(self, time: np.float64) -> np.array:
      self.validate_time(time)
      """No drag => No horizontal force => No horizontal acceleration
      =>v_x = u_x for any given time
      Only weight acts in the vertical direction => a_y = -g_magnitude
      => v_y = u_y - g_magnitude * time
      """
      return np.array([self.u_x, self.u_y - self.g_magnitude * time], dtype=np.float64)

  def get_position_analytical(self, time: np.float64) -> np.array:
      self.validate_time(time)
      """Horizontal velocity constant => x = x0 + u_x * time
      Vertical acceleration is g => y = y0 = y0 + u_y * time - 0.5 * g_magnitude * time^2"""
      return np.array([
        self.x0 + self.u_x * time,
        self.y0 + self.u_y * time - 0.5 * self.g_magnitude * (time**2)
      ], dtype=np.float64)

  def get_position_euler(self, time: np.float64, delta_t: np.float64) -> np.array:
    self.validate_time(time)
    self.validate_time(delta_t)

    if delta_t == 0:
      raise ValueError("Time step must be positive, it cannot be zero.")

    t = 0
    x = self.x0
    y = self.y0

    while t < time:
      velocity = self.get_velocity(t)
      x += velocity[0] * delta_t
      y += velocity[1] * delta_t
      t += delta_t

    return np.array([x, y], dtype=np.float64)

  def get_position_rk4(self, time: np.float64, delta_t: np.float64) -> np.array:
    self.validate_time(time)
    self.validate_time(delta_t)

    if delta_t == 0:
      raise ValueError("Time step must be positive, it cannot be zero.")

    t = 0
    x = self.x0
    y = self.y0

    while t < time:
      velocity_start = self.get_velocity(t)  #k1
      velocity_midpoint = self.get_velocity(t + delta_t * 0.5)
      # k2 and k3, since derivative is only time-dependent
      velocity_end = self.get_velocity(t + delta_t) # k4

      # Since k2 = k3, weights are 1-4-1 instead of 1-2-2-1
      x += (velocity_start[0] + 4 * velocity_midpoint[0] + velocity_end[0]) * delta_t / 6.0
      y += (velocity_start[1] + 4 * velocity_midpoint[1] + velocity_end[1]) * delta_t / 6.0
      t += delta_t

    return np.array([x,y], dtype=np.float64)

class QuadragProjectile(Projectile):
  def __init__(self,
               launch_angle: np.float64,
               u: np.float64,
               rho: np.float64, # Fluid Density in kg/m^3
               surface_area: np.float64, #In m^2
               c_d: np.float64, # Drag coefficient, dimensionless
               m: np.float64,
               x0: np.float64 = 0,
               y0: np.float64 = 0,
               g_magnitude: np.float64 = 9.80665) -> None: # Mass in kg

    if m <= 0:
      raise ValueError(f"Mass must be positive, it cannot be {m}.")
    
    super().__init__(launch_angle, u, x0, y0, g_magnitude)
    self.drag_coefficient = 0.5 * rho * surface_area * c_d
    # Drag Magnitude = drag_coefficient * speed ^ 2
    speed = np.hypot(self.u_x, self.u_y)
    drag_magnitude_0 = self.drag_coefficient * speed ** 2

    drag_0_x = drag_magnitude_0 * math.cos(self.launch_angle)
    drag_0_y = drag_magnitude_0 * math.sin(self.launch_angle)
    
    self.drag_x = -drag_0_x
    self.drag_y = -drag_0_y
    # Minus signs placed by hand, since drag initially opposes both upward and horizontal motion

    """Kinematic State Arrays are formatted as:
    state[0] = x, state[1] = y,
    state[2] = vx, state[3] = vy,
    state[4] = theta,
    state[5] = ax, state[6] = ay
    """
    self.initial_state = np.array([
      self.x0, # Initial x
      self.y0, # Initial y
      self.u_x, # Initial vx
      self.u_y, # Initial vy
      self.launch_angle, # Initial theta
      -drag_0_x / m, # Initial ax
      -self.g_magnitude - drag_0_y / m # Initial ay
    ], dtype=np.float64)
    self.mass = m
    return None

  def kinematic_state_euler(self, time: np.float64, delta_t: np.float64 = 1e-2) -> np.array:
    self.validate_time(time)
    self.validate_time(delta_t)

    if delta_t == 0:
      raise ValueError("Time step cannot be zero.")

    timer = 0
    x = self.initial_state[0]
    y = self.initial_state[1]
    vx = self.initial_state[2]
    vy = self.initial_state[3]
    theta = self.initial_state[4]
    ax = self.initial_state[5]
    ay = self.initial_state[6]

    while timer < time:
      x += vx * delta_t
      y += vy * delta_t
      vx += ax * delta_t
      vy += ay * delta_t
      theta = math.atan(vy/vx)
      speed = np.hypot(vx, vy)
      ax = -self.drag_coefficient * (speed ** 2) * math.cos(theta) / self.mass
      ay = -self.g_magnitude - self.drag_coefficient * (speed ** 2) * math.sin(theta) / self.mass
      timer += delta_t
    return np.array([x,y,vx,vy,theta,ax,ay], dtype=np.float64)

  def get_position_euler(self, time: np.float64, delta_t: np.float64 = 1e-2) -> np.array:
    return np.array(
      self.kinematic_state_euler(time, delta_t)[0:2],
      dtype = np.float64
      )