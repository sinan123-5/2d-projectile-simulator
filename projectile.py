import numpy as np
import math
import warnings

"""
ASSUMPTIONS for NoDragProjectile:
1- No drag force, so no force in the horizontal direction
2- Only vertical force is weight
3- Gravitational acceleration constant
"""
class NoDragProjectile():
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

  def get_position_euler(self, time: np.float64, delta_t: np.float64, is_generator: bool = False) -> np.array:
    self.validate_time(time)
    self.validate_time(delta_t)

    if delta_t == 0:
      raise ValueError("Time step must be positive, it cannot be zero.")

    steps = math.ceil(time / delta_t)
    x = self.x0
    y = self.y0

    for index in range(steps):
      velocity = self.get_velocity(index * delta_t)
      x += velocity[0] * delta_t
      y += velocity[1] * delta_t
      if is_generator:
        yield np.array([x, y], dtype=np.float64)

    if not is_generator:
      return np.array([x, y], dtype=np.float64)

class QuadragProjectile():
  def __init__(self,
               launch_angle: np.float64,
               u: np.float64,
               rho: np.float64, # Fluid Density in kg/m^3
               surface_area: np.float64, #In m^2
               c_d: np.float64, # Drag coefficient, dimensionless
               m: np.float64, # Mass in kg
               x0: np.float64 = 0,
               y0: np.float64 = 0,
               g_magnitude: np.float64 = 9.80665) -> None: 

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

    if m <= 0:
      raise ValueError(f"Mass must be positive, it cannot be {m}.")
    
    self.drag_coefficient = 0.5 * rho * surface_area * c_d
    # Drag Magnitude = drag_coefficient * speed ^ 2
    speed = np.hypot(self.u_x, self.u_y)
    drag_magnitude_0 = self.drag_coefficient * speed ** 2

    drag_0_x = drag_magnitude_0 * math.cos(self.launch_angle)
    drag_0_y = drag_magnitude_0 * math.sin(self.launch_angle)

    # Minus signs placed by hand, since drag initially opposes both upward and horizontal motion
    self.drag_x = -drag_0_x
    self.drag_y = -drag_0_y

    self.initial_state = {"x": x0,
                          "y": y0,
                          "v_x": self.u_x,
                          "v_y": self.u_y,
                          "theta": self.launch_angle,
                          "a_x": self.drag_x,
                          "a_y": -g_magnitude-self.drag_y}
    self.mass = m

  def validate_time(self, time: np.float64) -> dict: # Time in seconds
      if time < 0:
       raise ValueError("Time cannot be negative")

  def kinematic_state_euler(self, time: np.float64, delta_t: np.float64 = 1e-2, is_generator: bool = False)-> np.array:
    self.validate_time(time)
    self.validate_time(delta_t)

    if delta_t == 0:
      raise ValueError("Time step cannot be zero.")

    steps_needed = math.ceil(time / delta_t)
    x = self.initial_state["x"]
    y = self.initial_state["y"]
    vx = self.initial_state["v_x"]
    vy = self.initial_state["v_y"]
    theta = self.initial_state["theta"]
    ax = self.initial_state["a_x"]
    ay = self.initial_state["a_y"]

    for index in range(steps_needed):
      x += vx * delta_t
      y += vy * delta_t
      vx += ax * delta_t
      vy += ay * delta_t
      if vx != 0:
        theta = math.atan(vy/vx)
      else:
        theta = 0.5 * math.pi * np.sign(vy)
      speed = np.hypot(vx, vy)
      ax = -self.drag_coefficient * (speed ** 2) * math.cos(theta) / self.mass
      ay = -self.g_magnitude - self.drag_coefficient * (speed ** 2) * math.sin(theta) / self.mass
      if is_generator:
        yield{"x": x, "y": y, "v_x": vx, "v_y": vy, "theta": theta, "a_x": ax, "a_y": ay}
    if not is_generator:
      return {"x": x, "y": y, "v_x": vx, "v_y": vy, "theta": theta, "a_x": ax, "a_y": ay}

  def get_position_euler(self, time: np.float64, delta_t: np.float64 = 1e-2) -> np.array:
    state = self.kinematic_state_euler(time, delta_t)
    return np.array([state["x"], state["y"]], dtype = np.float64)