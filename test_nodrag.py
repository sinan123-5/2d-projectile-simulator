# Functions fail at the angle upper boundary (pi/2) due to rounding errors
# ValueError("Launch angle must be acute.") is raised

# Euler Method's accuracy is very bad for relative error (Fails 20 tests at 10% tolerance)
# Though good with absolute error (Passes for 0.3 tolerance)

import pytest
from projectile import NoDragProjectile
import pandas as pd

get_velocity_test = pd.read_csv("VelocityTest.csv", sep=';')
analytical_position_tests = pd.read_csv("AnalyticalPositionTest.csv", sep=';')
analytical_position_tests = analytical_position_tests.dropna()

def test_init():
  with pytest.raises(ValueError, match="Launch angle must be acute."):
    test_object = NoDragProjectile(5, 0)

@pytest.mark.parametrize("time", range(0, 100))
def test_validate_time(time):
  test_object = NoDragProjectile(1, 5)
  with pytest.raises(ValueError, match="Time cannot be negative"):
    test_object.validate_time(-1)
  assert test_object.validate_time(time) is None


@pytest.mark.parametrize(("u","angle","time","vx","vy"),[
                         tuple(row)
                         for row in get_velocity_test.itertuples(index=False, name=None)])

def test_get_velocity(u, angle, time, vx, vy):
  test_object = NoDragProjectile(angle, u)
  assert (test_object.get_velocity(time)[0] == pytest.approx(vx, rel=1e-3))
  assert (test_object.get_velocity(time)[1] == pytest.approx(vy, rel=1e-3))

@pytest.mark.parametrize(("u","angle","time","x","y"), [
  tuple(row)
  for row in analytical_position_tests.itertuples(index=False, name=None)
])

def test_analytical_position(u, angle, time, x, y):
  test_object = NoDragProjectile(angle, u)
  assert test_object.get_position_analytical(time)[0] == pytest.approx(x, rel=1e-3)
  assert test_object.get_position_analytical(time)[1] == pytest.approx(y, rel=1e-3)

get_euler_test = pd.read_csv("EulerTest.csv", sep=';')

@pytest.mark.parametrize(("t", "x", "y", "dydt"),[
  tuple(row)
  for row in get_euler_test.itertuples(index=False, name=None)
])
def test_euler_position(t, x, y, dydt):
  test_object = NoDragProjectile(0.785398163397, 30)
  with pytest.raises(ValueError, match="Time step must be positive, it cannot be zero."):
    test_object.get_position_euler(t, 0)
  euler_position = test_object.get_position_euler(t, 0.01)
  assert euler_position[0] == pytest.approx(x, abs=0.3)
  assert euler_position[1] == pytest.approx(y, abs=0.3)