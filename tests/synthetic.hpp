// Test-only helpers, a simulated constant-velocity object and the shared
// test constants, used by the filter test.

#pragma once

#include "filter.hpp"

// Values shared by the tests, the filter noise, the simulated vehicle's box
// in metres, and the 10 Hz frame period.
inline constexpr FilterNoise kTestNoise{.sigma_measurement_position = 0.1};
inline constexpr double kTestVehicleLength = 4.5;
inline constexpr double kTestVehicleWidth = 2.0;
inline constexpr double kTestVehicleHeight = 1.6;
inline constexpr double kTestStepSeconds = 0.1;

// A simulated object's motion in the world frame, and the acceleration it
// holds over the next step. Metres, m/s and m/s^2.
struct TruthMotion {
  double x = 0.0;
  double y = 0.0;
  double speed_x = 0.0;
  double speed_y = 0.0;
  double acceleration_x = 0.0;
  double acceleration_y = 0.0;
};

// Moves the object for seconds under its acceleration, computed with no
// shared code so the filter is checked against an independent truth.
inline void advance_truth(TruthMotion& motion, double seconds) {
  const double half_seconds_squared = 0.5 * seconds * seconds;
  motion.x +=
      motion.speed_x * seconds + motion.acceleration_x * half_seconds_squared;
  motion.y +=
      motion.speed_y * seconds + motion.acceleration_y * half_seconds_squared;
  motion.speed_x += motion.acceleration_x * seconds;
  motion.speed_y += motion.acceleration_y * seconds;
}
