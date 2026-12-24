// Declares the Kalman filter each track runs over x, y and the speed along
// x and y. tracker.cpp and scene.cpp hold one each.

#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <Eigen/Dense>
#include "types.hpp"

// What the filter assumes about an object class before it has seen it
// move: how fast it may already be going along x and along y, and how hard
// it may accelerate. Speed in m/s, acceleration in m/s^2. Both are chosen.
struct ClassPrior {
  double speed_sigma;
  double acceleration_sigma;
};

constexpr ClassPrior kVehiclePrior{.speed_sigma = 10.0,
                                   .acceleration_sigma = 3.0};
constexpr ClassPrior kPedestrianPrior{.speed_sigma = 2.0,
                                      .acceleration_sigma = 2.0};
constexpr ClassPrior kCyclistPrior{.speed_sigma = 5.0,
                                   .acceleration_sigma = 2.0};

constexpr std::size_t class_index(ObjectClass object_class) {
  switch (object_class) {
    case ObjectClass::Vehicle:
      return 0;
    case ObjectClass::Pedestrian:
      return 1;
    case ObjectClass::Cyclist:
      return 2;
  }
  return 0;
}

// Measurement noise the filter uses to weigh a prediction against a
// measurement; process noise comes from each class prior's acceleration.
struct FilterNoise {
  // The box position jitter stage_segment.py measured for the segment, in
  // metres. MotionFilter refuses <= 0.
  double sigma_measurement_position = 0.0;
  // What the filter assumes per class before it has seen an object move;
  // indexed by class_index. Defaults are the priors above.
  std::array<ClassPrior, 3> priors{kVehiclePrior, kPedestrianPrior,
                                   kCyclistPrior};
};

// How far ahead the scene draws each track's forecast, and the spacing of
// its points. Chosen.
constexpr std::int64_t kForecastHorizonMicros = 3'000'000;
constexpr std::int64_t kForecastStepMicros = 100'000;

double wrap_angle(double radians);

// Constant-velocity Kalman filter. It holds the noise, so each call takes
// only the state it works on.
class MotionFilter {
 public:
  explicit MotionFilter(FilterNoise noise);

  // A state at the measured box with its speed unknown to the width of the
  // class prior; the caller stamps its time.
  TrackState start_state(const Detection& detection) const;

  // Moves the state forward to time_micros; a state already at or past
  // that time is left alone.
  static void advance(TrackState& state, std::int64_t time_micros);
  static void predict(TrackState& state, double dt_seconds);

  // Squared Mahalanobis distance between the state and a measured box.
  [[nodiscard]] double distance_squared(const TrackState& state, Box box) const;
  void update(TrackState& state, Box box) const;

 private:
  FilterNoise noise_;
  Eigen::Matrix2d measurement_noise_;
};

// The state kForecastHorizonMicros ahead, advanced in kForecastStepMicros
// steps (the same path the scene draws).
TrackState forecast(TrackState state);
