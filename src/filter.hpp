// Declares the Kalman filter each track runs over x, y and the speed along
// x and y. tracker.cpp and scene.cpp hold one each.

#pragma once
#include <cstdint>
#include <Eigen/Dense>
#include "types.hpp"

// The noise the filter uses to weigh a prediction against a measurement.
// All three are chosen and shared by every class; none is measured from the
// labels of the clip being scored.
struct FilterNoise {
  // How far a detected box's centre typically lies from the object's, in
  // metres. MotionFilter refuses <= 0.
  double sigma_measurement_position = 0.3;
  // How fast a new object may already be going along x and along y, m/s.
  double start_speed_sigma = 10.0;
  // How hard an object may accelerate in a way the filter can't foresee,
  // m/s^2.
  double acceleration_sigma = 3.0;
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
