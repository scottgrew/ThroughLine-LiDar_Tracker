// Kalman filter for a track's position and velocity; tracker.cpp predicts
// every track each frame and updates the matched ones.

#include "filter.hpp"

#include <cmath>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <Eigen/Dense>
#include "types.hpp"

namespace {

// Fraction of a newly measured box size adopted per frame; size is
// smoothed, not estimated like position and speed.
constexpr double kSizeSmoothing = 0.3;

Eigen::Vector2d innovation(const TrackState& state, const Box& box) {
  return {box.center_x - state.mean(kStateX),
          box.center_y - state.mean(kStateY)};
}

}  // namespace

double wrap_angle(double radians) {
  return std::remainder(radians, 2.0 * std::numbers::pi);
}

MotionFilter::MotionFilter(FilterNoise noise) : noise_(noise) {
  const double position_sigma = noise.sigma_measurement_position;
  if (position_sigma <= 0.0)
    throw std::invalid_argument(
        "measurement sigma must be positive; pass --sigma-position, or "
        "restage the segment");
  measurement_noise_ =
      position_sigma * position_sigma * Eigen::Matrix2d::Identity();
}

TrackState forecast(TrackState state) {
  const std::int64_t horizon = state.time_micros + kForecastHorizonMicros;
  while (state.time_micros < horizon)
    MotionFilter::advance(state, state.time_micros + kForecastStepMicros);
  return state;
}

TrackState MotionFilter::start_state(const Detection& detection) const {
  const ClassPrior& prior =
      noise_.priors.at(class_index(detection.object_class));
  const Box& box = detection.box;
  const double speed_variance = prior.speed_sigma * prior.speed_sigma;
  StateVector variances;
  variances << measurement_noise_.diagonal(), speed_variance, speed_variance;

  TrackState state;
  state.mean << box.center_x, box.center_y, 0.0, 0.0;
  state.covariance = variances.asDiagonal();
  state.acceleration_sigma = prior.acceleration_sigma;
  state.heading = box.yaw;
  state.center_z = box.center_z;
  state.length = box.length;
  state.width = box.width;
  state.height = box.height;
  return state;
}

void MotionFilter::advance(TrackState& state, std::int64_t time_micros) {
  if (time_micros <= state.time_micros) return;
  const auto elapsed_micros =
      static_cast<double>(time_micros - state.time_micros);
  const double dt_seconds =
      elapsed_micros / static_cast<double>(kMicrosPerSecond);
  predict(state, dt_seconds);
  state.time_micros = time_micros;
}

void MotionFilter::predict(TrackState& state, double dt_seconds) {
  // Position moves by speed * dt along x and along y; speed stays.
  StateMatrix motion = StateMatrix::Identity();
  motion(kStateX, kStateSpeedX) = dt_seconds;
  motion(kStateY, kStateSpeedY) = dt_seconds;
  state.mean = motion * state.mean;

  // Q = sa^2 (gx gx^T + gy gy^T): an unforeseen push along x moves x by
  // dt^2/2 and the x speed by dt, and the same along y.
  const double half_dt_squared = 0.5 * dt_seconds * dt_seconds;
  StateVector push_x = StateVector::Zero();
  push_x(kStateX) = half_dt_squared;
  push_x(kStateSpeedX) = dt_seconds;
  StateVector push_y = StateVector::Zero();
  push_y(kStateY) = half_dt_squared;
  push_y(kStateSpeedY) = dt_seconds;
  const double acceleration_sigma = state.acceleration_sigma;
  const StateMatrix process_noise =
      acceleration_sigma * acceleration_sigma *
      (push_x * push_x.transpose() + push_y * push_y.transpose());

  // P = F P F^T + Q.
  state.covariance =
      motion * state.covariance * motion.transpose() + process_noise;
}

double MotionFilter::distance_squared(const TrackState& state, Box box) const {
  const Eigen::Vector2d residual = innovation(state, box);
  // S = H P H^T + R, and H picks x and y, so H P H^T is P's top-left 2x2
  // block; d^2 = y^T S^-1 y, solved rather than inverted.
  const Eigen::Matrix2d innovation_covariance =
      state.covariance.topLeftCorner<kMeasuredSize, kMeasuredSize>() +
      measurement_noise_;
  return residual.transpose() * innovation_covariance.ldlt().solve(residual);
}

void MotionFilter::update(TrackState& state, Box box) const {
  const Eigen::Vector2d residual = innovation(state, box);
  const Eigen::Matrix2d innovation_covariance =
      state.covariance.topLeftCorner<kMeasuredSize, kMeasuredSize>() +
      measurement_noise_;
  // K = P H^T S^-1, and P H^T is the first two columns of P.
  const Eigen::Matrix<double, kStateSize, kMeasuredSize> kalman_gain =
      state.covariance.leftCols<kMeasuredSize>() *
      innovation_covariance.inverse();

  state.mean += kalman_gain * residual;

  // Joseph form P = (I - K H) P (I - K H)^T + K R K^T keeps P symmetric and
  // positive definite; I - K H is I with K subtracted from its first columns.
  StateMatrix joseph_factor = StateMatrix::Identity();
  joseph_factor.leftCols<kMeasuredSize>() -= kalman_gain;
  state.covariance =
      joseph_factor * state.covariance * joseph_factor.transpose() +
      kalman_gain * measurement_noise_ * kalman_gain.transpose();

  // The filter doesn't estimate heading; the track takes the box's own.
  state.heading = box.yaw;
  state.center_z += kSizeSmoothing * (box.center_z - state.center_z);
  state.length += kSizeSmoothing * (box.length - state.length);
  state.width += kSizeSmoothing * (box.width - state.width);
  state.height += kSizeSmoothing * (box.height - state.height);
}
