// Checks the filter's reported covariance against its real error using
// NEES, the squared error in units of the filter's own covariance, and its
// motion, forecast, priors and heading against hand-worked values.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <random>
#include <vector>
#include "filter.hpp"
#include "synthetic.hpp"

namespace {

// Run sizes are chosen. The band is the 95% interval for the mean of 50
// NEES values with 4 degrees of freedom, 4 +/- 1.96 * sqrt(2 * 4 / 50).
constexpr int kStepCount = 200;
constexpr int kWarmupSteps = 20;
constexpr int kRunCount = 50;
constexpr double kBandLow = 3.22;
constexpr double kBandHigh = 4.78;
constexpr double kRequiredFractionInsideBand = 0.90;

Box measured_box(const TruthMotion& truth, double x_noise, double y_noise) {
  return {.center_x = truth.x + x_noise,
          .center_y = truth.y + y_noise,
          .center_z = 0.0,
          .length = kTestVehicleLength,
          .width = kTestVehicleWidth,
          .height = kTestVehicleHeight,
          .yaw = 0.0};
}

std::vector<double> nees_per_step_for_seed(std::uint64_t seed) {
  std::mt19937_64 generator(seed);
  std::normal_distribution<double> acceleration_draw(
      0.0, kVehiclePrior.acceleration_sigma);
  std::normal_distribution<double> position_measurement_noise(
      0.0, kTestNoise.sigma_measurement_position);

  TruthMotion truth{.speed_x = 8.0, .speed_y = 1.0};
  const MotionFilter filter(kTestNoise);
  const double first_x_noise = position_measurement_noise(generator);
  const double first_y_noise = position_measurement_noise(generator);
  const Detection first_detection{
      .object_class = ObjectClass::Vehicle,
      .box = measured_box(truth, first_x_noise, first_y_noise)};
  TrackState state = filter.start_state(first_detection);

  std::vector<double> nees_per_step(kStepCount, 0.0);
  for (int step = 1; step <= kStepCount; ++step) {
    truth.acceleration_x = acceleration_draw(generator);
    truth.acceleration_y = acceleration_draw(generator);
    advance_truth(truth, kTestStepSeconds);

    MotionFilter::predict(state, kTestStepSeconds);
    const double x_noise = position_measurement_noise(generator);
    const double y_noise = position_measurement_noise(generator);
    filter.update(state, measured_box(truth, x_noise, y_noise));

    StateVector truth_vector;
    truth_vector << truth.x, truth.y, truth.speed_x, truth.speed_y;
    const StateVector error = state.mean - truth_vector;
    // NEES is e^T P^-1 e for error e and filter covariance P.
    nees_per_step[step - 1] =
        error.transpose() * state.covariance.ldlt().solve(error);
  }
  return nees_per_step;
}

TrackState make_moving_vehicle_state() {
  TrackState state;
  state.mean << 0.0, 0.0, 10.0, 3.0;
  state.covariance = StateMatrix::Identity();
  state.time_micros = 0;
  state.acceleration_sigma = kVehiclePrior.acceleration_sigma;
  return state;
}

TrackState advance_to_horizon(TrackState state) {
  const std::int64_t horizon = state.time_micros + kForecastHorizonMicros;
  while (state.time_micros < horizon)
    MotionFilter::advance(state, state.time_micros + kForecastStepMicros);
  return state;
}

}  // namespace

// Averages NEES over kRunCount seeds per step, truth driven by random
// accelerations at the filter's own sigma; most steps must sit in the band.
TEST_CASE("filter NEES stays inside the chi-square band") {
  std::vector<double> step_sum(kStepCount, 0.0);
  for (std::uint64_t seed = 1; seed <= kRunCount; ++seed) {
    const std::vector<double> nees_per_step = nees_per_step_for_seed(seed);
    for (int step = 0; step < kStepCount; ++step)
      step_sum[step] += nees_per_step[step];
  }

  int steps_inside_band = 0;
  int steps_checked = 0;
  double mean_of_averages = 0.0;
  for (int step = kWarmupSteps; step < kStepCount; ++step) {
    const double step_average = step_sum[step] / kRunCount;
    steps_checked += 1;
    mean_of_averages += step_average;
    if (step_average >= kBandLow && step_average <= kBandHigh)
      steps_inside_band += 1;
  }
  mean_of_averages /= steps_checked;
  const double fraction_inside_band =
      static_cast<double>(steps_inside_band) / steps_checked;

  INFO("fraction of per-step averages inside the band: "
       << fraction_inside_band);
  INFO("mean of per-step averages: " << mean_of_averages);
  REQUIRE(fraction_inside_band >= kRequiredFractionInsideBand);
}

// With no push, one step moves position by speed * dt, keeps the speed, and
// turns a speed doubt of 1 into a position doubt of dt^2 and a link of dt.
TEST_CASE("predict moves position by speed times dt") {
  TrackState state;
  state.mean << 1.0, 2.0, 10.0, -4.0;
  state.covariance = StateMatrix::Zero();
  state.covariance(kStateSpeedX, kStateSpeedX) = 1.0;
  state.acceleration_sigma = 0.0;
  MotionFilter::predict(state, kTestStepSeconds);
  REQUIRE(state.mean(kStateX) == Catch::Approx(2.0));
  REQUIRE(state.mean(kStateY) == Catch::Approx(1.6));
  REQUIRE(state.mean(kStateSpeedX) == Catch::Approx(10.0));
  REQUIRE(state.mean(kStateSpeedY) == Catch::Approx(-4.0));
  REQUIRE(state.covariance(kStateX, kStateX) == Catch::Approx(0.01));
  REQUIRE(state.covariance(kStateX, kStateSpeedX) == Catch::Approx(0.1));
  REQUIRE(state.covariance(kStateY, kStateY) == Catch::Approx(0.0));
}

TEST_CASE("forecast mean is speed times horizon on a straight path") {
  TrackState state;
  state.mean << 0.0, 0.0, 10.0, 0.0;
  state.covariance = StateMatrix::Identity();
  state.time_micros = 0;
  state.acceleration_sigma = kVehiclePrior.acceleration_sigma;
  const TrackState horizon = forecast(state);
  constexpr double kHorizonSeconds =
      static_cast<double>(kForecastHorizonMicros) /
      static_cast<double>(kMicrosPerSecond);
  REQUIRE(horizon.mean(kStateX) == Catch::Approx(10.0 * kHorizonSeconds));
  REQUIRE(horizon.mean(kStateY) == Catch::Approx(0.0));
}

TEST_CASE("forecast matches stepped advance") {
  const TrackState initial = make_moving_vehicle_state();
  const TrackState from_forecast = forecast(initial);
  const TrackState stepped = advance_to_horizon(initial);
  REQUIRE(from_forecast.mean == stepped.mean);
  REQUIRE(from_forecast.covariance == stepped.covariance);
}

TEST_CASE("vehicle prior speed variance comes from FilterNoise::priors") {
  FilterNoise noise = kTestNoise;
  noise.priors[class_index(ObjectClass::Vehicle)].speed_sigma = 7.5;
  const MotionFilter filter(noise);
  const Detection detection{.object_class = ObjectClass::Vehicle,
                            .box = {.center_x = 1.0,
                                    .center_y = 2.0,
                                    .center_z = 0.0,
                                    .length = 4.0,
                                    .width = 2.0,
                                    .height = 1.5,
                                    .yaw = 0.1}};
  const TrackState state = filter.start_state(detection);
  REQUIRE(state.covariance(kStateSpeedX, kStateSpeedX) == Catch::Approx(56.25));
  REQUIRE(state.covariance(kStateSpeedY, kStateSpeedY) == Catch::Approx(56.25));
}

// The filter doesn't estimate heading, so a track points the way its last
// matched box did.
TEST_CASE("update takes the box's heading") {
  const MotionFilter filter(kTestNoise);
  const Detection detection{.object_class = ObjectClass::Vehicle,
                            .box = {.center_x = 0.0,
                                    .center_y = 0.0,
                                    .center_z = 0.0,
                                    .length = 4.0,
                                    .width = 2.0,
                                    .height = 1.5,
                                    .yaw = 0.1}};
  TrackState state = filter.start_state(detection);
  REQUIRE(state.yaw() == Catch::Approx(0.1));
  Box turned = detection.box;
  turned.yaw = 0.7;
  filter.update(state, turned);
  REQUIRE(state.yaw() == Catch::Approx(0.7));
}
