// Runs the track life cycle once per frame: predict, match, update, start
// and delete. main.cpp reads back the confirmed tracks.

#include "tracker.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <tuple>
#include <utility>
#include <vector>
#include <Eigen/Dense>
#include "filter.hpp"
#include "types.hpp"

namespace {

// Trajectory points kept per track, oldest dropped first.
constexpr std::size_t kHistoryLength = 30;

// The frame's boxes moved from the vehicle frame to the world frame.
std::vector<Detection> world_detections(const Frame& frame) {
  const Eigen::Matrix4d& vehicle_to_world = frame.vehicle_to_world;
  const double ego_yaw = vehicle_yaw(vehicle_to_world);
  std::vector<Detection> detections;
  detections.reserve(frame.detections.size());
  for (const Detection& detection : frame.detections) {
    const Box& box = detection.box;
    const Eigen::Vector4d local_center(box.center_x, box.center_y, box.center_z,
                                       1.0);
    const Eigen::Vector4d world_center = vehicle_to_world * local_center;
    Box world_box = box;
    world_box.center_x = world_center.x();
    world_box.center_y = world_center.y();
    world_box.center_z = world_center.z();
    world_box.yaw = wrap_angle(box.yaw + ego_yaw);
    detections.push_back(
        {.object_class = detection.object_class, .box = world_box});
  }
  return detections;
}

void append_history(Track& track) {
  track.history.push_back(track.state.position());
  if (track.history.size() > kHistoryLength)
    track.history.erase(track.history.begin());
}

}  // namespace

Assignment assign(const Eigen::MatrixXd& cost, double gate) {
  // Every gated pair, closest first.
  std::vector<std::tuple<double, int, int>> gated_pairs;
  for (int row = 0; row < cost.rows(); ++row)
    for (int column = 0; column < cost.cols(); ++column)
      if (cost(row, column) <= gate)
        gated_pairs.emplace_back(cost(row, column), row, column);
  std::ranges::sort(gated_pairs);

  Assignment assignment;
  std::vector<bool> row_matched(cost.rows(), false);
  std::vector<bool> column_matched(cost.cols(), false);
  for (const auto& [pair_cost, row, column] : gated_pairs) {
    if (row_matched[row] || column_matched[column]) continue;
    row_matched[row] = true;
    column_matched[column] = true;
    assignment.pairs.emplace_back(row, column);
  }
  for (int row = 0; row < cost.rows(); ++row)
    if (!row_matched[row]) assignment.unmatched_rows.push_back(row);
  for (int column = 0; column < cost.cols(); ++column)
    if (!column_matched[column]) assignment.unmatched_columns.push_back(column);
  return assignment;
}

Tracker::Tracker(TrackerSettings settings)
    : settings_(settings), filter_(settings.noise) {}

void Tracker::step(const Frame& frame) {
  const std::int64_t time_micros = frame.capture_time_micros;
  for (Track& track : tracks_) MotionFilter::advance(track.state, time_micros);

  const std::vector<Detection> detections = world_detections(frame);
  const Eigen::MatrixXd cost = costs(detections);
  const Assignment assignment = assign(cost, settings_.gate_chi_squared);

  for (const auto& [track_index, detection_index] : assignment.pairs)
    update_matched(tracks_[track_index], detections[detection_index].box);
  for (const int track_index : assignment.unmatched_rows)
    tracks_[track_index].consecutive_misses += 1;
  for (const int detection_index : assignment.unmatched_columns)
    tracks_.push_back(new_track(detections[detection_index], time_micros));

  for (Track& track : tracks_) track.status = next_status(track);
  std::erase_if(tracks_, [](const Track& track) {
    return track.status == TrackStatus::Dead;
  });
}

std::vector<Track> Tracker::confirmed_at(std::int64_t time_micros) const {
  std::vector<Track> confirmed;
  for (const Track& track : tracks_) {
    const bool reported = track.status == TrackStatus::Confirmed ||
                          track.status == TrackStatus::Coasting;
    if (!reported) continue;
    Track predicted = track;
    MotionFilter::advance(predicted.state, time_micros);
    confirmed.push_back(std::move(predicted));
  }
  return confirmed;
}

// A class mismatch costs infinity so assign() gates it out, which lets
// one matrix stand in for one matrix per class.
Eigen::MatrixXd Tracker::costs(const std::vector<Detection>& detections) const {
  constexpr double kNoMatch = std::numeric_limits<double>::infinity();
  const auto track_count = static_cast<Eigen::Index>(tracks_.size());
  const auto detection_count = static_cast<Eigen::Index>(detections.size());
  Eigen::MatrixXd cost(track_count, detection_count);
  for (Eigen::Index row = 0; row < track_count; ++row) {
    const Track& track = tracks_[row];
    for (Eigen::Index column = 0; column < detection_count; ++column) {
      const Detection& detection = detections[column];
      const bool same_class = track.object_class == detection.object_class;
      cost(row, column) =
          same_class ? filter_.distance_squared(track.state, detection.box)
                     : kNoMatch;
    }
  }
  return cost;
}

Track Tracker::new_track(const Detection& detection, std::int64_t time_micros) {
  Track track;
  track.track_id = next_track_id_++;
  track.object_class = detection.object_class;
  track.state = filter_.start_state(detection);
  track.state.time_micros = time_micros;
  track.hits = 1;
  append_history(track);
  return track;
}

void Tracker::update_matched(Track& track, const Box& box) const {
  filter_.update(track.state, box);
  track.hits += 1;
  track.consecutive_misses = 0;
  append_history(track);
}

// The whole track life cycle, one branch per row of the state table. A
// tentative track is confirmed after enough hits and dies on any miss; a
// reported track coasts on a miss and dies after a run of misses.
TrackStatus Tracker::next_status(const Track& track) const {
  const bool hit = track.consecutive_misses == 0;
  if (track.status == TrackStatus::Tentative) {
    if (!hit) return TrackStatus::Dead;
    return track.hits >= settings_.hits_to_confirm ? TrackStatus::Confirmed
                                                   : TrackStatus::Tentative;
  }
  if (track.consecutive_misses >= settings_.misses_to_delete)
    return TrackStatus::Dead;
  return hit ? TrackStatus::Confirmed : TrackStatus::Coasting;
}
