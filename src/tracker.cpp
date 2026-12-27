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

using namespace std;

// Trajectory points kept per track, oldest dropped first.
constexpr size_t kHistoryLength = 30;

static vector<Detection> world_detections(const Frame& frame, bool low_score) {
  const Eigen::Matrix4d& vehicle_to_world = frame.vehicle_to_world;
  const double ego_yaw = vehicle_yaw(vehicle_to_world);
  vector<Detection> detections;
  detections.reserve(frame.detections.size());
  for (const Detection& detection : frame.detections) {
    if (detection.low_score != low_score) continue;
    const Box& box = detection.box;
    const Eigen::Vector4d local_center(box.center_x, box.center_y, box.center_z,
                                       1.0);
    const Eigen::Vector4d world_center = vehicle_to_world * local_center;
    Box world_box = box;
    world_box.center_x = world_center.x();
    world_box.center_y = world_center.y();
    world_box.center_z = world_center.z();
    world_box.yaw = wrap_angle(box.yaw + ego_yaw);
    Detection world_detection = detection;
    world_detection.box = world_box;
    detections.push_back(world_detection);
  }
  return detections;
}

static void append_history(Track& track) {
  track.history.push_back(track.state.position());
  if (track.history.size() > kHistoryLength)
    track.history.erase(track.history.begin());
}

Assignment assign(const Eigen::MatrixXd& cost, double gate) {
  // Every gated pair, closest first.
  vector<tuple<double, int, int>> gated_pairs;
  for (int row = 0; row < cost.rows(); ++row)
    for (int column = 0; column < cost.cols(); ++column)
      if (cost(row, column) <= gate)
        gated_pairs.emplace_back(cost(row, column), row, column);
  ranges::sort(gated_pairs);

  Assignment assignment;
  vector<bool> row_matched(cost.rows(), false);
  vector<bool> column_matched(cost.cols(), false);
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
  const int64_t time_micros = frame.capture_time_micros;
  for (Track& track : tracks_) MotionFilter::advance(track.state, time_micros);

  const vector<Detection> detections = world_detections(frame, false);
  const Eigen::MatrixXd cost = costs(detections);
  const Assignment assignment = assign(cost, settings_.gate_chi_squared);

  for (const auto& [track_index, detection_index] : assignment.pairs)
    update_matched(tracks_[track_index], detections[detection_index]);
  for (const int track_index : assignment.unmatched_rows)
    tracks_[track_index].consecutive_misses += 1;

  const vector<Detection> weak = world_detections(frame, true);
  Eigen::MatrixXd weak_cost = costs(weak);
  for (const auto& [track_index, detection_index] : assignment.pairs)
    weak_cost.row(track_index).setConstant(numeric_limits<double>::infinity());

  const Assignment weak_assignment =
      assign(weak_cost, settings_.gate_chi_squared);
  for (const auto& [track_index, detection_index] : weak_assignment.pairs)
    update_matched(tracks_[track_index], weak[detection_index]);

  for (const int detection_index : assignment.unmatched_columns)
    tracks_.push_back(new_track(detections[detection_index], time_micros));

  for (Track& track : tracks_) {
    if (track.consecutive_misses > 0)
      track.score *= 1.0 - settings_.score_drop_on_miss;
    track.status = next_status(track);
  }
  erase_if(tracks_, [](const Track& track) {
    return track.status == TrackStatus::Dead;
  });
}

vector<Track> Tracker::confirmed_at(int64_t time_micros) const {
  vector<Track> confirmed;
  for (const Track& track : tracks_) {
    if (track.status != TrackStatus::Confirmed) continue;
    Track predicted = track;
    MotionFilter::advance(predicted.state, time_micros);
    confirmed.push_back(std::move(predicted));
  }
  return confirmed;
}

// A class mismatch costs infinity so assign() gates it out, which lets
// one matrix stand in for one matrix per class.
Eigen::MatrixXd Tracker::costs(const vector<Detection>& detections) const {
  constexpr double kNoMatch = numeric_limits<double>::infinity();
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

Track Tracker::new_track(const Detection& detection, int64_t time_micros) {
  Track track;
  track.track_id = next_track_id_++;
  track.object_class = detection.object_class;
  track.state = filter_.start_state(detection);
  track.state.time_micros = time_micros;
  track.hits = 1;
  track.score = detection.score;
  append_history(track);
  return track;
}

void Tracker::update_matched(Track& track, const Detection& detection) const {
  filter_.update(track.state, detection.box);
  track.hits += 1;
  track.score += settings_.score_blend * (detection.score - track.score);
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
