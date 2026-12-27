// Checks what Tracker::step does with the detector's score.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <vector>
#include "tracker.hpp"

using namespace std;

constexpr int kFrameCount = 10;
constexpr int64_t kFrameMicros = 100'000;

// Reported tracks after a parked car's box is seen in every frame.
static size_t reported_tracks(bool low_score) {
  Tracker tracker{TrackerSettings{}};
  for (int index = 0; index < kFrameCount; ++index) {
    Frame frame;
    frame.capture_time_micros = index * kFrameMicros;
    frame.detections.push_back({.object_class = ObjectClass::Vehicle,
                                .box = {.center_x = 10.0},
                                .low_score = low_score});
    tracker.step(frame);
  }
  return tracker.confirmed_at((kFrameCount - 1) * kFrameMicros).size();
}

static Detection car_at(double x, bool low_score) {
  return {.object_class = ObjectClass::Vehicle,
          .box = {.center_x = x},
          .low_score = low_score};
}

using Boxes = vector<Detection>;

static vector<Track> scan(Tracker& tracker, int index, const Boxes& boxes) {
  Frame frame;
  frame.capture_time_micros = index * kFrameMicros;
  frame.detections = boxes;
  tracker.step(frame);
  return tracker.confirmed_at(frame.capture_time_micros);
}

TEST_CASE("low-score boxes never start a track") {
  REQUIRE(reported_tracks(false) == 1);
  REQUIRE(reported_tracks(true) == 0);
}

TEST_CASE("low-score boxes keep a confirmed track going") {
  Tracker tracker{TrackerSettings{}};
  for (int index = 0; index < 3; ++index)
    scan(tracker, index, {car_at(10.0, false)});
  for (int index = 3; index < 13; ++index) {
    const auto tracks = scan(tracker, index, {car_at(10.0, true)});
    REQUIRE(tracks.size() == 1);
    REQUIRE(tracks[0].status == TrackStatus::Confirmed);
  }
}

TEST_CASE("a strong box matches before a closer low-score box") {
  Tracker tracker{TrackerSettings{}};
  for (int index = 0; index < 3; ++index)
    scan(tracker, index, {car_at(10.0, false)});
  vector<Track> tracks;
  for (int index = 3; index < 23; ++index)
    tracks = scan(tracker, index, {car_at(10.0, true), car_at(10.3, false)});
  REQUIRE(tracks.size() == 1);
  REQUIRE(tracks[0].state.position().x() > 10.25);
}

static Detection scored_car(double score) {
  return {.object_class = ObjectClass::Vehicle,
          .box = {.center_x = 10.0},
          .score = score};
}

TEST_CASE("a track starts with its first box's score") {
  TrackerSettings settings;
  settings.hits_to_confirm = 1;
  Tracker tracker{settings};
  const auto tracks = scan(tracker, 0, {scored_car(0.9)});
  REQUIRE(tracks.size() == 1);
  REQUIRE(tracks[0].score == Catch::Approx(0.9));
}

TEST_CASE("a track's score moves 0.3 of the way to each new box's score") {
  Tracker tracker{TrackerSettings{}};
  scan(tracker, 0, {scored_car(0.9)});
  scan(tracker, 1, {scored_car(0.9)});
  const auto tracks = scan(tracker, 2, {scored_car(0.4)});
  REQUIRE(tracks.size() == 1);
  REQUIRE(tracks[0].score == Catch::Approx(0.75));
}

TEST_CASE("a car is reported from its first box") {
  Tracker tracker{TrackerSettings{}};
  REQUIRE(scan(tracker, 0, {scored_car(0.9)}).size() == 1);
}

TEST_CASE("an unseen car isn't reported, and keeps its ID when it returns") {
  Tracker tracker{TrackerSettings{}};
  const auto before = scan(tracker, 0, {scored_car(0.9)});
  REQUIRE(before.size() == 1);
  REQUIRE(scan(tracker, 1, {}).empty());
  const auto after = scan(tracker, 2, {scored_car(0.9)});
  REQUIRE(after.size() == 1);
  REQUIRE(after[0].track_id == before[0].track_id);
}

TEST_CASE("a track's score falls by a fifth on a miss") {
  Tracker tracker{TrackerSettings{}};
  scan(tracker, 0, {scored_car(0.9)});
  scan(tracker, 1, {});
  const auto tracks = scan(tracker, 2, {scored_car(0.9)});
  REQUIRE(tracks.size() == 1);
  REQUIRE(tracks[0].score == Catch::Approx(0.774));
}

TEST_CASE("a low-score box doesn't count as a miss") {
  Tracker tracker{TrackerSettings{}};
  scan(tracker, 0, {scored_car(0.9)});
  Detection weak = scored_car(0.4);
  weak.low_score = true;
  const auto tracks = scan(tracker, 1, {weak});
  REQUIRE(tracks.size() == 1);
  REQUIRE(tracks[0].score == Catch::Approx(0.75));
}
