#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <filesystem>
#include <mcap/internal.hpp>
#include <mcap/writer.hpp>
#include <mcap/writer.inl>
#include <stdexcept>
#include <string>
#include "log.hpp"
#include "tracker.pb.h"

using namespace std;

static void write(mcap::McapWriter& writer, int channel, const string& bytes) {
  mcap::Message message;
  message.channelId = channel;
  message.logTime = message.publishTime = channel;
  message.data = reinterpret_cast<const std::byte*>(bytes.data());
  message.dataSize = bytes.size();
  REQUIRE(writer.write(message).ok());
}

static string log_with_pose_numbers(int count) {
  const string path =
      filesystem::temp_directory_path() / "tracker_test_damaged.mcap";
  mcap::McapWriter writer;
  REQUIRE(writer.open(path, mcap::McapWriterOptions("")).ok());
  mcap::Channel segment("/segment", "protobuf", 0);
  mcap::Channel frames("/frames", "protobuf", 0);
  writer.addChannel(segment);
  writer.addChannel(frames);
  tracker::Frame frame;
  for (int index = 0; index < count; ++index) frame.add_vehicle_to_world(1.0);
  write(writer, segment.id, tracker::Segment().SerializeAsString());
  write(writer, frames.id, frame.SerializeAsString());
  writer.close();
  return path;
}

TEST_CASE("a frame without a full vehicle pose is refused") {
  const int count = GENERATE(0, 5);
  SegmentReader reader(log_with_pose_numbers(count));
  REQUIRE_THROWS_WITH(reader.next_frame(),
                      Catch::Matchers::ContainsSubstring("16 numbers"));
}

TEST_CASE("a frame with a full vehicle pose is read") {
  SegmentReader reader(log_with_pose_numbers(16));
  REQUIRE(reader.next_frame().has_value());
}
