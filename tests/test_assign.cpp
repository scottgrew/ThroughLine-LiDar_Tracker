// Checks that assign() matches closest pairs first, never past the gate,
// and uses each row and column at most once.

#include <catch2/catch_test_macros.hpp>

#include <limits>
#include <random>
#include <set>
#include <utility>
#include <vector>
#include "tracker.hpp"

namespace {

// Sizes of the randomised check; a fifth of the cells are unreachable to
// exercise the gate.
constexpr int kTrialCount = 200;
constexpr int kMaxGridSide = 6;
constexpr double kUnreachableFraction = 0.2;
constexpr double kGate = 8.0;

}  // namespace

// Track 0 is closest to box 0, so it takes it even though that leaves
// track 1 only box 1, which is past the gate: the known cost of matching
// closest first.
TEST_CASE("assign takes the closest pair first") {
  Eigen::MatrixXd cost(2, 2);
  cost << 1.0, 2.0, 1.5, 9.0;
  const Assignment assignment = assign(cost, kGate);
  REQUIRE(assignment.pairs == std::vector<std::pair<int, int>>{{0, 0}});
  REQUIRE(assignment.unmatched_rows == std::vector<int>{1});
  REQUIRE(assignment.unmatched_columns == std::vector<int>{1});
}

TEST_CASE("assign never pairs past the gate and uses each side once") {
  std::mt19937_64 generator(1);
  std::uniform_int_distribution<int> dimension_draw(1, kMaxGridSide);
  std::uniform_real_distribution<double> cost_draw(0.0, 10.0);
  std::uniform_real_distribution<double> unreachable_draw(0.0, 1.0);

  for (int trial = 0; trial < kTrialCount; ++trial) {
    const int row_count = dimension_draw(generator);
    const int column_count = dimension_draw(generator);
    Eigen::MatrixXd cost(row_count, column_count);
    for (int row = 0; row < row_count; ++row)
      for (int column = 0; column < column_count; ++column)
        cost(row, column) = unreachable_draw(generator) < kUnreachableFraction
                                ? std::numeric_limits<double>::infinity()
                                : cost_draw(generator);

    const Assignment assignment = assign(cost, kGate);
    std::set<int> rows;
    std::set<int> columns;
    for (const auto& [row, column] : assignment.pairs) {
      REQUIRE(cost(row, column) <= kGate);
      REQUIRE(rows.insert(row).second);
      REQUIRE(columns.insert(column).second);
    }
    REQUIRE(rows.size() + assignment.unmatched_rows.size() ==
            static_cast<std::size_t>(row_count));
    REQUIRE(columns.size() + assignment.unmatched_columns.size() ==
            static_cast<std::size_t>(column_count));
    // Nothing left unmatched could still have been paired within the gate.
    for (const int row : assignment.unmatched_rows)
      for (const int column : assignment.unmatched_columns)
        REQUIRE(cost(row, column) > kGate);
  }
}
