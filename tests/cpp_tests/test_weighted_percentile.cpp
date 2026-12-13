/*!
 * Copyright (c) 2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "../../src/objective/regression_objective.hpp"

namespace {

using LightGBM::data_size_t;
using LightGBM::label_t;
using LightGBM::WeightedPercentile;

template <typename T>
T ReferenceWeightedPercentile(const std::vector<T>& vals,
                              const std::vector<label_t>& weights,
                              double alpha) {
  const data_size_t cnt_data = static_cast<data_size_t>(vals.size());
  if (cnt_data <= 1) {
    return vals[0];
  }
  std::vector<data_size_t> sorted_idx(cnt_data);
  for (data_size_t i = 0; i < cnt_data; ++i) {
    sorted_idx[i] = i;
  }
  std::stable_sort(sorted_idx.begin(), sorted_idx.end(),
                   [&](data_size_t a, data_size_t b) {
                     return vals[a] < vals[b];
                   });
  std::vector<double> weighted_cdf(cnt_data);
  weighted_cdf[0] = weights[sorted_idx[0]];
  for (data_size_t i = 1; i < cnt_data; ++i) {
    weighted_cdf[i] = weighted_cdf[i - 1] + weights[sorted_idx[i]];
  }
  const double threshold = weighted_cdf[cnt_data - 1] * alpha;
  size_t pos = static_cast<size_t>(
      std::upper_bound(weighted_cdf.begin(), weighted_cdf.end(), threshold) -
      weighted_cdf.begin());
  pos = std::min(pos, static_cast<size_t>(cnt_data - 1));
  if (pos == 0 || pos == static_cast<size_t>(cnt_data - 1)) {
    return vals[sorted_idx[pos]];
  }
  const T v1 = vals[sorted_idx[pos - 1]];
  const T v2 = vals[sorted_idx[pos]];
  if (weighted_cdf[pos] - weighted_cdf[pos - 1] >= 1.0) {
    return static_cast<T>((threshold - weighted_cdf[pos - 1]) /
                              (weighted_cdf[pos] - weighted_cdf[pos - 1]) *
                              (v2 - v1) +
                          v1);
  }
  return static_cast<T>(v1);
}

template <typename T>
void ExpectBitIdentical(const std::vector<T>& vals,
                        const std::vector<label_t>& weights,
                        double alpha) {
  const T expected = ReferenceWeightedPercentile(vals, weights, alpha);
  const T actual = WeightedPercentile<T>(
      [&](data_size_t i) { return vals[i]; },
      [&](data_size_t i) { return weights[i]; },
      static_cast<data_size_t>(vals.size()), alpha);
  if (std::isnan(expected)) {
    EXPECT_TRUE(std::isnan(actual));
  } else {
    EXPECT_EQ(0, std::memcmp(&expected, &actual, sizeof(T)))
        << "expected=" << expected << ", actual=" << actual
        << ", size=" << vals.size() << ", alpha=" << alpha;
  }
}

TEST(WeightedPercentile, MatchesReferenceAcrossSizesAndAlphas) {
  std::mt19937 rng(12345);
  std::normal_distribution<double> val_dist(0.0, 25.0);
  std::uniform_real_distribution<double> wt_dist(0.05, 3.0);

  const std::vector<int> sizes = {1, 2, 3, 17, 128, 255, 256, 257, 1024, 4096};
  const std::vector<double> alphas = {0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0};

  for (int n : sizes) {
    std::vector<double> dvals(n);
    std::vector<label_t> fvals(n);
    std::vector<label_t> weights(n);
    for (int i = 0; i < n; ++i) {
      dvals[i] = val_dist(rng);
      fvals[i] = static_cast<label_t>(dvals[i]);
      weights[i] = static_cast<label_t>(wt_dist(rng));
    }
    for (double alpha : alphas) {
      ExpectBitIdentical(dvals, weights, alpha);
      ExpectBitIdentical(fvals, weights, alpha);
    }
  }
}

TEST(WeightedPercentile, PreservesSignedZeroAndTieOrder) {
  const int n = 300;
  std::vector<double> dvals(n);
  std::vector<label_t> fvals(n);
  std::vector<label_t> weights(n);
  for (int i = 0; i < n; ++i) {
    dvals[i] = (i % 2 == 0) ? 0.0 : -0.0;
    fvals[i] = (i % 2 == 0) ? 0.0f : -0.0f;
    weights[i] = (i % 3 == 0) ? 2.5f : 0.25f;
  }
  for (double alpha : {0.0, 0.1, 0.5, 0.9, 1.0}) {
    ExpectBitIdentical(dvals, weights, alpha);
    ExpectBitIdentical(fvals, weights, alpha);
  }
}

TEST(WeightedPercentile, HandlesSpecialValuesAndZeroWeights) {
  std::mt19937 rng(7);
  const std::vector<double> special = {
      -std::numeric_limits<double>::infinity(),
      -std::numeric_limits<double>::max(),
      -1e100,
      -1.0,
      -std::numeric_limits<double>::min(),
      -std::numeric_limits<double>::denorm_min(),
      -0.0,
      0.0,
      std::numeric_limits<double>::denorm_min(),
      std::numeric_limits<double>::min(),
      1.0,
      1e100,
      std::numeric_limits<double>::max(),
      std::numeric_limits<double>::infinity()};
  const int n = 512;
  std::vector<double> vals(n);
  std::vector<label_t> weights(n);
  for (int i = 0; i < n; ++i) {
    vals[i] = special[rng() % special.size()];
    weights[i] = (i % 5 == 0)
                     ? static_cast<label_t>(0.0)
                     : static_cast<label_t>(std::pow(10.0, static_cast<int>(rng() % 9) - 4));
  }
  for (double alpha : {0.0, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0}) {
    ExpectBitIdentical(vals, weights, alpha);
  }

  // All-zero weights
  std::vector<label_t> zero_weights(n, static_cast<label_t>(0.0));
  ExpectBitIdentical(vals, zero_weights, 0.5);

  // NaN fallback path
  vals[200] = std::numeric_limits<double>::quiet_NaN();
  ExpectBitIdentical(vals, weights, 0.5);
}

TEST(WeightedPercentile, KnownAnalyticalMedian) {
  std::vector<double> y = {2.0, 3.0, 4.0, 5.0};
  std::vector<label_t> w = {4.0f, 3.0f, 2.0f, 1.0f};
  const double res = WeightedPercentile<double>(
      [&](data_size_t i) { return y[i]; },
      [&](data_size_t i) { return w[i]; },
      static_cast<data_size_t>(y.size()), 0.5);
  EXPECT_DOUBLE_EQ(2.0 + 1.0 / 3.0, res);
}

}  // namespace
