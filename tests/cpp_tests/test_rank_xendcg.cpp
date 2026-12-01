/*!
 * Copyright (c) 2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "../include/LightGBM/utils/common.h"
#include "../../src/objective/rank_objective.hpp"

namespace {

class RankXENDCGForTest : public LightGBM::RankXENDCG {
 public:
  RankXENDCGForTest() : LightGBM::RankXENDCG(std::vector<std::string>()) {
    rands_.emplace_back(seed_);
  }
};

// Host copy of the exp-then-normalize scratch the global-memory kernel used
// when it stored rho in score_t (float). The sum stays in double, matching
// that kernel; only the stored probability is rounded to float.
void SoftmaxStoredAsFloat(const double* scores, float* rho, int len) {
  double max_score = scores[0];
  for (int i = 1; i < len; ++i) {
    max_score = std::max(scores[i], max_score);
  }
  double sum_exp = 0.0;
  for (int i = 0; i < len; ++i) {
    const double exp_value = std::exp(scores[i] - max_score);
    rho[i] = static_cast<float>(exp_value);
    sum_exp += exp_value;
  }
  for (int i = 0; i < len; ++i) {
    rho[i] = static_cast<float>(static_cast<double>(rho[i]) / sum_exp);
  }
}

}  // namespace

// CPU contract for the early exit shared with the CUDA kernels:
// groups of 0 or 1 rows are cleared on [0, cnt) and must not touch the next row.
TEST(RankXENDCG, EmptyAndSingleItemQueriesDoNotWritePastTheGroup) {
  RankXENDCGForTest objective;
  LightGBM::score_t gradients[2] = {3.5f, 8.5f};
  LightGBM::score_t hessians[2] = {4.5f, 9.5f};

  objective.GetGradientsForOneQuery(0, 0, nullptr, nullptr, gradients, hessians);
  EXPECT_FLOAT_EQ(gradients[0], 3.5f);
  EXPECT_FLOAT_EQ(gradients[1], 8.5f);
  EXPECT_FLOAT_EQ(hessians[0], 4.5f);
  EXPECT_FLOAT_EQ(hessians[1], 9.5f);

  const LightGBM::label_t label = 1.0f;
  const double score = 0.25;
  objective.GetGradientsForOneQuery(0, 1, &label, &score, gradients, hessians);
  EXPECT_FLOAT_EQ(gradients[0], 0.0f);
  EXPECT_FLOAT_EQ(hessians[0], 0.0f);
  EXPECT_FLOAT_EQ(gradients[1], 8.5f);
  EXPECT_FLOAT_EQ(hessians[1], 9.5f);
}

// A query longer than the shared-memory cutoff, with one score far above the rest.
// Double rho stays strictly below 1. Rounding that probability to float makes it 1,
// so (1 - rho) in float is 0 and the rank_xendcg denominator is unusable.
TEST(RankXENDCG, DominantScoreSoftmaxStaysBelowOneInDouble) {
  constexpr int kNumItems = 2050;
  std::vector<double> scores(kNumItems, 0.0);
  scores[0] = 25.0;

  std::vector<double> rho(kNumItems);
  LightGBM::Common::Softmax(scores.data(), rho.data(), kNumItems);
  ASSERT_LT(rho[0], 1.0);
  EXPECT_GT(1.0 - rho[0], 0.0);
  EXPECT_TRUE(std::isfinite(1.0 / (1.0 - rho[0])));

  std::vector<float> rho_as_score_t(kNumItems);
  SoftmaxStoredAsFloat(scores.data(), rho_as_score_t.data(), kNumItems);
  EXPECT_EQ(rho_as_score_t[0], 1.0f);
  EXPECT_EQ(1.0f - rho_as_score_t[0], 0.0f);

  std::vector<LightGBM::label_t> labels(kNumItems, 0.0f);
  labels[0] = 2.0f;
  std::vector<LightGBM::score_t> gradients(kNumItems, 1.0f);
  std::vector<LightGBM::score_t> hessians(kNumItems, 1.0f);
  RankXENDCGForTest objective;
  objective.GetGradientsForOneQuery(
      0, kNumItems, labels.data(), scores.data(), gradients.data(), hessians.data());
  for (int i = 0; i < kNumItems; ++i) {
    EXPECT_TRUE(std::isfinite(gradients[i])) << "gradient " << i;
    EXPECT_TRUE(std::isfinite(hessians[i])) << "hessian " << i;
  }
}
