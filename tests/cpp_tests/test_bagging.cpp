/*!
 * Copyright (c) 2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>
#include <LightGBM/c_api.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

namespace {

void VerifyTrainingScoresMatchFreshPredictions(bool bagging_by_query,
                                               double bagging_fraction,
                                               int bagging_freq,
                                               int num_rounds,
                                               int num_threads) {
  std::mt19937 rng(42);
  std::normal_distribution<double> dist(0.0, 1.0);

  std::vector<int32_t> groups;
  groups.reserve(40);
  int32_t num_rows = 0;
  for (int i = 0; i < 20; ++i) {
    groups.push_back(8);
    groups.push_back(12);
    num_rows += 20;
  }

  const int32_t num_cols = 3;
  std::vector<double> features(static_cast<size_t>(num_rows) * num_cols);
  std::vector<float> labels(num_rows);
  for (int32_t r = 0; r < num_rows; ++r) {
    for (int32_t c = 0; c < num_cols; ++c) {
      features[static_cast<size_t>(r) * num_cols + c] = dist(rng);
    }
    labels[r] = features[static_cast<size_t>(r) * num_cols] > 0.0 ? 1.0f : 0.0f;
  }

  DatasetHandle dataset = nullptr;
  const char* dataset_params = "min_data_in_leaf=5 force_col_wise=true verbosity=-1";
  ASSERT_EQ(0, LGBM_DatasetCreateFromMat(features.data(), C_API_DTYPE_FLOAT64, num_rows, num_cols,
                                         1, dataset_params, nullptr, &dataset));
  ASSERT_EQ(0, LGBM_DatasetSetField(dataset, "label", labels.data(), num_rows, C_API_DTYPE_FLOAT32));
  ASSERT_EQ(0, LGBM_DatasetSetField(dataset, "group", groups.data(),
                                    static_cast<int>(groups.size()), C_API_DTYPE_INT32));

  std::string params =
      "objective=lambdarank metric=None num_threads=" + std::to_string(num_threads) +
      " min_data_in_leaf=5 bagging_freq=" + std::to_string(bagging_freq) +
      " bagging_fraction=" + std::to_string(bagging_fraction) +
      " bagging_by_query=" + (bagging_by_query ? "true" : "false") +
      " force_col_wise=true seed=42 verbosity=-1";

  BoosterHandle booster = nullptr;
  ASSERT_EQ(0, LGBM_BoosterCreate(dataset, params.c_str(), &booster));

  int is_finished = 0;
  for (int iter = 0; iter < num_rounds; ++iter) {
    ASSERT_EQ(0, LGBM_BoosterUpdateOneIter(booster, &is_finished));
    ASSERT_EQ(0, is_finished);

    std::vector<double> train_scores(num_rows, 0.0);
    int64_t train_out_len = 0;
    ASSERT_EQ(0, LGBM_BoosterGetPredict(booster, 0, &train_out_len, train_scores.data()));
    ASSERT_EQ(num_rows, train_out_len);

    std::vector<double> fresh_scores(num_rows, 0.0);
    int64_t fresh_out_len = 0;
    ASSERT_EQ(0, LGBM_BoosterPredictForMat(booster, features.data(), C_API_DTYPE_FLOAT64,
                                           num_rows, num_cols, 1, C_API_PREDICT_RAW_SCORE,
                                           0, -1, "num_threads=1", &fresh_out_len,
                                           fresh_scores.data()));
    ASSERT_EQ(num_rows, fresh_out_len);

    double max_abs_diff = 0.0;
    for (int32_t r = 0; r < num_rows; ++r) {
      max_abs_diff = std::max(max_abs_diff, std::fabs(train_scores[r] - fresh_scores[r]));
    }
    EXPECT_LT(max_abs_diff, 1e-12)
        << "Mismatch at iter=" << iter
        << " bagging_by_query=" << bagging_by_query
        << " bagging_fraction=" << bagging_fraction
        << " bagging_freq=" << bagging_freq;
  }

  ASSERT_EQ(0, LGBM_BoosterFree(booster));
  ASSERT_EQ(0, LGBM_DatasetFree(dataset));
}

TEST(BaggingByQuery, TrainingScoresMatchFreshPredictions) {
  // OOB score updater path (is_use_subset_ == false when bagging_fraction / bagging_freq > 0.5)
  VerifyTrainingScoresMatchFreshPredictions(true, 0.8, 1, 5, 1);
  VerifyTrainingScoresMatchFreshPredictions(true, 0.8, 1, 5, 4);
  // Multi-iteration reuse of the same query bag (bagging_freq > 1)
  VerifyTrainingScoresMatchFreshPredictions(true, 0.8, 2, 5, 1);
  // Subset path (is_use_subset_ == true when bagging_fraction / bagging_freq <= 0.5)
  VerifyTrainingScoresMatchFreshPredictions(true, 0.4, 1, 5, 1);
  // Controls without query bagging
  VerifyTrainingScoresMatchFreshPredictions(false, 1.0, 0, 5, 1);
  VerifyTrainingScoresMatchFreshPredictions(false, 0.8, 1, 5, 1);
}

}  // namespace
