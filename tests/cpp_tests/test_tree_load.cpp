/*!
 * Copyright (c) 2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>
#include <LightGBM/c_api.h>

#include <string>
#include <vector>

namespace {

std::string MakeBaseModel(const std::string& tree_body) {
  return
      "tree\n"
      "version=v4\n"
      "num_class=1\n"
      "num_tree_per_iteration=1\n"
      "label_index=0\n"
      "max_feature_idx=1\n"
      "objective=regression\n"
      "feature_names=Column_0 Column_1\n"
      "feature_infos=[0:1] [0:1]\n"
      "\n"
      "Tree=0\n" +
      tree_body +
      "\nend of trees\n";
}

void ExpectModelRejected(const std::string& model_str) {
  int num_iterations = 0;
  BoosterHandle booster = nullptr;
  const int res = LGBM_BoosterLoadModelFromString(model_str.c_str(), &num_iterations, &booster);
  EXPECT_EQ(-1, res) << "Expected malformed tree model to be rejected";
  if (booster != nullptr) {
    LGBM_BoosterFree(booster);
  }
}

void ExpectModelAcceptedAndPredicts(const std::string& model_str,
                                    const std::vector<double>& row,
                                    double expected) {
  int num_iterations = 0;
  BoosterHandle booster = nullptr;
  ASSERT_EQ(0, LGBM_BoosterLoadModelFromString(model_str.c_str(), &num_iterations, &booster))
      << LGBM_GetLastError();
  ASSERT_EQ(1, num_iterations);
  double out = 0.0;
  int64_t out_len = 0;
  ASSERT_EQ(0, LGBM_BoosterPredictForMat(booster, row.data(), C_API_DTYPE_FLOAT64,
                                         1, static_cast<int32_t>(row.size()), 1,
                                         C_API_PREDICT_RAW_SCORE, 0, -1, "num_threads=1",
                                         &out_len, &out));
  ASSERT_EQ(1, out_len);
  EXPECT_DOUBLE_EQ(expected, out);
  ASSERT_EQ(0, LGBM_BoosterFree(booster));
}

TEST(TreeModelValidation, ValidNumericAndCategoricalTreesLoadAndPredict) {
  const std::string numeric_model = MakeBaseModel(
      "num_leaves=3\n"
      "num_cat=0\n"
      "split_feature=0 1\n"
      "threshold=0.5 0.5\n"
      "decision_type=2 2\n"
      "left_child=1 -1\n"
      "right_child=-2 -3\n"
      "leaf_value=1.0 2.0 3.0\n");
  ExpectModelAcceptedAndPredicts(numeric_model, {0.2, 0.2}, 1.0);
  ExpectModelAcceptedAndPredicts(numeric_model, {0.2, 0.8}, 3.0);
  ExpectModelAcceptedAndPredicts(numeric_model, {0.8, 0.2}, 2.0);

  const std::string cat_model = MakeBaseModel(
      "num_leaves=2\n"
      "num_cat=1\n"
      "split_feature=0\n"
      "threshold=0\n"
      "decision_type=1\n"
      "left_child=-1\n"
      "right_child=-2\n"
      "leaf_value=10.0 20.0\n"
      "cat_boundaries=0 1\n"
      "cat_threshold=2\n");
  // bit 1 (value 2) matches category 1 -> left child (~(-1) == 0 -> 10.0)
  ExpectModelAcceptedAndPredicts(cat_model, {1.0, 0.0}, 10.0);
  ExpectModelAcceptedAndPredicts(cat_model, {2.0, 0.0}, 20.0);
}

TEST(TreeModelValidation, RejectsOutOfRangeChildNodeIndices) {
  // Positive out-of-range right_child (issue #7438)
  ExpectModelRejected(MakeBaseModel(
      "num_leaves=3\n"
      "num_cat=0\n"
      "split_feature=0 1\n"
      "threshold=0.5 0.5\n"
      "decision_type=2 2\n"
      "left_child=1 -1\n"
      "right_child=999999 -3\n"
      "leaf_value=1.0 2.0 3.0\n"));

  // Positive child equal to num_leaves - 1 (off-by-one OOB)
  ExpectModelRejected(MakeBaseModel(
      "num_leaves=3\n"
      "num_cat=0\n"
      "split_feature=0 1\n"
      "threshold=0.5 0.5\n"
      "decision_type=2 2\n"
      "left_child=2 -1\n"
      "right_child=-2 -3\n"
      "leaf_value=1.0 2.0 3.0\n"));

  // Negative child encoding leaf index >= num_leaves
  ExpectModelRejected(MakeBaseModel(
      "num_leaves=2\n"
      "num_cat=0\n"
      "split_feature=0\n"
      "threshold=0.5\n"
      "decision_type=2\n"
      "left_child=-1\n"
      "right_child=-100\n"
      "leaf_value=1.0 2.0\n"));
}

TEST(TreeModelValidation, RejectsCyclicChildNodeIndices) {
  // Self-loop on root
  ExpectModelRejected(MakeBaseModel(
      "num_leaves=2\n"
      "num_cat=0\n"
      "split_feature=0\n"
      "threshold=0.5\n"
      "decision_type=2\n"
      "left_child=0\n"
      "right_child=-1\n"
      "leaf_value=1.0 2.0\n"));

  // 2-node cycle 0 -> 1 -> 0
  ExpectModelRejected(MakeBaseModel(
      "num_leaves=3\n"
      "num_cat=0\n"
      "split_feature=0 1\n"
      "threshold=0.5 0.5\n"
      "decision_type=2 2\n"
      "left_child=1 0\n"
      "right_child=-1 -2\n"
      "leaf_value=1.0 2.0 3.0\n"));
}

TEST(TreeModelValidation, RejectsInvalidCategoricalThresholdAndBoundaries) {
  // Categorical threshold >= num_cat (issue #7437)
  ExpectModelRejected(MakeBaseModel(
      "num_leaves=2\n"
      "num_cat=1\n"
      "split_feature=0\n"
      "threshold=999999\n"
      "decision_type=1\n"
      "left_child=-1\n"
      "right_child=-2\n"
      "leaf_value=10.0 20.0\n"
      "cat_boundaries=0 1\n"
      "cat_threshold=2\n"));

  // Categorical threshold negative
  ExpectModelRejected(MakeBaseModel(
      "num_leaves=2\n"
      "num_cat=1\n"
      "split_feature=0\n"
      "threshold=-1\n"
      "decision_type=1\n"
      "left_child=-1\n"
      "right_child=-2\n"
      "leaf_value=10.0 20.0\n"
      "cat_boundaries=0 1\n"
      "cat_threshold=2\n"));

  // Categorical threshold NaN
  ExpectModelRejected(MakeBaseModel(
      "num_leaves=2\n"
      "num_cat=1\n"
      "split_feature=0\n"
      "threshold=nan\n"
      "decision_type=1\n"
      "left_child=-1\n"
      "right_child=-2\n"
      "leaf_value=10.0 20.0\n"
      "cat_boundaries=0 1\n"
      "cat_threshold=2\n"));

  // Categorical node when num_cat == 0
  ExpectModelRejected(MakeBaseModel(
      "num_leaves=2\n"
      "num_cat=0\n"
      "split_feature=0\n"
      "threshold=0\n"
      "decision_type=1\n"
      "left_child=-1\n"
      "right_child=-2\n"
      "leaf_value=10.0 20.0\n"));

  // Decreasing cat_boundaries
  ExpectModelRejected(MakeBaseModel(
      "num_leaves=2\n"
      "num_cat=2\n"
      "split_feature=0\n"
      "threshold=0\n"
      "decision_type=1\n"
      "left_child=-1\n"
      "right_child=-2\n"
      "leaf_value=10.0 20.0\n"
      "cat_boundaries=0 2 1\n"
      "cat_threshold=1\n"));

  // Negative split_feature
  ExpectModelRejected(MakeBaseModel(
      "num_leaves=2\n"
      "num_cat=0\n"
      "split_feature=-1\n"
      "threshold=0.5\n"
      "decision_type=2\n"
      "left_child=-1\n"
      "right_child=-2\n"
      "leaf_value=1.0 2.0\n"));
}

}  // namespace
