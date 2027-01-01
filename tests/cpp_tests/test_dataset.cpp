/*!
 * Copyright (c) 2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>

#include <LightGBM/dataset.h>

#include <memory>
#include <vector>

TEST(Dataset, BundlingWithNoLocalSampleColumns) {
  const int num_rows = 20;
  double value = 1.0;
  std::vector<std::unique_ptr<LightGBM::BinMapper>> bin_mappers;
  bin_mappers.emplace_back(new LightGBM::BinMapper());
  bin_mappers.back()->FindBin(&value, 1, num_rows, 255, 1, 1, false,
                              LightGBM::BinType::NumericalBin, false, false, {});
  ASSERT_FALSE(bin_mappers.back()->is_trivial());

  LightGBM::Config config;
  config.enable_bundle = true;
  config.is_enable_sparse = true;
  LightGBM::Dataset dataset(num_rows);
  // A worker can receive a useful bin mapper while its local sample arrays are empty.
  dataset.Construct(&bin_mappers, 1, {{}}, nullptr, nullptr, nullptr, 0, num_rows, config);

  EXPECT_EQ(dataset.num_features(), 1);
  EXPECT_EQ(dataset.num_feature_groups(), 1);
}

TEST(Metadata, ClearQueryWeightsWhenWeightsOrGroupsAreRemoved) {
  LightGBM::Metadata metadata;
  metadata.Init(4, NO_SPECIFIC, NO_SPECIFIC);
  const LightGBM::label_t weights[] = {8, 10, 1, 1};
  const LightGBM::data_size_t groups[] = {2, 2};
  metadata.SetWeights(weights, 4);
  metadata.SetQuery(groups, 2);
  ASSERT_EQ(metadata.num_queries(), 2);
  ASSERT_NE(metadata.query_weights(), nullptr);
  EXPECT_EQ(metadata.query_weights()[0], 9);
  EXPECT_EQ(metadata.query_weights()[1], 1);

  metadata.SetWeights(nullptr, 0);
  EXPECT_EQ(metadata.weights(), nullptr);
  EXPECT_EQ(metadata.query_weights(), nullptr);

  metadata.SetWeights(weights, 4);
  ASSERT_NE(metadata.query_weights(), nullptr);
  metadata.SetQuery(nullptr, 0);
  EXPECT_EQ(metadata.query_boundaries(), nullptr);
  EXPECT_EQ(metadata.query_weights(), nullptr);
}
