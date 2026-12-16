/*!
 * Copyright (c) 2022-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2022-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>
#include <testutils.h>
#include <LightGBM/utils/byte_buffer.h>
#include <LightGBM/utils/log.h>
#include <LightGBM/c_api.h>
#include <LightGBM/dataset.h>
#include <LightGBM/tree.h>

#include <iostream>
#include <string>

using LightGBM::ByteBuffer;
using LightGBM::Dataset;
using LightGBM::Log;
using LightGBM::TestUtils;

TEST(Serialization, LoadedTreePreservesChildIndices) {
  for (int leaves : {32768, 32769}) {
    // Number a complete tree in heap order, then encode its leaves as ~leaf_index.
    const int splits = leaves - 1;
    const auto link = [splits](int i) { return i < splits ? i : ~(i - splits); };
    std::string left, right, zeros;
    for (int i = 0; i < splits; ++i) {
      const char separator = i == splits - 1 ? '\n' : ' ';
      left += std::to_string(link(2 * i + 1)) + separator;
      right += std::to_string(link(2 * i + 2)) + separator;
      zeros += std::string("0") + separator;
    }
    const std::string children = "left_child=" + left + "right_child=" + right;
    const std::string model = "num_leaves=" + std::to_string(leaves) + "\nnum_cat=0\nsplit_feature=" + zeros +
                              "threshold=" + zeros + children + "leaf_value=0 " + zeros + "\n";
    size_t used = 0;
    LightGBM::Tree tree(model.c_str(), &used);
    EXPECT_EQ(~splits, tree.right_child(splits - 1));
    EXPECT_NE(std::string::npos, tree.ToString().find(children));
    // Both trees have the same rightmost path, but different leaf indices.
    const double features[] = {1.0};
    EXPECT_EQ(~link((1 << 16) - 2), tree.PredictLeafIndex(features));
  }
}

TEST(Serialization, LoadedTreeConvertedToConstant) {
  const char* model = "num_leaves=2\nnum_cat=0\nsplit_feature=0\nthreshold=0\n"
                      "left_child=-1\nright_child=-2\nleaf_value=1 2\n\n";
  size_t used = 0;
  LightGBM::Tree tree(model, &used);
  tree.AsConstantTree(3.0);
  const auto serialized = tree.ToString();
  EXPECT_NE(std::string::npos, serialized.find("\nleft_child=\nright_child=\n")) << serialized;
  LightGBM::Tree reloaded(serialized.c_str(), &used);
  const double features[] = {1.0};
  EXPECT_EQ(3.0, reloaded.Predict(features));
}

TEST(Serialization, JustWorks) {
  // Load some test data
  DatasetHandle dataset_handle;
  const char* params = "max_bin=15";
  int result = TestUtils::LoadDatasetFromExamples("binary_classification/binary.test", params, &dataset_handle);
  EXPECT_EQ(0, result) << "LoadDatasetFromExamples result code: " << result;

  Dataset* dataset;
  bool succeeded = true;
  std::string exceptionText("");
  try {
    dataset = static_cast<Dataset*>(dataset_handle);

    // Serialize the reference
    ByteBufferHandle buffer_handle;
    int32_t buffer_len;
    result = LGBM_DatasetSerializeReferenceToBinary(dataset_handle, &buffer_handle, &buffer_len);
    EXPECT_EQ(0, result) << "LGBM_DatasetSerializeReferenceToBinary result code: " << result;

    ByteBuffer* buffer = nullptr;
    Dataset* deserialized_dataset = nullptr;
    try {
      buffer = static_cast<ByteBuffer*>(buffer_handle);

      // Deserialize the reference
      DatasetHandle deserialized_dataset_handle;
      result = LGBM_DatasetCreateFromSerializedReference(buffer->Data(),
                                                         static_cast<int32_t>(buffer->GetSize()),
                                                         dataset->num_data(),
                                                         0,  // num_classes
                                                         params,
                                                         &deserialized_dataset_handle);
      EXPECT_EQ(0, result) << "LGBM_DatasetCreateFromSerializedReference result code: " << result;

      // Confirm 1 successful API call
      deserialized_dataset = static_cast<Dataset*>(deserialized_dataset_handle);
      EXPECT_EQ(dataset->num_data(), deserialized_dataset->num_data());
    } catch (std::exception& ex) {
      succeeded = false;
      exceptionText = std::string(ex.what());
    }

    // Free memory
    if (buffer) {
      result = LGBM_ByteBufferFree(buffer);
      EXPECT_EQ(0, result) << "LGBM_ByteBufferFree result code: " << result;
    }
    if (deserialized_dataset) {
      result = LGBM_DatasetFree(deserialized_dataset);
      EXPECT_EQ(0, result) << "LGBM_DatasetFree result code: " << result;
    }
  } catch (std::exception& ex) {
    succeeded = false;
    exceptionText = std::string(ex.what());
  }

  if (dataset) {
    result = LGBM_DatasetFree(dataset);
    EXPECT_EQ(0, result) << "LGBM_DatasetFree result code: " << result;
  }

  if (!succeeded) {
    FAIL() << "Test Serialization failed with exception: " << exceptionText;
  }
}
