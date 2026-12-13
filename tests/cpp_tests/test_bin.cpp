/*!
 * Copyright (c) 2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */

#include <gtest/gtest.h>
#include <LightGBM/bin.h>
#include <LightGBM/utils/byte_buffer.h>

#include <limits>
#include <vector>

namespace {

using LightGBM::BinMapper;
using LightGBM::BinType;
using LightGBM::ByteBuffer;
using LightGBM::MissingType;

void ExpectSerializationRoundTrip(const BinMapper& mapper) {
  const size_t size = mapper.SizesInByte();
  std::vector<char> buffer(size, 0);
  mapper.CopyTo(buffer.data());

  BinMapper restored;
  restored.CopyFrom(buffer.data());

  EXPECT_TRUE(mapper.CheckAlign(restored));
  EXPECT_EQ(mapper.num_bin(), restored.num_bin());
  EXPECT_EQ(mapper.is_trivial(), restored.is_trivial());
  EXPECT_EQ(mapper.bin_type(), restored.bin_type());
  EXPECT_EQ(mapper.missing_type(), restored.missing_type());
  EXPECT_EQ(mapper.GetDefaultBin(), restored.GetDefaultBin());
  EXPECT_EQ(mapper.GetMostFreqBin(), restored.GetMostFreqBin());
  EXPECT_DOUBLE_EQ(mapper.sparse_rate(), restored.sparse_rate());
  EXPECT_EQ(mapper.SizesInByte(), restored.SizesInByte());

  ByteBuffer byte_buffer(size);
  mapper.SaveBinaryToFile(&byte_buffer);
  EXPECT_EQ(size, byte_buffer.GetSize());
  BinMapper from_binary(byte_buffer.Data());
  EXPECT_TRUE(mapper.CheckAlign(from_binary));
  EXPECT_EQ(mapper.GetMostFreqBin(), from_binary.GetMostFreqBin());
}

TEST(BinMapper, CategoricalAllNaNSerializationRoundTrip) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> values(100, nan);
  std::vector<double> forced_bounds;

  BinMapper mapper;
  mapper.FindBin(values.data(), static_cast<int>(values.size()), values.size(),
                 255, 3, 20, true, BinType::CategoricalBin, true, false,
                 forced_bounds);

  EXPECT_TRUE(mapper.is_trivial());
  EXPECT_EQ(1, mapper.num_bin());
  EXPECT_EQ(BinType::CategoricalBin, mapper.bin_type());
  EXPECT_EQ(MissingType::NaN, mapper.missing_type());
  EXPECT_EQ(0U, mapper.GetDefaultBin());
  EXPECT_EQ(0U, mapper.GetMostFreqBin());
  EXPECT_DOUBLE_EQ(1.0, mapper.sparse_rate());
  EXPECT_DOUBLE_EQ(-1.0, mapper.BinToValue(0));
  EXPECT_EQ(0U, mapper.ValueToBin(nan));
  EXPECT_EQ(0U, mapper.ValueToBin(0.0));
  EXPECT_EQ(0U, mapper.ValueToBin(5.0));

  ExpectSerializationRoundTrip(mapper);
}

TEST(BinMapper, CategoricalAllNegativeSerializationRoundTrip) {
  std::vector<double> values = {-1.0, -2.0, -5.0, -1.0, -3.0};
  std::vector<double> forced_bounds;

  BinMapper mapper;
  mapper.FindBin(values.data(), static_cast<int>(values.size()), values.size(),
                 255, 1, 1, true, BinType::CategoricalBin, true, false,
                 forced_bounds);

  EXPECT_TRUE(mapper.is_trivial());
  EXPECT_EQ(1, mapper.num_bin());
  EXPECT_EQ(BinType::CategoricalBin, mapper.bin_type());
  EXPECT_EQ(MissingType::NaN, mapper.missing_type());
  EXPECT_EQ(0U, mapper.GetDefaultBin());
  EXPECT_EQ(0U, mapper.GetMostFreqBin());
  EXPECT_DOUBLE_EQ(-1.0, mapper.BinToValue(0));

  ExpectSerializationRoundTrip(mapper);
}

TEST(BinMapper, CategoricalEmptySampleSerializationRoundTrip) {
  std::vector<double> values;
  std::vector<double> forced_bounds;

  BinMapper mapper;
  mapper.FindBin(values.data(), 0, 0, 255, 3, 20, true,
                 BinType::CategoricalBin, true, false, forced_bounds);

  EXPECT_TRUE(mapper.is_trivial());
  EXPECT_EQ(1, mapper.num_bin());
  EXPECT_EQ(BinType::CategoricalBin, mapper.bin_type());
  EXPECT_EQ(MissingType::None, mapper.missing_type());
  EXPECT_EQ(0U, mapper.GetDefaultBin());
  EXPECT_EQ(0U, mapper.GetMostFreqBin());
  EXPECT_DOUBLE_EQ(-1.0, mapper.BinToValue(0));

  ExpectSerializationRoundTrip(mapper);
}

TEST(BinMapper, TrivialMapperInitializesFields) {
  BinMapper default_mapper;
  EXPECT_TRUE(default_mapper.is_trivial());
  EXPECT_EQ(1, default_mapper.num_bin());
  EXPECT_EQ(BinType::NumericalBin, default_mapper.bin_type());
  EXPECT_EQ(MissingType::None, default_mapper.missing_type());
  EXPECT_EQ(0U, default_mapper.GetDefaultBin());
  EXPECT_EQ(0U, default_mapper.GetMostFreqBin());
  EXPECT_DOUBLE_EQ(1.0, default_mapper.sparse_rate());
  ExpectSerializationRoundTrip(default_mapper);

  // Reuse a previously non-trivial mapper for a trivial all-NaN numerical column
  // and verify most_freq_bin_ is reset deterministically.
  std::vector<double> non_trivial = {1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0};
  std::vector<double> forced_bounds;
  BinMapper reused;
  reused.FindBin(non_trivial.data(), static_cast<int>(non_trivial.size()),
                 non_trivial.size(), 255, 1, 1, true, BinType::NumericalBin,
                 true, false, forced_bounds);
  EXPECT_FALSE(reused.is_trivial());

  const double nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> all_nan(50, nan);
  reused.FindBin(all_nan.data(), static_cast<int>(all_nan.size()),
                 all_nan.size(), 255, 3, 20, true, BinType::NumericalBin,
                 true, false, forced_bounds);
  EXPECT_TRUE(reused.is_trivial());
  EXPECT_EQ(0U, reused.GetMostFreqBin());
  ExpectSerializationRoundTrip(reused);
}

}  // namespace
