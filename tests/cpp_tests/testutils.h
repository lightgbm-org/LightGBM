/*!
 * Copyright (c) 2022-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2022-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef LIGHTGBM_TESTS_CPP_TESTS_TESTUTILS_H_
#define LIGHTGBM_TESTS_CPP_TESTS_TESTUTILS_H_

#include <gtest/gtest.h>
#include <LightGBM/c_api.h>
#include <LightGBM/dataset.h>

#include <exception>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <vector>

using LightGBM::Metadata;

namespace LightGBM {

class TestUtils {
 public:
  /*!
   * Creates a Dataset from the internal repository examples.
   */
  static int LoadDatasetFromExamples(const char* filename, const char* config, DatasetHandle* out);

  /*!
   * Runs 'fn' and checks that it throws an exception of type 'ExceptionType' whose what() is exactly
   * 'expected_message'. Records a test failure otherwise (nothing thrown, a different type, or a different message).
   *
   * Inspired by 'pytest.raises()' used in Python tests here.
   *
   * Example: TestUtils::ExpectThrowsWithMessage<std::runtime_error>([&] { DoThing(); }, "thing failed");
   */
  template <typename ExceptionType, typename Fn>
  static void ExpectThrowsWithMessage(Fn fn, const std::string& expected_message) {
    static_assert(std::is_base_of<std::exception, ExceptionType>::value,
                  "ExceptionType must derive from std::exception");
    const std::string expected = std::string(typeid(ExceptionType).name()) + "(\"" + expected_message + "\")";
    try {
      fn();
      ADD_FAILURE() << "expected " << expected << ", but nothing was thrown";
    } catch (const ExceptionType& e) {
      EXPECT_EQ(expected_message, e.what());
    } catch (const std::exception& e) {
      // typeid on a polymorphic reference gives the dynamic type of the exception that was thrown
      ADD_FAILURE() << "expected " << expected << ", but got " << typeid(e).name() << "(\"" << e.what() << "\")";
    } catch (...) {
      ADD_FAILURE() << "expected " << expected << ", but got an exception not derived from std::exception";
    }
  }

  /*!
   * Creates a dense Dataset of random values.
   */
  static void CreateRandomDenseData(int32_t nrows,
    int32_t ncols,
    int32_t nclasses,
    std::vector<double>* features,
    std::vector<float>* labels,
    std::vector<float>* weights,
    std::vector<double>* init_scores,
    std::vector<int32_t>* groups,
    std::vector<int32_t>* positions);

  /*!
   * Creates a CSR sparse Dataset of random values.
   */
  static void CreateRandomSparseData(int32_t nrows,
    int32_t ncols,
    int32_t nclasses,
    float sparse_percent,
    std::vector<int32_t>* indptr,
    std::vector<int32_t>* indices,
    std::vector<double>* values,
    std::vector<float>* labels,
    std::vector<float>* weights,
    std::vector<double>* init_scores,
    std::vector<int32_t>* groups,
    std::vector<int32_t>* positions);

  /*!
   * Creates a batch of Metadata of random values.
   */
  static void CreateRandomMetadata(int32_t nrows,
    int32_t nclasses,
    std::vector<float>* labels,
    std::vector<float>* weights,
    std::vector<double>* init_scores,
    std::vector<int32_t>* groups,
    std::vector<int32_t>* positions);

  /*!
   * Pushes nrows of data to a Dataset in batches of batch_count.
   */
  static void StreamDenseDataset(DatasetHandle dataset_handle,
    int32_t nrows,
    int32_t ncols,
    int32_t nclasses,
    int32_t batch_count,
    const std::vector<double>* features,
    const std::vector<float>* labels,
    const std::vector<float>* weights,
    const std::vector<double>* init_scores,
    const std::vector<int32_t>* groups,
    const std::vector<int32_t>* positions);

  /*!
   * Pushes nrows of data to a Dataset in batches of batch_count.
   */
  static void StreamSparseDataset(DatasetHandle dataset_handle,
    int32_t nrows,
    int32_t nclasses,
    int32_t batch_count,
    const std::vector<int32_t>* indptr,
    const std::vector<int32_t>* indices,
    const std::vector<double>* values,
    const std::vector<float>* labels,
    const std::vector<float>* weights,
    const std::vector<double>* init_scores,
    const std::vector<int32_t>* groups,
    const std::vector<int32_t>* positions);

  /*!
   * Validates metadata against reference vectors.
   */
  static void AssertMetadata(const Metadata* metadata,
    const std::vector<float>* labels,
    const std::vector<float>* weights,
    const std::vector<double>* init_scores,
    const std::vector<int32_t>* groups,
    const std::vector<int32_t>* positions);

  static const double* CreateInitScoreBatch(std::vector<double>* init_score_batch,
    int32_t index,
    int32_t nrows,
    int32_t nclasses,
    int32_t batch_count,
    const std::vector<double>* original_init_scores);

 private:
  static void PushSparseBatch(DatasetHandle dataset_handle,
    int32_t nrows,
    int32_t nclasses,
    int32_t batch_count,
    const std::vector<int32_t>* indptr,
    const int32_t* indptr_ptr,
    const int32_t* indices_ptr,
    const double* values_ptr,
    const float* labels_ptr,
    const float* weights_ptr,
    const std::vector<double>* init_scores,
    const int32_t* groups_ptr,
    const int32_t* positions_ptr,
    int32_t thread_count,
    int32_t thread_id);
};
}  // namespace LightGBM
#endif  // LIGHTGBM_TESTS_CPP_TESTS_TESTUTILS_H_
