/*!
 * Copyright (c) 2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include <gtest/gtest.h>
#include <testutils.h>

#include <LightGBM/utils/log.h>
#include <LightGBM/utils/openmp_wrapper.h>

#include <stdexcept>
#include <string>

#ifdef _OPENMP

using LightGBM::Log;
using LightGBM::TestUtils;

namespace {

// Log::Callback is a plain function pointer, so captured output lives in a static.
std::string captured_log;

void CaptureLog(const char* msg) {
  captured_log += msg;
}

// Stores the current exception (must be called from inside a catch block).
void CaptureCurrent(ThreadExceptionHelper* helper) {
  helper->CaptureException();
}

}  // namespace

TEST(ThreadExceptionHelper, ReThrowThrowsStoredException) {
  ThreadExceptionHelper helper;
  try {
    throw std::runtime_error("sparkly unicorn");
  } catch (...) {
    CaptureCurrent(&helper);
  }
  TestUtils::ExpectThrowsWithMessage<std::runtime_error>([&] { helper.ReThrow(); }, "sparkly unicorn");
}

// When there's no active exception, calling ReThrow() (even many consecutive times) should be harmless.
TEST(ThreadExceptionHelper, ReThrowWithNoExceptionIsNoOp) {
  ThreadExceptionHelper helper;
  for (int i = 0; i < 3; i++){
    EXPECT_NO_THROW(helper.ReThrow());
  }
}

// ReThrow() should clear a stored exception, so a second call does not throw again.
TEST(ThreadExceptionHelper, ReThrowClearsStoredException) {
  ThreadExceptionHelper helper;
  try {
    throw std::runtime_error("fuzzy bunny");
  } catch (...) {
    CaptureCurrent(&helper);
  }

  // ReThrow() throws an exception.
  TestUtils::ExpectThrowsWithMessage<std::runtime_error>([&] { helper.ReThrow(); }, "fuzzy bunny");

  // Another ReThrow() doesn't.
  EXPECT_NO_THROW(helper.ReThrow());
}

// The destructor calls ReThrow(), which is expected to do nothing if the ThreadExceptionHelper's
// stored exception has been cleared.
//
// This test confirms that the ReThrow() in the destructor doesn't actually do anything.
// If it threw another exception, the test would fail.
TEST(ThreadExceptionHelper, ExplicitReThrowDoesNotThrowAgainFromDestructor) {
  TestUtils::ExpectThrowsWithMessage<std::runtime_error>(
    [] {
      ThreadExceptionHelper helper;
      try {
        throw std::runtime_error("boom");
      } catch (...) {
        CaptureCurrent(&helper);
      }
      helper.ReThrow();
    },
    "boom");
}

// The destructor is noexcept(false): a captured exception that was never rethrown surfaces
// as a catchable exception instead of calling std::terminate().
TEST(ThreadExceptionHelper, DestructorRethrowsIfNeverRethrown) {
  TestUtils::ExpectThrowsWithMessage<std::runtime_error>(
    [] {
      ThreadExceptionHelper helper;
      try {
        throw std::runtime_error("boom");
      } catch (...) {
        CaptureCurrent(&helper);
      }
    },
    "boom");
}

// Once ThreadExceptionHelper::CaptureException() captures an exception,
// it shouldn't replace it with later exceptions that are thrown.
//
// The first exception is likely to be the most useful because it's closest to whatver
// caused the program to fail.
TEST(ThreadExceptionHelper, OnlyFirstExceptionIsKept) {
  ThreadExceptionHelper helper;
  try {
    throw std::runtime_error("first");
  } catch (...) {
    CaptureCurrent(&helper);
  }
  try {
    throw std::logic_error("second");
  } catch (...) {
    CaptureCurrent(&helper);
  }
  try {
    helper.ReThrow();
    FAIL() << "expected an exception";
  } catch (const std::runtime_error& e) {
    EXPECT_STREQ("first", e.what());
  }

  // another call shouldn't throw another exception
  EXPECT_NO_THROW(helper.ReThrow());
}

// OMP_LOOP_EX_END() should treat exceptions as data (e.g. not recognize format specifiers).
TEST(OmpLoopExMacros, WarningLogsMessageWithFormatSpecifiersVerbatim) {
  const std::string message = "bad value '50%' for %s and %d and %n";
  captured_log.clear();
  Log::ResetCallBack(CaptureLog);
  // The log level is thread-local global state, and other tests (e.g. those passing 'verbosity=-1')
  // may have left it above Warning. Make sure the Warning is emitted.
  Log::ResetLogLevel(LightGBM::LogLevel::Warning);

  OMP_INIT_EX();
  OMP_LOOP_EX_BEGIN();
  throw std::runtime_error(message);
  OMP_LOOP_EX_END();

  Log::ResetCallBack(nullptr);
  Log::ResetLogLevel(LightGBM::LogLevel::Info);  // the default

  // the exact message is found
  EXPECT_NE(std::string::npos, captured_log.find(message)) << "log was: " << captured_log;

  // OMP_THROW_EX() throws an exception with that exact message
  TestUtils::ExpectThrowsWithMessage<std::runtime_error>([&] { OMP_THROW_EX(); }, message);
}

// End to end: an exception thrown inside a parallel loop surfaces exactly once, with the expected message.
TEST(OmpLoopExMacros, ExceptionInParallelLoopIsRethrownOnce) {
  OMP_INIT_EX();
  #pragma omp parallel for schedule(static) num_threads(4)
  for (int i = 0; i < 100; ++i) {
    OMP_LOOP_EX_BEGIN();
    if (i % 10 == 0) {
      throw std::runtime_error("scary dinosaur");
    }
    OMP_LOOP_EX_END();
  }
  TestUtils::ExpectThrowsWithMessage<std::runtime_error>([&] { OMP_THROW_EX(); }, "scary dinosaur");
  EXPECT_NO_THROW(OMP_THROW_EX());
}

#endif  // _OPENMP
