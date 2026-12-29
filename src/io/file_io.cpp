/*!
 * Copyright (c) 2018-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2018-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for
 * license information.
 */
#include <LightGBM/utils/file_io.h>

#include <LightGBM/utils/log.h>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <cstdio>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>

namespace LightGBM {

#if defined(_WIN32)
// Converts a UTF-8 string to a wide string. Returns false if the input is not valid UTF-8.
static bool Utf8ToWide(const std::string& utf8, std::wstring* wide) {
  if (utf8.empty()) {
    wide->clear();
    return true;
  }
  const int size = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.c_str(), -1, nullptr, 0);
  if (size <= 0) {
    return false;
  }
  wide->assign(size, L'\0');
  MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.c_str(), -1, &(*wide)[0], size);
  wide->resize(size - 1);  // drop the terminating null
  return true;
}
#endif

// Opens a file. On Windows, fopen() reads the name in the ANSI code page, but the names that the Python
// package passes are UTF-8, so non-ASCII names must be opened with the wide-character function instead.
static FILE* OpenFile(const std::string& filename, const std::string& mode) {
  FILE* file = NULL;
#if defined(_WIN32)
  std::wstring wide_filename;
  std::wstring wide_mode;
  if (Utf8ToWide(filename, &wide_filename) && Utf8ToWide(mode, &wide_mode)) {
#if _MSC_VER
    _wfopen_s(&file, wide_filename.c_str(), wide_mode.c_str());
#else
    file = _wfopen(wide_filename.c_str(), wide_mode.c_str());
#endif
    return file;
  }
  // not valid UTF-8 (for example, a name in the ANSI code page): keep the previous behavior
#endif
#if _MSC_VER
  fopen_s(&file, filename.c_str(), mode.c_str());
#else
  file = fopen(filename.c_str(), mode.c_str());
#endif
  return file;
}

struct LocalFile : VirtualFileReader, VirtualFileWriter {
  LocalFile(const std::string& filename, const std::string& mode)
      : filename_(filename), mode_(mode) {}
  virtual ~LocalFile() {
    if (file_ != NULL) {
      fclose(file_);
    }
  }

  bool Init() {
    if (file_ == NULL) {
      file_ = OpenFile(filename_, mode_);
    }
    return file_ != NULL;
  }

  bool Exists() const {
    LocalFile file(filename_, "rb");
    return file.Init();
  }

  size_t Read(void* buffer, size_t bytes) const {
    return fread(buffer, 1, bytes, file_);
  }

  size_t Write(const void* buffer, size_t bytes) {
    size_t bytes_written = fwrite(buffer, 1, bytes, file_);
    if (bytes_written != bytes) {
      Log::Fatal(
          "Cannot write binary data to %s, wrote %zu of %zu bytes",
          filename_.c_str(), bytes_written, bytes);
    }
    return bytes_written;
  }

 private:
  FILE* file_ = NULL;
  const std::string filename_;
  const std::string mode_;
};

std::unique_ptr<VirtualFileReader> VirtualFileReader::Make(
    const std::string& filename) {
  return std::unique_ptr<VirtualFileReader>(new LocalFile(filename, "rb"));
}

std::unique_ptr<VirtualFileWriter> VirtualFileWriter::Make(
    const std::string& filename) {
  return std::unique_ptr<VirtualFileWriter>(new LocalFile(filename, "wb"));
}

bool VirtualFileWriter::Exists(const std::string& filename) {
  LocalFile file(filename, "rb");
  return file.Exists();
}

}  // namespace LightGBM
