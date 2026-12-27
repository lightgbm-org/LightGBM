#!/bin/bash

# [description]
#
#   Common steps used in multiple CI jobs.
#   This is intended to be source'd.
#

# defaults
ARCH=$(uname -m)
export ARCH

IN_UBUNTU_BASE_CONTAINER=${IN_UBUNTU_BASE_CONTAINER:-"false"}
export IN_UBUNTU_BASE_CONTAINER

LGB_VER=$(head -n 1 "${BUILD_DIRECTORY}/VERSION.txt")
export LGB_VER

PRODUCES_ARTIFACTS=${PRODUCES_ARTIFACTS:-"false"}
export PRODUCES_ARTIFACTS

# set up OS_NAME
OS_NAME=$(uname -s | tr '[:upper:]' '[:lower:]' | sed 's/darwin/macos/')
if [[ "${OS_NAME}" != "macos" ]] && [[ "${OS_NAME}" != "linux" ]]; then
    echo "error: CI scripts expect OS_NAME to be 'linux' or 'macos', got '${OS_NAME}'"
    exit 1
fi
export OS_NAME

# create the artifact upload directory if it doesn't exist yet
mkdir -p "${BUILD_ARTIFACTSTAGINGDIRECTORY}"

if [[ $OS_NAME == "macos" ]] && [[ $COMPILER == "gcc" ]]; then
    export CXX=g++-14
    export CC=gcc-14
elif [[ $OS_NAME == "linux" ]] && [[ $COMPILER == "clang" ]]; then
    export CXX=clang++
    export CC=clang
elif [[ $OS_NAME == "linux" ]] && [[ $COMPILER == "clang-17" ]]; then
    export CXX=clang++-17
    export CC=clang-17
fi

if [[ $IN_UBUNTU_BASE_CONTAINER == "true" ]]; then
    export LANG="en_US.UTF-8"
    export LC_ALL="en_US.UTF-8"
fi

# Setting MACOSX_DEPLOYMENT_TARGET prevents CMake from building against too-new
# macOS features, and helps tools like Python build tools determine the appropriate
# wheel compatibility tags.
#
# ref:
#   * https://cmake.org/cmake/help/latest/envvar/MACOSX_DEPLOYMENT_TARGET.html
#   * https://github.com/scikit-build/scikit-build-core/blob/acb7d0346e4a05bcb47a4ea3939c705ab71e3145/src/scikit_build_core/builder/macos.py#L36
if [[ $ARCH == "x86_64" ]]; then
    export MACOSX_DEPLOYMENT_TARGET=10.15
else
    export MACOSX_DEPLOYMENT_TARGET=12.0
fi
