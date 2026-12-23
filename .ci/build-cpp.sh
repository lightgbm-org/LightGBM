#!/bin/bash

set -e -u -o pipefail

if [[ $OS_NAME == "macos" ]]; then
    # Check https://github.com/actions/runner-images/tree/main/images/macos for available
    # versions of Xcode
    #
    # NOTE: update 'install-libomp-macos.sh' if you update this version for x86_64 jobs
    xcode_path="/Applications/Xcode_16.0.app/Contents/Developer"
    sudo xcode-select -s "${xcode_path}" || exit 1
    if  [[ $COMPILER == "clang" ]]; then
        # Homebrew stopped provided pre-compiled packages for Intel Macs in mid-2026.
        # (https://brew.sh/2026/06/11/homebrew-6.0.0/)
        #
        # To avoid building 'libomp' from source (which 'brew install libomp' would), use the
        # pre-built OpenMP built for macOS support by the R Project's macOS maintainer(s).
        if [[ "${ARCH}" == "x86_64" ]]; then
            "$(dirname "$0")/install-libomp-macos.sh" "${CI_CACHE_DIR}/libomp"
        else
            brew install libomp
        fi
    else  # gcc
        brew install 'gcc@14'
    fi
fi
