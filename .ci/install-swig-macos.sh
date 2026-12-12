#!/bin/bash

# Build a pinned version of SWIG from source and put it on PATH.
#
# Homebrew no longer publishes bottles for Intel macOS, so 'brew install swig' there
# compiles SWIG (and possibly its dependencies) from source anyway, at whatever version
# is newest. This builds a pinned version without optional dependencies instead.
#
# The build is installed into SWIG_CACHE_DIR, which CI restores with actions/cache.
# That cache is keyed on a hash of this file, so changing the version below
# automatically invalidates it.
#
# NOTE: SWIG hard-codes the location of its library files ('swig -swiglib') at build time,
#       so the cached build only works if it's restored to the same absolute path.
#
# [usage]
#
#     .ci/install-swig-macos.sh
#

set -e -E -u -o pipefail

SWIG_VERSION="4.5.1"
SWIG_SHA256="7fec50b27deddab5455a9633780b6341eddfb96215a7619e93a76eb27178f653"
SWIG_CACHE_DIR="${SWIG_CACHE_DIR:-${HOME}/.cache/lightgbm-ci/swig}"

install_dir="${SWIG_CACHE_DIR}/${SWIG_VERSION}"

if [[ -x "${install_dir}/bin/swig" ]]; then
    echo "using cached SWIG build in '${install_dir}'"
else
    echo "building SWIG ${SWIG_VERSION} from source"
    build_dir=$(mktemp -d)
    tarball="${build_dir}/swig-${SWIG_VERSION}.tar.gz"
    curl \
        -sSfL \
        --retry 3 \
        -o "${tarball}" \
        "https://downloads.sourceforge.net/project/swig/swig/swig-${SWIG_VERSION}/swig-${SWIG_VERSION}.tar.gz"
    echo "${SWIG_SHA256}  ${tarball}" | shasum -a 256 -c -
    tar -xzf "${tarball}" -C "${build_dir}"
    pushd "${build_dir}/swig-${SWIG_VERSION}"
    # --without-pcre:    skip optional dependency on PCRE2 (only needed for regex-based '%rename', unused here)
    # --without-alllang: skip detecting other languages' toolchains (only used by SWIG's own test suite)
    # --disable-ccache:  skip building 'ccache-swig'
    ./configure \
        --prefix="${install_dir}" \
        --without-pcre \
        --without-alllang \
        --disable-ccache
    make -j4
    make install
    popd
    rm -rf "${build_dir}"
fi

# fail loudly here if the build (or the restored cache) is broken
"${install_dir}/bin/swig" -version

# put it on PATH for later scripts (e.g. CMake's find_package(SWIG))
ln -sf "${install_dir}/bin/swig" /usr/local/bin/swig
