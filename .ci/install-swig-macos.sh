#!/bin/bash

# Build a pinned version of SWIG from source and put it on PATH.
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
#     .ci/install-swig-macos.sh <CACHE_DIR>
#

set -e -E -u -o pipefail

CI_CACHE_DIR="${1}"

# ref: https://sourceforge.net/projects/swig/files/swig/
SWIG_VERSION="4.5.1"
SWIG_SHA256="7fec50b27deddab5455a9633780b6341eddfb96215a7619e93a76eb27178f653"

install_dir="${CI_CACHE_DIR}/${SWIG_VERSION}"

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
