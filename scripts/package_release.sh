#!/usr/bin/env bash
# Package a self-contained ArcFlux Linux x86_64 Battlemage (bmg_g21) release archive.
# Bundles AOT-compiled binaries, tokenizer helper, and oneAPI/oneMKL/oneDNN runtime .so libs
# with $ORIGIN/lib RPATH so users do NOT need Intel oneAPI installed (only Intel GPU Level Zero driver).
set -euo pipefail

VERSION="${1:-v0.1.0}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build"
DIST_DIR="${ROOT_DIR}/dist"
PKG_NAME="arcflux-${VERSION}-linux-x86_64-bmg"
STAGE="${DIST_DIR}/${PKG_NAME}"

if [[ ! -x "${BUILD_DIR}/arcflux" ]]; then
  echo "Error: ${BUILD_DIR}/arcflux not found. Build first with CMake/Ninja." >&2
  exit 1
fi

rm -rf "${STAGE}"
mkdir -p "${STAGE}/lib" "${STAGE}/scripts"

cp "${BUILD_DIR}/arcflux" "${STAGE}/arcflux"
cp "${BUILD_DIR}/arcflux-probe" "${STAGE}/arcflux-probe"
cp "${ROOT_DIR}/scripts/tokenize_prompt.py" "${STAGE}/scripts/tokenize_prompt.py"
cp "${ROOT_DIR}/README.md" "${STAGE}/README.md"

# Collect all non-system runtime shared libraries (direct + transitive) + UR Level Zero adapters
copy_lib() {
  local src="$1"
  [[ -e "${src}" ]] || return 0
  local real
  real="$(readlink -f "${src}")"
  local base_link base_real
  base_link="$(basename "${src}")"
  base_real="$(basename "${real}")"

  if [[ ! -e "${STAGE}/lib/${base_real}" ]]; then
    cp -L "${real}" "${STAGE}/lib/${base_real}"
    chmod 755 "${STAGE}/lib/${base_real}"
  fi
  if [[ "${base_link}" != "${base_real}" && ! -e "${STAGE}/lib/${base_link}" ]]; then
    ln -sf "${base_real}" "${STAGE}/lib/${base_link}"
  fi
  # Also create SONAME symlink if different
  local soname
  soname="$(patchelf --print-soname "${STAGE}/lib/${base_real}" 2>/dev/null || true)"
  if [[ -n "${soname}" && "${soname}" != "${base_real}" && ! -e "${STAGE}/lib/${soname}" ]]; then
    ln -sf "${base_real}" "${STAGE}/lib/${soname}"
  fi
}

# Seed with direct ldd dependencies of arcflux + runtime dlopen UR Level Zero adapters
for bin in "${BUILD_DIR}/arcflux" "${BUILD_DIR}/arcflux-probe"; do
  while read -r lib; do
    copy_lib "${lib}"
  done < <(ldd "${bin}" | awk '/=> \// {print $3}' | grep -E 'oneapi|/usr/local/lib|dnnl|sycl|mkl|ur_|svml|imf|intlc|irng|tbb')
done

for ur_lib in \
  /opt/intel/oneapi/compiler/latest/lib/libur_loader.so* \
  /opt/intel/oneapi/compiler/latest/lib/libur_adapter_level_zero.so* \
  /opt/intel/oneapi/compiler/latest/lib/libur_adapter_level_zero_v2.so*; do
  [[ -e "${ur_lib}" ]] && copy_lib "${ur_lib}"
done

# Resolve one pass of transitive oneAPI dependencies from copied libs
for pass in 1 2; do
  for so in "${STAGE}/lib"/*.so*; do
    [[ -f "${so}" && ! -L "${so}" ]] || continue
    while read -r lib; do
      copy_lib "${lib}"
    done < <(ldd "${so}" 2>/dev/null | awk '/=> \// {print $3}' | grep -E 'oneapi|/usr/local/lib|dnnl|sycl|mkl|ur_|svml|imf|intlc|irng|tbb' || true)
  done
done

# Patch RPATH so binaries and bundled libs resolve exclusively from $ORIGIN/lib
patchelf --set-rpath '$ORIGIN/lib' "${STAGE}/arcflux"
patchelf --set-rpath '$ORIGIN/lib' "${STAGE}/arcflux-probe"
for so in "${STAGE}/lib"/*.so*; do
  [[ -f "${so}" && ! -L "${so}" ]] || continue
  patchelf --set-rpath '$ORIGIN' "${so}"
done

ARCHIVE="${DIST_DIR}/${PKG_NAME}.tar.zst"
rm -f "${ARCHIVE}" "${DIST_DIR}/SHA256SUMS.txt"
tar -C "${DIST_DIR}" -cf - "${PKG_NAME}" | zstd -19 -T0 -o "${ARCHIVE}"
(cd "${DIST_DIR}" && sha256sum "${PKG_NAME}.tar.zst" > SHA256SUMS.txt)

echo "Packaged: ${ARCHIVE} ($(du -h "${ARCHIVE}" | awk '{print $1}'))"
echo "Unpacked: $(du -sh "${STAGE}" | awk '{print $1}')"
cat "${DIST_DIR}/SHA256SUMS.txt"
