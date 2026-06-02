#!/usr/bin/env bash
# Source this before TensorFlow GPU commands when using NVIDIA CUDA pip wheels.

venv_dir="${VIRTUAL_ENV:-.venv}"
if [[ ! -x "${venv_dir}/bin/python" ]]; then
  echo "TensorFlow GPU env setup failed: activate .venv or set VIRTUAL_ENV" >&2
  return 1 2>/dev/null || exit 1
fi

site_packages="$("${venv_dir}/bin/python" - <<'PY'
import site
print(site.getsitepackages()[0])
PY
)"

cuda_library_path="${site_packages}/tensorflow"
for library_dir in \
  nvidia/cublas/lib \
  nvidia/cuda_cupti/lib \
  nvidia/cuda_nvrtc/lib \
  nvidia/cuda_runtime/lib \
  nvidia/cudnn/lib \
  nvidia/cufft/lib \
  nvidia/curand/lib \
  nvidia/cusolver/lib \
  nvidia/cusparse/lib \
  nvidia/nccl/lib \
  nvidia/nvjitlink/lib
do
  cuda_library_path="${cuda_library_path}:${site_packages}/${library_dir}"
done

export LD_LIBRARY_PATH="${cuda_library_path}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${venv_dir}/bin:${PATH}"
