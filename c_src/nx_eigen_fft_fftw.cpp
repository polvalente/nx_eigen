// nx_eigen_fft_fftw.cpp -- Default FFT implementation using FFTW3
//
// Implements the interface declared in nx_eigen_fft.h.
// Linked into the NIF when NX_EIGEN_FFT_LIB=fftw (the default).

#include "nx_eigen_fft.h"
#include <fftw3.h>
#include <mutex>

// Only fftw_execute is thread safe: creating and destroying plans must be
// serialized, and NIFs call these from several schedulers at once.
static std::mutex planner_mutex;

extern "C" {

// Float32 variants
int nx_eigen_fft_forward_f32(const float *in, float *out, int n) {
  std::unique_lock<std::mutex> lock(planner_mutex);
  fftwf_plan plan = fftwf_plan_dft_1d(
      n,
      const_cast<fftwf_complex *>(reinterpret_cast<const fftwf_complex *>(in)),
      reinterpret_cast<fftwf_complex *>(out), FFTW_FORWARD, FFTW_ESTIMATE);
  lock.unlock();
  if (!plan)
    return -1;
  fftwf_execute(plan);
  lock.lock();
  fftwf_destroy_plan(plan);
  return 0;
}

int nx_eigen_fft_inverse_f32(const float *in, float *out, int n) {
  std::unique_lock<std::mutex> lock(planner_mutex);
  fftwf_plan plan = fftwf_plan_dft_1d(
      n,
      const_cast<fftwf_complex *>(reinterpret_cast<const fftwf_complex *>(in)),
      reinterpret_cast<fftwf_complex *>(out), FFTW_BACKWARD, FFTW_ESTIMATE);
  lock.unlock();
  if (!plan)
    return -1;
  fftwf_execute(plan);
  lock.lock();
  fftwf_destroy_plan(plan);
  return 0;
}

// Float64 variants
int nx_eigen_fft_forward_f64(const double *in, double *out, int n) {
  std::unique_lock<std::mutex> lock(planner_mutex);
  fftw_plan plan = fftw_plan_dft_1d(
      n,
      const_cast<fftw_complex *>(reinterpret_cast<const fftw_complex *>(in)),
      reinterpret_cast<fftw_complex *>(out), FFTW_FORWARD, FFTW_ESTIMATE);
  lock.unlock();
  if (!plan)
    return -1;
  fftw_execute(plan);
  lock.lock();
  fftw_destroy_plan(plan);
  return 0;
}

int nx_eigen_fft_inverse_f64(const double *in, double *out, int n) {
  std::unique_lock<std::mutex> lock(planner_mutex);
  fftw_plan plan = fftw_plan_dft_1d(
      n,
      const_cast<fftw_complex *>(reinterpret_cast<const fftw_complex *>(in)),
      reinterpret_cast<fftw_complex *>(out), FFTW_BACKWARD, FFTW_ESTIMATE);
  lock.unlock();
  if (!plan)
    return -1;
  fftw_execute(plan);
  lock.lock();
  fftw_destroy_plan(plan);
  return 0;
}

} // extern "C"
