#include "runtime/present_layers.h"

#include <mutex>

namespace recomp {
namespace {

std::mutex g_mu;
PresentLayersFn g_layers = nullptr;
PresentDim g_dim;

}  // namespace

void SetPresentLayers(PresentLayersFn fn) {
  std::lock_guard<std::mutex> lock(g_mu);
  g_layers = fn;
}

PresentLayersFn PresentLayers() {
  std::lock_guard<std::mutex> lock(g_mu);
  return g_layers;
}

void SetPresentDim(const PresentDim& dim) {
  std::lock_guard<std::mutex> lock(g_mu);
  g_dim = dim;
}

PresentDim PresentDimNow() {
  std::lock_guard<std::mutex> lock(g_mu);
  return g_dim;
}

}  // namespace recomp
